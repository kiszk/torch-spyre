# Copyright 2025-2026 The Torch-Spyre Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Numeric-cast planning, scalar KTIR emission, and layout contracts."""

import dataclasses
import unittest
from unittest import mock

import sympy
import torch
from torch._inductor.dependencies import MemoryDep
from torch._inductor.ir import FixedLayout

from torch_spyre._C import DataFormats, ElementArrangement, SpyreTensorLayout
from torch_spyre._inductor import config
from torch_spyre._inductor.codegen.ktir import generate_ktir
from torch_spyre._inductor.codegen.ktir_numeric_cast import (
    contains_numeric_cast,
    plan_numeric_cast,
)
from torch_spyre._inductor.op_spec import LoopSpec, OpSpec, TensorArg
from torch_spyre._inductor.propagate_layouts import _typecast_layouts


def cast_spec(kind="dl16tofp32", size=64):
    symbol = sympy.Symbol("c0")
    widen = kind == "dl16tofp32"
    formats = [DataFormats.SEN169_FP16, DataFormats.IEEE_FP32]
    shapes = [[size // 64, 64], [size // 32, 32]]
    if not widen:
        formats.reverse()
        shapes.reverse()
    args = [
        TensorArg(
            is_input=slot == 0,
            arg_index=slot,
            device_dtype=dtype,
            device_size=shape,
            device_coordinates=[sympy.floor(symbol / shape[-1]), symbol % shape[-1]],
            allocation={"hbm": slot},
            name=f"arg{slot}",
        )
        for slot, (shape, dtype) in enumerate(zip(shapes, formats, strict=True))
    ]
    args[1 if widen else 0].element_arrangement = ElementArrangement.DL16_TO_FP32
    return OpSpec(
        op=kind,
        is_reduction=False,
        iteration_space={symbol: (sympy.Integer(size), 1)},
        core_id_to_work_slice={symbol: sympy.Integer(0)},
        args=args,
        op_info={},
    )


def cast_two_rows_spec(kind="dl16tofp32"):
    spec = cast_spec(kind, 192)
    row, feature = sympy.symbols("c0 c1")
    spec.iteration_space = {
        row: (sympy.Integer(2), 1),
        feature: (sympy.Integer(192), 1),
    }
    spec.core_id_to_work_slice = {row: sympy.Integer(0), feature: sympy.Integer(0)}
    for arg in spec.args:
        arg.device_size.insert(1, 2)
        width = arg.device_size[-1]
        arg.device_coordinates = [sympy.floor(feature / width), row, feature % width]
    return spec


class TestNativeCastPlan(unittest.TestCase):
    def test_widen_keeps_two_physical_fp32_packets(self):
        plan = plan_numeric_cast([cast_spec()])
        self.assertEqual([buf.shape for buf in plan.buffers], [(1, 64), (2, 32)])
        self.assertEqual([buf.element_type for buf in plan.buffers], ["f16", "f32"])

    def test_narrow_keeps_the_full_output_stick(self):
        plan = plan_numeric_cast([cast_spec("fp32todl16")])
        self.assertEqual([buf.shape for buf in plan.buffers], [(2, 32), (1, 64)])
        self.assertEqual([buf.element_type for buf in plan.buffers], ["f32", "f16"])

    def test_three_sticks_preserve_physical_shapes(self):
        for kind, shapes in (
            ("dl16tofp32", [(3, 64), (6, 32)]),
            ("fp32todl16", [(6, 32), (3, 64)]),
        ):
            with self.subTest(kind=kind):
                plan = plan_numeric_cast([cast_spec(kind, 192)])
                self.assertEqual([buf.shape for buf in plan.buffers], shapes)

    def test_two_rows_keep_packet_and_row_axes_separate(self):
        for kind, shapes in (
            ("dl16tofp32", [(3, 2, 64), (6, 2, 32)]),
            ("fp32todl16", [(6, 2, 32), (3, 2, 64)]),
        ):
            with self.subTest(kind=kind):
                plan = plan_numeric_cast([cast_two_rows_spec(kind)])
                self.assertEqual([buf.shape for buf in plan.buffers], shapes)

    def test_two_rows_reject_mismatched_row_extent(self):
        spec = cast_two_rows_spec()
        spec.args[1].device_size[1] = 3
        with self.assertRaisesRegex(NotImplementedError, "physical shapes"):
            plan_numeric_cast([spec])

    def test_two_cores_own_distinct_whole_sticks(self):
        spec = cast_spec(size=256)
        symbol = next(iter(spec.iteration_space))
        spec.iteration_space[symbol] = (sympy.Integer(256), 2)
        spec.core_id_to_work_slice = {symbol: sympy.Symbol("core_id")}
        plan = plan_numeric_cast([spec])
        self.assertEqual(plan.cores, 2)
        self.assertEqual([buf.shape for buf in plan.buffers], [(4, 64), (8, 32)])

    def test_standalone_cast_uses_available_whole_stick_cores(self):
        self.assertEqual(plan_numeric_cast([cast_spec(size=192)], max_cores=4).cores, 3)
        self.assertEqual(plan_numeric_cast([cast_spec(size=192)], max_cores=2).cores, 1)

    def test_rejects_partial_core_sticks_and_duplicate_owners(self):
        for size, owner in ((192, sympy.Symbol("core_id")), (256, 0)):
            spec = cast_spec(size=size)
            symbol = next(iter(spec.iteration_space))
            spec.iteration_space[symbol] = (sympy.Integer(size), 2)
            spec.core_id_to_work_slice = {symbol: owner}
            with (
                self.subTest(size=size, owner=owner),
                self.assertRaisesRegex(
                    NotImplementedError, "whole sticks evenly divided"
                ),
            ):
                plan_numeric_cast([spec])

    def test_rejects_incompatible_physical_extents(self):
        for narrow_shape, wide_shape in (
            ([0, 64], [0, 32]),
            ([-1, 64], [-2, 32]),
            ([sympy.Symbol("n"), 64], [6, 32]),
            ([3, 64], [4, 32]),
            ([3, 64], [5, 32]),
        ):
            for kind in ("dl16tofp32", "fp32todl16"):
                spec = cast_spec(kind, 192)
                narrow, wide = spec.args if kind == "dl16tofp32" else spec.args[::-1]
                narrow.device_size, wide.device_size = narrow_shape, wide_shape
                with (
                    self.subTest(kind=kind, narrow=narrow_shape, wide=wide_shape),
                    self.assertRaisesRegex(NotImplementedError, "physical shapes"),
                ):
                    plan_numeric_cast([spec])

    def test_narrow_rejects_partial_or_nonstaggered_input(self):
        for field, value, error in (
            ("device_size", [1, 32], "physical shapes"),
            ("element_arrangement", ElementArrangement.STANDARD, "arrangement"),
        ):
            spec = cast_spec("fp32todl16")
            setattr(spec.args[0], field, value)
            with (
                self.subTest(field=field),
                self.assertRaisesRegex(NotImplementedError, error),
            ):
                plan_numeric_cast([spec])

    def test_baked_addresses_are_element_indices(self):
        spec = cast_spec()
        spec.args[0].allocation = {"hbm": 128}
        spec.args[1].allocation = {"hbm": 1024}
        plan = plan_numeric_cast([spec], bake_addresses=True)
        self.assertEqual([buf.base_elements for buf in plan.buffers], [64, 256])

    def test_symbolic_arguments_follow_arg_index(self):
        spec = cast_spec()
        spec.args[0].arg_index, spec.args[1].arg_index = 1, 0
        plan = plan_numeric_cast([spec])
        self.assertEqual((plan.input_slot, plan.output_slot), (1, 0))
        self.assertEqual([buf.shape for buf in plan.buffers], [(2, 32), (1, 64)])
        self.assertTrue(all(buf.base_elements is None for buf in plan.buffers))

    def test_standalone_plan_rejects_mixed_and_nested_casts(self):
        spec = cast_spec()
        pointwise = dataclasses.replace(spec, op="identity")
        loop = LoopSpec(count=sympy.Integer(1), body=[spec])
        for specs in ([spec, pointwise], [pointwise, spec], [spec, spec], [loop]):
            with (
                self.subTest(specs=specs),
                self.assertRaisesRegex(NotImplementedError, "standalone op"),
            ):
                plan_numeric_cast(specs)

    def test_rejects_incompatible_contracts(self):
        cases = [
            ("device_dtype", DataFormats.IEEE_FP16, "incompatible formats"),
            ("device_size", [64], "physical shapes"),
            ("device_coordinates", [sympy.Integer(0), sympy.Integer(0)], "coordinates"),
            ("allocation", {"lx": 0}, "external HBM"),
            ("kernel_local", True, "external HBM"),
            ("non_unified_shard_bytes", 128, "external HBM"),
            ("device_tile_advance_expr", sympy.Integer(64), "advance a tile"),
            ("arg_index", 1, "alias its input"),
            ("element_arrangement", ElementArrangement.EXX2, "arrangement"),
        ]
        for field, value, error in cases:
            spec = cast_spec()
            setattr(spec.args[0], field, value)
            with (
                self.subTest(field=field),
                self.assertRaisesRegex(NotImplementedError, error),
            ):
                plan_numeric_cast([spec])

    def test_rejects_nonmatching_iteration_and_roles(self):
        spec = cast_spec()
        symbol = next(iter(spec.iteration_space))
        cases = [
            ("iteration_space", {symbol: (64, 2)}, "whole sticks"),
            ("iteration_space", {symbol: (32, 1)}, "logical extent"),
            ("iteration_space", {symbol: (192, 1)}, "logical extent"),
            ("core_id_to_work_slice", {symbol: 1}, "whole sticks"),
            ("tiled_symbols", [[symbol]], "tiled loops"),
            ("op_info", {"unexpected": True}, "op attributes"),
            ("is_reduction", True, "one input and output"),
            ("args", spec.args[:1], "one input and output"),
        ]
        for field, value, error in cases:
            changed = dataclasses.replace(spec, **{field: value})
            with (
                self.subTest(field=field),
                self.assertRaisesRegex(NotImplementedError, error),
            ):
                plan_numeric_cast([changed])

    def test_rejects_unaligned_baked_address(self):
        spec = cast_spec()
        spec.args[1].allocation = {"hbm": 129}
        with self.assertRaisesRegex(NotImplementedError, "aligned HBM addresses"):
            plan_numeric_cast([spec], bake_addresses=True)

    def test_other_ops_use_the_existing_dispatch(self):
        self.assertFalse(
            contains_numeric_cast([dataclasses.replace(cast_spec(), op="add")])
        )
        self.assertFalse(contains_numeric_cast([object()]))


class TestStaggeredNarrowLayout(unittest.TestCase):
    def test_standard_fp32_uses_standard_dl16_on_the_ktir_path(self):
        symbol = sympy.Symbol("i", integer=True, nonnegative=True)
        source = FixedLayout(torch.device("cpu"), torch.float32, [192], [1])
        target = FixedLayout(torch.device("cpu"), torch.float16, [192], [1])
        stl = SpyreTensorLayout(
            [6, 32],
            [32, 1],
            DataFormats.IEEE_FP32,
            {(0, 1): 192},
            ElementArrangement.STANDARD,
        )
        for enabled, arrangement in (
            (True, ElementArrangement.STANDARD),
            (False, ElementArrangement.FP32_TO_DL16),
        ):
            with (
                self.subTest(ktir=enabled),
                mock.patch.object(config, "ktir_emitter", enabled),
            ):
                (result,) = _typecast_layouts(
                    target,
                    MemoryDep("target", symbol, (symbol,), (192,)),
                    MemoryDep("source", symbol, (symbol,), (192,)),
                    source,
                    stl,
                )
                self.assertEqual(result.element_arrangement, arrangement)
                self.assertEqual(list(result.device_size), [3, 64])

    def test_two_packets_restore_a_standard_stick(self):
        symbol = sympy.Symbol("i", integer=True, nonnegative=True)
        for size in (64, 192):
            source = FixedLayout(torch.device("cpu"), torch.float32, [size], [1])
            target = FixedLayout(torch.device("cpu"), torch.float16, [size], [1])
            stl = SpyreTensorLayout(
                [size // 32, 32],
                [32, 1],
                DataFormats.IEEE_FP32,
                {(0, 1): size},
                ElementArrangement.DL16_TO_FP32,
            )
            for enabled in (False, True):
                with (
                    self.subTest(size=size, ktir=enabled),
                    mock.patch.object(config, "ktir_emitter", enabled),
                ):
                    (result,) = _typecast_layouts(
                        target,
                        MemoryDep("target", symbol, (symbol,), (size,)),
                        MemoryDep("source", symbol, (symbol,), (size,)),
                        source,
                        stl,
                    )
                    self.assertEqual(list(result.device_size), [size // 64, 64])
                    self.assertEqual(list(result.stride_map), [64, 1])
                    self.assertEqual(result.device_dtype, DataFormats.SEN169_FP16)
                    self.assertEqual(
                        result.element_arrangement, ElementArrangement.STANDARD
                    )


def frontend_bindings_available():
    try:
        from mlir_ktdp.dialects import arith, ktdp, spyreop  # noqa: F401
    except ImportError:
        return False
    return hasattr(spyreop, "numeric_cast")


@unittest.skipUnless(
    frontend_bindings_available(),
    "mlir_ktdp native cast bindings are not installed",
)
class TestNativeCastEmitter(unittest.TestCase):
    def test_two_rows_use_physical_row_major_strides(self):
        text = generate_ktir("widen_two_rows", [cast_two_rows_spec()])
        self.assertIn("tensor<3x2x64xf16>", text)
        self.assertIn("tensor<6x2x32xf32>", text)
        self.assertIn("strides: [128, 64, 1]", text)
        self.assertIn("strides: [64, 32, 1]", text)

    def test_two_core_grid_and_global_physical_shape(self):
        spec = cast_spec(size=256)
        symbol = next(iter(spec.iteration_space))
        spec.iteration_space[symbol] = (sympy.Integer(256), 2)
        spec.core_id_to_work_slice = {symbol: sympy.Symbol("core_id")}
        text = generate_ktir("widen_multicore", [spec])
        self.assertIn("grid = [2]", text)
        self.assertIn("memref<4x64xf16>", text)
        self.assertIn("memref<8x32xf32>", text)
        self.assertIn("tensor<2x64xf16>", text)
        self.assertIn("tensor<4x32xf32>", text)
        self.assertIn("ktdp.get_compute_tile_id", text)
        self.assertEqual(text.count("spyreop.numeric_cast"), 1)

    def test_unsplit_cast_respects_opspec_core_grid(self):
        with mock.patch.object(config, "sencores", 3):
            text = generate_ktir("widen_three_core", [cast_spec(size=192)])
        self.assertIn("grid = [1]", text)
        self.assertNotIn("ktdp.get_compute_tile_id", text)

    def test_widen_load_cast_store_with_physical_shapes(self):
        text = generate_ktir("widen", [cast_spec()])
        self.assertIn("@widen(%arg0: index, %arg1: index)", text)
        self.assertIn("grid = [1]", text)
        self.assertIn("tensor<1x64xf16>", text)
        self.assertIn("tensor<2x32xf32>", text)
        self.assertNotIn("tensor<64xf32>", text)
        self.assertEqual(text.count("spyreop.numeric_cast"), 1)
        self.assertIn('kind = "dl16tofp32"', text)
        self.assertEqual(text.count("ktdp.load"), 1)
        self.assertEqual(text.count("ktdp.store"), 1)
        self.assertNotIn("arith.extf", text)
        self.assertNotIn("arith.truncf", text)
        self.assertNotIn("ktdf.numeric_cast", text)

    def test_narrow_load_cast_store_with_physical_shapes(self):
        text = generate_ktir("narrow", [cast_spec("fp32todl16")])
        self.assertIn("tensor<2x32xf32>", text)
        self.assertNotIn("tensor<1x32xf32>", text)
        self.assertIn("tensor<1x64xf16>", text)
        self.assertEqual(text.count("spyreop.numeric_cast"), 1)
        self.assertIn('kind = "fp32todl16"', text)
        self.assertNotIn("arith.extf", text)
        self.assertNotIn("ktdf.numeric_cast", text)

    def test_three_sticks_load_cast_store_with_physical_shapes(self):
        for kind, source, target in (
            ("dl16tofp32", "3x64xf16", "6x32xf32"),
            ("fp32todl16", "6x32xf32", "3x64xf16"),
        ):
            with self.subTest(kind=kind):
                text = generate_ktir("three_sticks", [cast_spec(kind, 192)])
                self.assertIn(f"tensor<{source}>", text)
                self.assertIn(f"tensor<{target}>", text)
                self.assertIn(f"memref<{source}>", text)
                self.assertIn(f"memref<{target}>", text)
                self.assertNotIn("tensor<192xf32>", text)
                self.assertEqual(text.count("spyreop.numeric_cast"), 1)
                self.assertNotIn("ktdf.numeric_cast", text)
                self.assertEqual(text.count("ktdp.load"), 1)
                self.assertEqual(text.count("ktdp.store"), 1)

    def test_numeric_cast_connects_scalar_elements_in_generic(self):
        from mlir_ktdp import ir
        from mlir_ktdp.dialects import ktdp

        for size in (64, 192):
            for kind in ("dl16tofp32", "fp32todl16"):
                with self.subTest(size=size, kind=kind), ir.Context() as context:
                    ktdp.register_dialects(context)
                    context.load_all_available_dialects()
                    module = ir.Module.parse(
                        generate_ktir("mapped_cast", [cast_spec(kind, size)])
                    )
                    self.assertTrue(module.operation.verify())
                    function = module.body.operations[0]
                    generic = next(
                        op
                        for op in function.regions[0].blocks[0].operations
                        if op.operation.name == "linalg.generic"
                    )
                    body = generic.regions[0].blocks[0]
                    conversion = body.operations[0]
                    self.assertEqual(conversion.operation.name, "spyreop.numeric_cast")
                    self.assertEqual(str(conversion.attributes["kind"]), f'"{kind}"')
                    self.assertEqual(conversion.operands[0], body.arguments[0])
                    self.assertEqual(
                        generic.operands[0].owner.operation.name, "ktdp.load"
                    )
                    self.assertEqual(
                        str(conversion.operands[0].type),
                        "f16" if kind == "dl16tofp32" else "f32",
                    )
                    self.assertEqual(
                        str(conversion.results[0].type),
                        "f32" if kind == "dl16tofp32" else "f16",
                    )
                    self.assertEqual(
                        str(generic.operands[0].type),
                        f"tensor<{size // (64 if kind == 'dl16tofp32' else 32)}x"
                        f"{64 if kind == 'dl16tofp32' else 32}x"
                        f"{'f16' if kind == 'dl16tofp32' else 'f32'}>",
                    )
                    self.assertEqual(
                        str(generic.results[0].type),
                        f"tensor<{size // (32 if kind == 'dl16tofp32' else 64)}x"
                        f"{32 if kind == 'dl16tofp32' else 64}x"
                        f"{'f32' if kind == 'dl16tofp32' else 'f16'}>",
                    )
                    maps = generic.attributes["indexing_maps"]
                    identity = ir.AffineMapAttr.get(ir.AffineMap.get_identity(2))
                    staggered = ir.Attribute.parse(
                        "affine_map<(d0, d1) -> "
                        "(d0 * 2 + (d1 mod 8) floordiv 4, "
                        "(d1 floordiv 8) * 4 + d1 mod 4)>"
                    )
                    widen = kind == "dl16tofp32"
                    self.assertEqual(maps[0 if widen else 1], identity)
                    self.assertEqual(maps[1 if widen else 0], staggered)
                    self.assertEqual(body.operations[-1].operation.name, "linalg.yield")
                    self.assertEqual(
                        body.operations[-1].operands[0], conversion.results[0]
                    )

    def test_baked_signature_and_addresses(self):
        spec = cast_spec()
        spec.args[0].allocation = {"hbm": 128}
        spec.args[1].allocation = {"hbm": 1024}
        text = generate_ktir("baked_cast", [spec], bake_addresses=True)
        self.assertIn("@baked_cast()", text)
        self.assertIn("arith.constant 64 : index", text)
        self.assertIn("arith.constant 256 : index", text)
