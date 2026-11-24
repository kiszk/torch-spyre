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

"""Emit independent native casts using one scheduler MLIR context."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import sympy

from torch_spyre._C import DataFormats, ElementArrangement
from torch_spyre._inductor.codegen.compute_ops import num_bytes
from torch_spyre._inductor.codegen.opspec_utils import buf_id, row_major_strides
from torch_spyre._inductor.op_spec import LoopSpec, OpSpec, TensorArg, UnimplementedOp


CAST_KINDS = ("dl16tofp32", "fp32todl16")


@dataclasses.dataclass(frozen=True)
class CastBuffer:
    shape: tuple[int, ...]
    element_type: str
    base_elements: int | None


@dataclasses.dataclass(frozen=True)
class CastPlan:
    kind: str
    buffers: tuple[CastBuffer, ...]
    input_slot: int
    output_slot: int
    bake_addresses: bool
    cores: int = 1


def contains_numeric_cast(specs: Sequence[OpSpec | LoopSpec | UnimplementedOp]) -> bool:
    return any(
        contains_numeric_cast(spec.body)
        if isinstance(spec, LoopSpec)
        else isinstance(spec, (OpSpec, UnimplementedOp)) and spec.op in CAST_KINDS
        for spec in specs
    )


def plan_numeric_cast(
    specs: Sequence[OpSpec | LoopSpec | UnimplementedOp],
    *,
    bake_addresses: bool = False,
    max_cores: int = 1,
) -> CastPlan:
    """Validate before importing MLIR; physical extents never become logical ones."""
    if len(specs) != 1 or not isinstance(specs[0], OpSpec):
        raise NotImplementedError("OpSpec->KTIR: native cast must be a standalone op")
    spec = specs[0]
    if spec.op not in CAST_KINDS:
        raise NotImplementedError("OpSpec->KTIR: unsupported native cast")
    inputs = [arg for arg in spec.args if arg.is_input]
    outputs = [arg for arg in spec.args if not arg.is_input]
    if len(inputs) != 1 or len(outputs) != 1 or spec.is_reduction:
        raise NotImplementedError(
            "OpSpec->KTIR: native cast requires one input and output"
        )
    source, target = inputs[0], outputs[0]
    widen = spec.op == "dl16tofp32"
    types = (DataFormats.SEN169_FP16, DataFormats.IEEE_FP32)
    arrangements = (ElementArrangement.STANDARD, ElementArrangement.DL16_TO_FP32)
    if (source.device_dtype, target.device_dtype) != (types if widen else types[::-1]):
        raise NotImplementedError("OpSpec->KTIR: native cast has incompatible formats")
    narrow_shape = tuple((source if widen else target).device_size)
    wide_shape = tuple((target if widen else source).device_size)
    rank = len(narrow_shape)
    if (
        rank not in (2, 3)
        or len(wide_shape) != rank
        or not isinstance(narrow_shape[0], (int, sympy.Integer))
        or narrow_shape[0] <= 0
        or narrow_shape[-1] != 64
        or wide_shape[0] != 2 * narrow_shape[0]
        or wide_shape[-1] != 32
        or (
            rank == 3
            and (
                not isinstance(narrow_shape[1], (int, sympy.Integer))
                or narrow_shape[1] <= 0
                or wide_shape[1] != narrow_shape[1]
            )
        )
    ):
        raise NotImplementedError(
            "OpSpec->KTIR: unsupported native cast physical shapes"
        )
    if (source.element_arrangement, target.element_arrangement) != (
        arrangements if widen else arrangements[::-1]
    ):
        raise NotImplementedError("OpSpec->KTIR: unsupported native cast arrangement")
    if len(spec.iteration_space) != rank - 1:
        raise NotImplementedError(
            "OpSpec->KTIR: native cast requires one axis per logical dimension"
        )
    axes = list(spec.iteration_space.items())
    symbol, (extent, cores) = axes[-1]
    row_symbol = axes[0][0] if rank == 3 else None
    if rank == 3:
        row_extent, row_cores = axes[0][1]
        row_owner = sympy.sympify(
            (spec.core_id_to_work_slice or {}).get(row_symbol, sympy.S.Zero)
        )
        if row_extent != narrow_shape[1] or row_cores != 1 or row_owner != 0:
            raise NotImplementedError(
                "OpSpec->KTIR: native cast requires an unsplit row axis"
            )
    core_id = sympy.Symbol("core_id")
    owner = sympy.sympify((spec.core_id_to_work_slice or {}).get(symbol, sympy.S.Zero))
    if (
        not isinstance(cores, (int, sympy.Integer))
        or cores < 1
        or narrow_shape[0] % cores
        or any(sympy.simplify(owner.subs(core_id, i) - i) != 0 for i in range(cores))
    ):
        raise NotImplementedError(
            "OpSpec->KTIR: native cast requires whole sticks evenly divided "
            "among cores with identity ownership"
        )
    if extent != 64 * narrow_shape[0]:
        raise NotImplementedError(
            "OpSpec->KTIR: unsupported native cast logical extent"
        )
    # A standalone cast has no cross-stick dependence, so an unsplit OpSpec
    # can safely give each available core a disjoint range of whole sticks.
    if cores == 1 and max_cores > 1:
        cores = max(
            count
            for count in range(1, min(max_cores, narrow_shape[0]) + 1)
            if narrow_shape[0] % count == 0
        )
    if spec.tiled_symbols or spec.tiled_symbol_trip_counts or spec.symbolic_dim_bounds:
        raise NotImplementedError(
            "OpSpec->KTIR: native cast does not support tiled loops"
        )
    if spec.op_info:
        raise NotImplementedError(
            "OpSpec->KTIR: native cast does not accept op attributes"
        )
    if source.arg_index == target.arg_index or buf_id(source) == buf_id(target):
        raise NotImplementedError("OpSpec->KTIR: native cast cannot alias its input")
    if sorted(arg.arg_index for arg in spec.args) != [0, 1]:
        raise NotImplementedError(
            "OpSpec->KTIR: native cast requires two kernel arguments"
        )
    buffers = []
    for arg in sorted(spec.args, key=lambda item: item.arg_index):
        if (
            set(arg.allocation) != {"hbm"}
            or arg.kernel_local
            or arg.non_unified
            or arg.work_division is not None
        ):
            raise NotImplementedError("OpSpec->KTIR: native cast requires external HBM")
        if arg.device_tile_advance_expr:
            raise NotImplementedError("OpSpec->KTIR: native cast cannot advance a tile")
        width = arg.device_size[-1]
        expected = [sympy.floor(symbol / width)]
        if row_symbol is not None:
            expected.append(row_symbol)
        expected.append(symbol % width)
        if list(arg.device_coordinates) != expected:
            raise NotImplementedError(
                "OpSpec->KTIR: unsupported native cast coordinates"
            )
        base = _base_elements(arg) if bake_addresses else None
        # The backend's f16 spelling carries the SEN169 format validated above.
        buffers.append(
            CastBuffer(
                tuple(arg.device_size),
                "f16" if arg.device_dtype is DataFormats.SEN169_FP16 else "f32",
                base,
            )
        )
    return CastPlan(
        spec.op,
        tuple(buffers),
        source.arg_index,
        target.arg_index,
        bake_addresses,
        int(cores),
    )


def _base_elements(arg: TensorArg) -> int:
    base = arg.allocation["hbm"]
    width = num_bytes(arg.device_dtype)
    if not isinstance(base, int) or base < 0 or base % width:
        raise NotImplementedError(
            "OpSpec->KTIR: native cast needs aligned HBM addresses"
        )
    return base // width


def emit_numeric_cast(kernel_name: str, plan: CastPlan) -> str:
    from mlir_ktdp import ir
    from mlir_ktdp.dialects import arith, func, ktdp, spyreop

    with ir.Context() as context, ir.Location.unknown():
        ktdp.register_dialects(context)
        context.load_all_available_dialects()
        module = ir.Module.create()
        index = ir.IndexType.get()
        with ir.InsertionPoint(module.body):
            params = [] if plan.bake_addresses else [index] * len(plan.buffers)
            fn = func.FuncOp(kernel_name, ir.FunctionType.get(params, []))
            fn.attributes["grid"] = ir.ArrayAttr.get(
                [ir.IntegerAttr.get(ir.IntegerType.get_signless(64), plan.cores)]
            )
            block = fn.add_entry_block()
            with ir.InsertionPoint(block):
                zero = arith.ConstantOp(index, 0).result
                accesses, tensor_types = [], []
                for slot, buffer in enumerate(plan.buffers):
                    shape = list(buffer.shape)
                    element = ir.Type.parse(buffer.element_type)
                    tensor_types.append(ir.RankedTensorType.get(shape, element))
                    base = (
                        arith.ConstantOp(index, buffer.base_elements).result
                        if plan.bake_addresses
                        else block.arguments[slot]
                    )
                    constraints: list[ir.AffineExpr] = []
                    for axis, extent in enumerate(shape):
                        dim = ir.AffineExpr.get_dim(axis)
                        constraints.extend((dim, dim * -1 + extent - 1))
                    bounds = ir.IntegerSetAttr.get(
                        ir.IntegerSet.get(
                            len(shape), 0, constraints, [False] * len(constraints)
                        )
                    )
                    view = ktdp.construct_memory_view(
                        result=ir.MemRefType.get(shape, element),
                        offset=base,
                        sizes=[],
                        strides=[],
                        static_sizes=shape,
                        static_strides=list(row_major_strides(shape)),
                        memory_space=ktdp.MemorySpaceAttr.get(
                            ktdp.MemorySpaceKind.global_
                        ),
                        coordinate_set=bounds,
                    )
                    identity = ir.AffineMapAttr.get(
                        ir.AffineMap.get_identity(len(shape))
                    )
                    accesses.append(
                        ktdp.construct_access_tile(
                            result=ktdp.AccessTileType.get(shape, index),
                            base=view,
                            base_map=identity,
                            access_tile_order=identity,
                            indices=[zero] * len(shape),
                            symbol_operands=[],
                            access_tile_set=bounds,
                        )
                    )
                value = ktdp.load(
                    result=tensor_types[plan.input_slot],
                    access_tile=accesses[plan.input_slot],
                )
                output_type = tensor_types[plan.output_slot]
                result = spyreop.numeric_cast(
                    result=output_type,
                    input=value,
                    kind=ir.StringAttr.get(plan.kind),
                )
                ktdp.store(data_tile=result, access_tile=accesses[plan.output_slot])
                func.ReturnOp([])
        module.operation.verify()
        return str(module)
