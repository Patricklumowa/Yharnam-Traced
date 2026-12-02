// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "shader_recompiler/backend/spirv/emit_spirv_instructions.h"
#include "shader_recompiler/backend/spirv/spirv_emit_context.h"
#include "shader_recompiler/ir/debug_print.h"
#include "shader_recompiler/ir/microinstruction.h"

namespace Shader::Backend::SPIRV {

void EmitPrologue(EmitContext& ctx) {
    if (ctx.hw_stage == HwStage::Fragment) {
        ctx.DefineAmdPerVertexAttribs();
    }
    if (ctx.info.loads.Get(IR::Attribute::WorkgroupIndex)) {
        ctx.DefineWorkgroupIndex();
    }
    ctx.DefineBufferProperties();
}

void ConvertDepthMode(EmitContext& ctx) {
    const Id type{ctx.F32[1]};
    const Id position{ctx.OpLoad(ctx.F32[4], ctx.output_position)};
    const Id z{ctx.OpCompositeExtract(type, position, 2u)};
    const Id w{ctx.OpCompositeExtract(type, position, 3u)};
    const Id screen_depth{ctx.OpFMul(type, ctx.OpFAdd(type, z, w), ctx.Constant(type, 0.5f))};
    const Id vector{ctx.OpCompositeInsert(ctx.F32[4], screen_depth, position, 2u)};
    ctx.OpStore(ctx.output_position, vector);
}

void ConvertPositionToClipSpace(EmitContext& ctx) {
    ASSERT_MSG(!ctx.info.stores.GetAny(IR::Attribute::ViewportIndex),
               "Multi-viewport with shader clip space conversion not yet implemented.");

    const Id type{ctx.F32[1]};
    Id position{ctx.OpLoad(ctx.F32[4], ctx.output_position)};
    const Id x{ctx.OpCompositeExtract(type, position, 0u)};
    const Id y{ctx.OpCompositeExtract(type, position, 1u)};
    const Id z{ctx.OpCompositeExtract(type, position, 2u)};
    const Id w{ctx.OpCompositeExtract(type, position, 3u)};
    const Id xoffset_ptr{ctx.OpAccessChain(ctx.TypePointer(spv::StorageClass::PushConstant, type),
                                           ctx.push_data_block,
                                           ctx.ConstU32(PushData::XOffsetIndex))};
    const Id xoffset{ctx.OpLoad(type, xoffset_ptr)};
    const Id yoffset_ptr{ctx.OpAccessChain(ctx.TypePointer(spv::StorageClass::PushConstant, type),
                                           ctx.push_data_block,
                                           ctx.ConstU32(PushData::YOffsetIndex))};
    const Id yoffset{ctx.OpLoad(type, yoffset_ptr)};
    const Id xscale_ptr{ctx.OpAccessChain(ctx.TypePointer(spv::StorageClass::PushConstant, type),
                                          ctx.push_data_block,
                                          ctx.ConstU32(PushData::XScaleIndex))};
    const Id xscale{ctx.OpLoad(type, xscale_ptr)};
    const Id yscale_ptr{ctx.OpAccessChain(ctx.TypePointer(spv::StorageClass::PushConstant, type),
                                          ctx.push_data_block,
                                          ctx.ConstU32(PushData::YScaleIndex))};
    const Id yscale{ctx.OpLoad(type, yscale_ptr)};
    const Id vport_w =
        ctx.Constant(type, float(std::min<u32>(ctx.profile.max_viewport_width / 2, 8_KB)));
    const Id wnd_x = ctx.OpFAdd(type, ctx.OpFMul(type, x, xscale), xoffset);
    const Id ndc_x = ctx.OpFSub(type, ctx.OpFDiv(type, wnd_x, vport_w), ctx.Constant(type, 1.f));
    const Id vport_h =
        ctx.Constant(type, float(std::min<u32>(ctx.profile.max_viewport_height / 2, 8_KB)));
    const Id wnd_y = ctx.OpFAdd(type, ctx.OpFMul(type, y, yscale), yoffset);
    const Id ndc_y = ctx.OpFSub(type, ctx.OpFDiv(type, wnd_y, vport_h), ctx.Constant(type, 1.f));
    const Id vector{ctx.OpCompositeConstruct(ctx.F32[4], std::array<Id, 4>({ndc_x, ndc_y, z, w}))};
    ctx.OpStore(ctx.output_position, vector);
}

// bbport: object motion vectors (runtime_info.h, MotionVectors). The vertex shader stores its
// clip position for this frame and loads the one of the previous frame (same draw, same
// vertex), both by buffer device address. Disabled accesses are branched around: a shared
// scratch element would race between all the inactive vertex invocations.
static void EmitVertexMotion(EmitContext& ctx) {
    const Id u32_type = ctx.U32[1];
    const Id position = ctx.OpLoad(ctx.F32[4], ctx.output_position);
    const Id param_ptr = ctx.OpAccessChain(ctx.TypePointer(spv::StorageClass::PushConstant, u32_type),
                                           ctx.push_data_block,
                                           ctx.ConstU32(PushData::MotionParamIndex));
    const Id param_index = ctx.OpLoad(u32_type, param_ptr);
    // Load process-local addresses through a descriptor, never SPIR-V constants. Physical
    // addressing keeps the existing history capacity (larger than the minimum SSBO range).
    const auto load_address = [&](u32 member) {
        const Id pointer = ctx.TypePointer(spv::StorageClass::Uniform, ctx.U64);
        return ctx.OpLoad(ctx.U64, ctx.OpAccessChain(pointer, ctx.motion_addresses,
                                                    ctx.ConstU32(member)));
    };
    const Id params_address = load_address(0);
    const Id positions_address = load_address(1);
    const Id uvs_address = load_address(2);
    const Id normals_address = load_address(3);
    const auto address = [&](Id base, Id index, u32 stride) {
        return ctx.OpIAdd(ctx.U64, base,
                          ctx.OpIMul(ctx.U64, ctx.OpUConvert(ctx.U64, index),
                                     ctx.Constant(ctx.U64, u64(stride))));
    };
    const Id u32x4_ptr = ctx.TypePointer(spv::StorageClass::PhysicalStorageBuffer, ctx.U32[4]);
    const Id f32x4_ptr = ctx.TypePointer(spv::StorageClass::PhysicalStorageBuffer, ctx.F32[4]);
    const Id params = ctx.OpLoad(
        ctx.U32[4],
        ctx.OpConvertUToPtr(u32x4_ptr, address(params_address, param_index, 32)),
        spv::MemoryAccessMask::Aligned, 16u);
    const Id store_base = ctx.OpCompositeExtract(u32_type, params, 0u);
    const Id load_base = ctx.OpCompositeExtract(u32_type, params, 1u);
    const Id vertices = ctx.OpCompositeExtract(u32_type, params, 2u);
    const Id flags = ctx.OpCompositeExtract(u32_type, params, 3u);
    const Id offsets = ctx.OpLoad(
        ctx.U32[4], ctx.OpConvertUToPtr(u32x4_ptr,
            ctx.OpIAdd(ctx.U64, address(params_address, param_index, 32),
                       ctx.Constant(ctx.U64, u64{16}))),
        spv::MemoryAccessMask::Aligned, 16u);
    const Id first_vertex = ctx.OpCompositeExtract(u32_type, offsets, 0u);
    const Id first_instance = ctx.OpCompositeExtract(u32_type, offsets, 1u);
    const Id instances = ctx.OpCompositeExtract(u32_type, offsets, 2u);
    const Id vertex = ctx.OpISub(u32_type, ctx.OpLoad(u32_type, ctx.vertex_index), first_vertex);
    const Id instance = ctx.OpISub(u32_type, ctx.OpLoad(u32_type, ctx.instance_id), first_instance);
    const Id bool_type = ctx.U1[1];
    const Id in_range = ctx.OpLogicalAnd(bool_type, ctx.OpULessThan(bool_type, vertex, vertices),
                                         ctx.OpULessThan(bool_type, instance, instances));
    const Id slot = ctx.OpIAdd(u32_type, vertex, ctx.OpIMul(u32_type, instance, vertices));
    const auto flag = [&](u32 bit) {
        return ctx.OpLogicalAnd(
            bool_type, in_range,
            ctx.OpINotEqual(bool_type, ctx.OpBitwiseAnd(u32_type, flags, ctx.ConstU32(bit)),
                            ctx.u32_zero_value));
    };
    const Id do_store = flag(MotionVectors::FlagStore);
    const Id do_load = flag(MotionVectors::FlagLoad);
    const Id is_probe_only =
        ctx.OpINotEqual(bool_type,
                        ctx.OpBitwiseAnd(u32_type, flags, ctx.ConstU32(MotionVectors::FlagProbeOnly)),
                        ctx.u32_zero_value);
    const Id uv_select = ctx.OpCompositeExtract(u32_type, offsets, 3u);
    const Id mask16 = ctx.ConstU32(0xFFFFu);
    const Id shift16 = ctx.ConstU32(16u);
    const Id probe_s0 = ctx.OpBitwiseAnd(u32_type, load_base, mask16);
    const Id probe_s1 = ctx.OpShiftRightLogical(u32_type, load_base, shift16);
    const Id probe_s2 = ctx.OpBitwiseAnd(u32_type, uv_select, mask16);
    const Id probe_s3 = ctx.OpShiftRightLogical(u32_type, uv_select, shift16);
    const Id probe_match = ctx.OpLogicalOr(
        bool_type,
        ctx.OpLogicalOr(bool_type, ctx.OpIEqual(bool_type, slot, probe_s0),
                        ctx.OpIEqual(bool_type, slot, probe_s1)),
        ctx.OpLogicalOr(bool_type, ctx.OpIEqual(bool_type, slot, probe_s2),
                        ctx.OpIEqual(bool_type, slot, probe_s3)));
    const Id do_store_pos = ctx.OpLogicalAnd(
        bool_type, do_store,
        ctx.OpLogicalOr(bool_type, ctx.OpLogicalNot(bool_type, is_probe_only), probe_match));
    const Id store_label = ctx.OpLabel();
    const Id store_merge = ctx.OpLabel();
    ctx.OpSelectionMerge(store_merge, spv::SelectionControlMask::MaskNone);
    ctx.OpBranchConditional(do_store_pos, store_label, store_merge);
    ctx.AddLabel(store_label);
    const Id store_address = address(positions_address,
                                     ctx.OpIAdd(u32_type, store_base, slot), 16);
    // Single aligned 128-bit store (all invocations of the same vertex write the identical clip
    // position, matching the plain OpStore used for uvs_buffer and normals_buffer below).
    ctx.OpStore(ctx.OpConvertUToPtr(f32x4_ptr, store_address), position,
                spv::MemoryAccessMask::Aligned, 16u);
    ctx.OpBranch(store_merge);
    ctx.AddLabel(store_merge);

    Id load_header = store_merge;
    {
        const Id u64_zero = ctx.Constant(ctx.U64, u64(0));
        const Id has_uvs_buf = ctx.OpINotEqual(bool_type, uvs_address, u64_zero);
        const Id uv_wanted = ctx.OpLogicalAnd(
            bool_type,
            ctx.OpLogicalAnd(bool_type, do_store,
                             ctx.OpLogicalAnd(bool_type, has_uvs_buf,
                                              ctx.OpLogicalNot(bool_type, is_probe_only))),
            ctx.OpINotEqual(bool_type, ctx.OpBitwiseAnd(u32_type, uv_select, ctx.ConstU32(0x80000000u)),
                            ctx.u32_zero_value));
        const Id uv_label = ctx.OpLabel();
        const Id uv_merge = ctx.OpLabel();
        ctx.OpSelectionMerge(uv_merge, spv::SelectionControlMask::MaskNone);
        ctx.OpBranchConditional(uv_wanted, uv_label, uv_merge);
        ctx.AddLabel(uv_label);
        const Id param_wanted = ctx.OpBitwiseAnd(u32_type, uv_select, ctx.ConstU32(0xFFu));
        const Id zero4 = ctx.ConstantComposite(ctx.F32[4], ctx.Constant(ctx.F32[1], 0.0f),
                                               ctx.Constant(ctx.F32[1], 0.0f),
                                               ctx.Constant(ctx.F32[1], 0.0f),
                                               ctx.Constant(ctx.F32[1], 0.0f));
        const auto select_param = [&](Id wanted) {
            Id chosen = zero4;
            for (u32 i = 0; i < ctx.output_params.size(); ++i) {
                const auto& param = ctx.output_params[i];
                if (!Sirit::ValidId(param.id) || param.num_components == 0 ||
                    param.num_components > 4 || param.is_integer || param.is_array ||
                    param.pointer_type.value == 0) {
                    continue;
                }
                Id value;
                if (param.num_components == 1) {
                    value = ctx.OpLoad(ctx.F32[1], param.id);
                    value = ctx.OpCompositeConstruct(ctx.F32[4], value, ctx.Constant(ctx.F32[1], 0.0f),
                                                     ctx.Constant(ctx.F32[1], 0.0f),
                                                     ctx.Constant(ctx.F32[1], 0.0f));
                } else {
                    const Id loaded = ctx.OpLoad(ctx.F32[param.num_components], param.id);
                    if (param.num_components == 4) {
                        value = loaded;
                    } else {
                        std::array<Id, 4> parts{};
                        for (u32 c = 0; c < 4; ++c) {
                            parts[c] = c < param.num_components
                                           ? ctx.OpCompositeExtract(ctx.F32[1], loaded, c)
                                           : ctx.Constant(ctx.F32[1], 0.0f);
                        }
                        value = ctx.OpCompositeConstruct(ctx.F32[4], parts);
                    }
                }
                chosen = ctx.OpSelect(ctx.F32[4], ctx.OpIEqual(bool_type, wanted, ctx.ConstU32(i)),
                                      value, chosen);
            }
            return chosen;
        };
        {
            const Id u32_ptr = ctx.TypePointer(spv::StorageClass::PhysicalStorageBuffer, u32_type);
            const Id has_normals_buf = ctx.OpINotEqual(bool_type, normals_address, u64_zero);
            const Id normal_wanted = ctx.OpLogicalAnd(
                bool_type, has_normals_buf,
                ctx.OpINotEqual(bool_type,
                                ctx.OpBitwiseAnd(u32_type, uv_select, ctx.ConstU32(0x08200000u)),
                                ctx.u32_zero_value));
            const Id n_label = ctx.OpLabel();
            const Id n_merge = ctx.OpLabel();
            ctx.OpSelectionMerge(n_merge, spv::SelectionControlMask::MaskNone);
            ctx.OpBranchConditional(normal_wanted, n_label, n_merge);
            ctx.AddLabel(n_label);
            const Id param_a = ctx.OpBitwiseAnd(
                u32_type, ctx.OpShiftRightLogical(u32_type, uv_select, ctx.ConstU32(16u)),
                ctx.ConstU32(31u));
            const Id param_b = ctx.OpBitwiseAnd(
                u32_type, ctx.OpShiftRightLogical(u32_type, uv_select, ctx.ConstU32(22u)),
                ctx.ConstU32(31u));
            const Id a_valid = ctx.OpINotEqual(
                bool_type, ctx.OpBitwiseAnd(u32_type, uv_select, ctx.ConstU32(0x00200000u)),
                ctx.u32_zero_value);
            const Id b_valid = ctx.OpINotEqual(
                bool_type, ctx.OpBitwiseAnd(u32_type, uv_select, ctx.ConstU32(0x08000000u)),
                ctx.u32_zero_value);
            const Id va = ctx.OpSelect(ctx.F32[4], a_valid, select_param(param_a), zero4);
            const Id vb = ctx.OpSelect(ctx.F32[4], b_valid, select_param(param_b), zero4);
            const auto pack = [&](Id v) {
                const Id xyz = ctx.OpVectorShuffle(ctx.F32[3], v, v, 0, 1, 2);
                const Id len = ctx.OpDot(ctx.F32[1], xyz, xyz);
                const Id ok = ctx.OpFOrdGreaterThan(bool_type, len, ctx.Constant(ctx.F32[1], 1e-12f));
                const Id unit = ctx.OpNormalize(ctx.F32[3], xyz);
                const Id packed = ctx.OpPackSnorm4x8(
                    u32_type, ctx.OpCompositeConstruct(ctx.F32[4], ctx.OpCompositeExtract(ctx.F32[1], unit, 0u),
                                                       ctx.OpCompositeExtract(ctx.F32[1], unit, 1u),
                                                       ctx.OpCompositeExtract(ctx.F32[1], unit, 2u),
                                                       ctx.Constant(ctx.F32[1], 0.0f)));
                return ctx.OpSelect(u32_type, ok, packed, ctx.u32_zero_value);
            };
            const Id n_address = address(normals_address,
                                         ctx.OpIAdd(u32_type, store_base, slot), 8);
            ctx.OpStore(ctx.OpConvertUToPtr(u32_ptr, n_address), pack(va),
                        spv::MemoryAccessMask::Aligned, 4u);
            ctx.OpStore(ctx.OpConvertUToPtr(u32_ptr, ctx.OpIAdd(ctx.U64, n_address, ctx.Constant(ctx.U64, u64(4)))),
                        pack(vb), spv::MemoryAccessMask::Aligned, 4u);
            ctx.OpBranch(n_merge);
            ctx.AddLabel(n_merge);
        }
        Id chosen = zero4;
        for (u32 i = 0; i < ctx.output_params.size(); ++i) {
            const auto& param = ctx.output_params[i];
            if (!Sirit::ValidId(param.id) || param.num_components == 0 ||
                param.num_components > 4 || param.is_integer || param.is_array ||
                param.pointer_type.value == 0) {
                continue;
            }
            Id value;
            if (param.num_components == 1) {
                value = ctx.OpLoad(ctx.F32[1], param.id);
                value = ctx.OpCompositeConstruct(ctx.F32[4], value, ctx.Constant(ctx.F32[1], 0.0f),
                                                 ctx.Constant(ctx.F32[1], 0.0f),
                                                 ctx.Constant(ctx.F32[1], 0.0f));
            } else {
                const Id loaded = ctx.OpLoad(ctx.F32[param.num_components], param.id);
                if (param.num_components == 4) {
                    value = loaded;
                } else {
                    std::array<Id, 4> parts{};
                    for (u32 c = 0; c < 4; ++c) {
                        parts[c] = c < param.num_components
                                       ? ctx.OpCompositeExtract(ctx.F32[1], loaded, c)
                                       : ctx.Constant(ctx.F32[1], 0.0f);
                    }
                    value = ctx.OpCompositeConstruct(ctx.F32[4], parts);
                }
            }
            chosen = ctx.OpSelect(ctx.F32[4],
                                  ctx.OpIEqual(bool_type, param_wanted, ctx.ConstU32(i)), value,
                                  chosen);
        }
        const Id comp_u = ctx.OpBitwiseAnd(u32_type, ctx.OpShiftRightLogical(u32_type, uv_select,
                                                                             ctx.ConstU32(8u)),
                                           ctx.ConstU32(3u));
        const Id comp_v = ctx.OpBitwiseAnd(u32_type, ctx.OpShiftRightLogical(u32_type, uv_select,
                                                                             ctx.ConstU32(12u)),
                                           ctx.ConstU32(3u));
        const Id uv = ctx.OpCompositeConstruct(
            ctx.F32[2], ctx.OpVectorExtractDynamic(ctx.F32[1], chosen, comp_u),
            ctx.OpVectorExtractDynamic(ctx.F32[1], chosen, comp_v));
        const Id packed = ctx.OpPackHalf2x16(u32_type, uv);
        const Id u32_ptr = ctx.TypePointer(spv::StorageClass::PhysicalStorageBuffer, u32_type);
        const Id uv_address = address(uvs_address,
                                      ctx.OpIAdd(u32_type, store_base, slot), 4);
        ctx.OpStore(ctx.OpConvertUToPtr(u32_ptr, uv_address), packed,
                    spv::MemoryAccessMask::Aligned, 4u);
        ctx.OpBranch(uv_merge);
        ctx.AddLabel(uv_merge);
        load_header = uv_merge;
    }

    const Id load_label = ctx.OpLabel();
    const Id load_merge = ctx.OpLabel();
    ctx.OpSelectionMerge(load_merge, spv::SelectionControlMask::MaskNone);
    ctx.OpBranchConditional(do_load, load_label, load_merge);
    ctx.AddLabel(load_label);
    const Id loaded = ctx.OpLoad(
        ctx.F32[4], ctx.OpConvertUToPtr(f32x4_ptr, address(positions_address,
            ctx.OpIAdd(u32_type, load_base, slot), 16)), spv::MemoryAccessMask::Aligned, 16u);
    ctx.OpBranch(load_merge);
    ctx.AddLabel(load_merge);
    Id previous = ctx.OpPhi(ctx.F32[4], position, load_header, loaded, load_label);
    const Id valid = ctx.OpSelect(ctx.F32[1], do_load, ctx.Constant(ctx.F32[1], 1.0f),
                                  ctx.Constant(ctx.F32[1], 0.0f));
    previous = ctx.OpCompositeInsert(ctx.F32[4], valid, previous, 2u);
    ctx.OpStore(ctx.motion_out_cur, position);
    ctx.OpStore(ctx.motion_out_prev, previous);
}

// Screen-space motion (previous minus current, pixels) through the viewport scale; z = valid.
static void EmitFragmentMotion(EmitContext& ctx) {
    const Id f32_type = ctx.F32[1];
    const Id current = ctx.OpLoad(ctx.F32[4], ctx.motion_in_cur);
    const Id previous = ctx.OpLoad(ctx.F32[4], ctx.motion_in_prev);
    const auto push = [&](u32 index) {
        return ctx.OpLoad(f32_type, ctx.OpAccessChain(ctx.TypePointer(spv::StorageClass::PushConstant,
                                                                 f32_type),
                                                 ctx.push_data_block, ctx.ConstU32(index)));
    };
    const Id xscale = push(PushData::XScaleIndex);
    const Id yscale = push(PushData::YScaleIndex);
    const auto ndc = [&](Id clip, u32 component) {
        return ctx.OpFDiv(f32_type, ctx.OpCompositeExtract(f32_type, clip, component),
                          ctx.OpCompositeExtract(f32_type, clip, 3u));
    };
    const Id dx = ctx.OpFMul(f32_type, ctx.OpFSub(f32_type, ndc(previous, 0u), ndc(current, 0u)), xscale);
    const Id dy = ctx.OpFMul(f32_type, ctx.OpFSub(f32_type, ndc(previous, 1u), ndc(current, 1u)), yscale);
    const Id zero = ctx.Constant(f32_type, 0.0f);
    const Id epsilon = ctx.Constant(f32_type, 1e-5f);
    const Id front = ctx.OpLogicalAnd(ctx.U1[1],
        ctx.OpFOrdGreaterThan(ctx.U1[1], ctx.OpCompositeExtract(f32_type, previous, 3u), epsilon),
        ctx.OpFOrdGreaterThan(ctx.U1[1], ctx.OpCompositeExtract(f32_type, current, 3u), epsilon));
    const Id valid = ctx.OpSelect(f32_type, front,
                                  ctx.OpCompositeExtract(f32_type, previous, 2u), zero);
    // Uninstrumented draws can overwrite the final scene depth after this pixel was
    // written. Preserve depth so the compose pass can reject an occluded vector.
    const Id depth = ctx.OpCompositeExtract(f32_type,
                                            ctx.OpLoad(ctx.F32[4], ctx.frag_coord), 2u);
    ctx.OpStore(ctx.motion_frag_out,
                ctx.OpCompositeConstruct(ctx.F32[4], std::array<Id, 4>{
                    ctx.OpSelect(f32_type, front, dx, zero),
                    ctx.OpSelect(f32_type, front, dy, zero), valid, depth}));
}

void EmitEpilogue(EmitContext& ctx) {
    if (Sirit::ValidId(ctx.motion_out_cur)) {
        EmitVertexMotion(ctx);
    }
    if (Sirit::ValidId(ctx.motion_frag_out)) {
        EmitFragmentMotion(ctx);
    }
    if (ctx.hw_stage == HwStage::Vertex &&
        ctx.runtime_info.hw.vs.emulate_depth_negative_one_to_one) {
        ConvertDepthMode(ctx);
    }
    if (ctx.hw_stage == HwStage::Vertex && ctx.runtime_info.hw.vs.clip_disable) {
        ConvertPositionToClipSpace(ctx);
    }
}

void EmitDiscard(EmitContext& ctx) {
    ctx.OpDemoteToHelperInvocationEXT();
}

void EmitDiscardCond(EmitContext& ctx, Id condition) {
    const Id kill_label{ctx.OpLabel()};
    const Id merge_label{ctx.OpLabel()};
    ctx.OpSelectionMerge(merge_label, spv::SelectionControlMask::MaskNone);
    ctx.OpBranchConditional(condition, kill_label, merge_label);
    ctx.AddLabel(kill_label);
    ctx.OpDemoteToHelperInvocationEXT();
    ctx.OpBranch(merge_label);
    ctx.AddLabel(merge_label);
}

void EmitEmitVertex(EmitContext& ctx) {
    ctx.OpEmitVertex();
}

void EmitEmitPrimitive(EmitContext& ctx) {
    ctx.OpEndPrimitive();
}

void EmitEmitVertex(EmitContext& ctx, const IR::Value& stream) {
    UNREACHABLE_MSG("Geometry streams");
}

void EmitEndPrimitive(EmitContext& ctx, const IR::Value& stream) {
    UNREACHABLE_MSG("Geometry streams");
}

void EmitDebugPrint(EmitContext& ctx, IR::Inst* inst, Id fmt, Id arg0, Id arg1, Id arg2, Id arg3) {
    IR::DebugPrintFlags flags = inst->Flags<IR::DebugPrintFlags>();
    std::array<Id, IR::DEBUGPRINT_NUM_FORMAT_ARGS> fmt_args = {arg0, arg1, arg2, arg3};
    auto fmt_args_span = std::span<Id>(fmt_args.begin(), fmt_args.begin() + flags.num_args);
    ctx.OpDebugPrintf(fmt, fmt_args_span);
}

Id EmitMemtime(EmitContext& ctx) {
    if (ctx.profile.supports_shader_subgroup_clock) {
        return ctx.OpReadClockKHR(ctx.U64, ctx.ConstU32(std::to_underlying(spv::Scope::Subgroup)));
    } else {
        return ctx.Constant(ctx.U64, 1U);
    }
}

} // namespace Shader::Backend::SPIRV
