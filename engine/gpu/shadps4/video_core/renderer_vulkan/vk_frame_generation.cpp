// SPDX-License-Identifier: GPL-3.0-or-later
// bbport: frame generation, FSR 3.1 frame interpolation & DLSS-G zero-copy capture
// (vk_frame_generation.h).

#include "video_core/renderer_vulkan/vk_frame_generation.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>

#include <vk_mem_alloc.h>

#include "bbport_settings.h"
#include "common/thread.h"
#include "core/emulator_settings.h"
#include "ffx_vk_fsr3_3_1_5_bridge.h"
#include "lantern_pacing.h"
#include "video_core/host_shaders/frame_gen_compose_comp.h"
#include "video_core/host_shaders/frame_gen_depth_comp.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_shader_util.h"
#include "video_core/renderer_vulkan/vk_streamline.h"

namespace Vulkan {

namespace {

// bbport: the scene's far plane: the scene constants give the near plane and the field of view
// (CameraMotion), not the far one; the upscaler passes the same.
constexpr float FarPlane = 3000.0f;
// A pixel is UI where the final frame differs from its HUD-less copy by more than this (the
// copies are bit-identical where no UI is drawn; this only ignores rounding).
constexpr float UiThreshold = 1.5f / 255.0f;

struct ComposePush {
    float threshold;
    float gamma_val;
    u32 apply_pp;
    u32 hdr;
    u32 srgb_input;
    u32 srgb_views;
};

bool FrameStats() {
    static const bool enabled = [] {
        const char* env = std::getenv("BB_FRAME_STATS");
        return env && env[0] == '1';
    }();
    return enabled;
}

FfxVkFsr3_3_1_6FrameGenerationImage FfxImage(vk::Image image, vk::Format format, u32 w, u32 h,
                                             vk::ImageUsageFlags usage) {
    return {static_cast<VkImage>(image), static_cast<VkFormat>(format), w, h,
            VK_IMAGE_LAYOUT_GENERAL, static_cast<VkImageUsageFlags>(usage)};
}

constexpr vk::ImageUsageFlags ColorUsage = vk::ImageUsageFlagBits::eSampled |
                                           vk::ImageUsageFlagBits::eStorage |
                                           vk::ImageUsageFlagBits::eTransferDst |
                                           vk::ImageUsageFlagBits::eTransferSrc;

} // namespace

FrameGenerator::FrameGenerator(const Instance& instance_, Scheduler& draw_scheduler_,
                               vk::Format surface_format)
    : instance{instance_}, draw_scheduler{draw_scheduler_} {
    const auto physical = instance.GetPhysicalDevice();
    const auto features = physical.getFeatures();
    const auto props = physical.getFormatProperties(surface_format);
    const char* env = std::getenv("BB_FG_DIRECT_COMPOSE");
    direct_compose = !(env && env[0] == '0') && features.shaderStorageImageWriteWithoutFormat &&
                     bool(props.optimalTilingFeatures & vk::FormatFeatureFlagBits::eStorageImage);
}

FrameGenerator::~FrameGenerator() {
    // The presenter waited for the GPU before its members go.
    DestroyResources();
}

bool FrameGenerator::Enabled() const {
    if (failed || BbSettings::Get().frame_gen.load(std::memory_order_relaxed) !=
                      BbSettings::FrameGenFsr3) {
        return false;
    }
    const s64 until = paused_until_ns.load(std::memory_order_relaxed);
    return until == 0 ||
           std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch())
                   .count() >= until;
}

bool FrameGenerator::DlssWanted() {
    const auto& s = BbSettings::Get();
    return s.frame_gen.load(std::memory_order_relaxed) == BbSettings::FrameGenDlss &&
           s.dlss_fg_supported.load(std::memory_order_relaxed);
}

void FrameGenerator::OnFrameStart() {
    // The display pass of the frame just finished: its inputs go to its PrepareFrame (the flip
    // that follows in the command stream).
    inputs_ready = inputs_frame;
    hudless_ready = hudless_frame;
    dlss_direct_ready = dlss_direct_frame;
    dlss_hudless_direct_ready = dlss_hudless_direct_frame;
    dlss_slot_ready = dlss_slot_frame;
    inputs_frame = false;
    hudless_frame = false;
    dlss_direct_frame = false;
    dlss_hudless_direct_frame = false;
}

bool FrameGenerator::BeginFusedCapture(u32 w, u32 h, std::array<float, 2> jitter, float near_plane,
                                       float vertical_fov, const CameraMotion::Matrices& camera,
                                       vk::Image& out_depth_img, vk::ImageView& out_depth_view,
                                       vk::Image& out_motion_img, vk::ImageView& out_motion_view) {
    if (!Capturing()) {
        return false;
    }
    input_width = w;
    input_height = h;
    if (render_width == 0 || w != render_width || h != render_height) {
        return false;
    }
    if (!DlssWanted() || !dlss_fg || !dlss_fg->Available() || resources_fsr) {
        return false;
    }
    u32 dlss_slot = 0;
    if (!dlss_fg->AcquireCaptureSlot(w, h, dlss_slot, out_depth_img, out_depth_view, out_motion_img,
                                     &out_motion_view)) {
        return false;
    }
    input_jitter = jitter;
    input_near = near_plane;
    input_fov = vertical_fov;
    input_camera = camera;
    inputs_frame = true;
    dlss_direct_frame = true;
    dlss_slot_frame = dlss_slot;
    return true;
}

void FrameGenerator::CaptureInputs(Scheduler& scheduler, vk::ImageView source_depth,
                                   vk::Image motion, u32 w, u32 h, std::array<float, 2> jitter,
                                   float near_plane, float vertical_fov,
                                   const CameraMotion::Matrices& camera) {
    if (!Capturing()) {
        return;
    }
    // The render size the resources are made for (Prepare makes them again on a change): this
    // frame then has none, the next one does.
    input_width = w;
    input_height = h;
    if (render_width == 0 || w != render_width || h != render_height || !source_depth || !motion) {
        return;
    }

    vk::Image target_depth_img{};
    vk::ImageView target_depth{};
    vk::Image target_motion{};
    bool direct_dlss = false;
    u32 dlss_slot = 0;

    if (DlssWanted() && dlss_fg && dlss_fg->Available() && !resources_fsr) {
        if (!dlss_fg->AcquireCaptureSlot(w, h, dlss_slot, target_depth_img, target_depth,
                                         target_motion)) {
            return;
        }
        direct_dlss = true;
    } else if (depth_view && vk::Image(motion_image)) {
        target_depth_img = vk::Image(depth_image);
        target_depth = *depth_view;
        target_motion = vk::Image(motion_image);
    } else {
        return;
    }

    input_jitter = jitter;
    input_near = near_plane;
    input_fov = vertical_fov;
    input_camera = camera;
    inputs_frame = true;
    dlss_direct_frame = direct_dlss;
    dlss_slot_frame = dlss_slot;

    scheduler.Record([source_depth, motion, w, h, target_depth, target_motion, target_depth_img,
                      sampler = *sampler, pipeline = *depth_pipeline,
                      layout = *depth_pipeline_layout](vk::CommandBuffer cmdbuf) {
        using Stage = vk::PipelineStageFlagBits2;
        using Access = vk::AccessFlagBits2;
        using Layout = vk::ImageLayout;
        // Source depth was just read by camera_motion compute; motion_image already transitioned
        // to eComputeShader | eTransfer read right before CaptureFrameGenInputs. Both targets are
        // overwritten whole so Undefined -> General is valid on every frame.
        const std::array pre{
            vk::ImageMemoryBarrier2{
                .srcStageMask = Stage::eComputeShader | Stage::eTransfer,
                .srcAccessMask = Access::eNone,
                .dstStageMask = Stage::eComputeShader,
                .dstAccessMask = Access::eShaderStorageWrite,
                .oldLayout = Layout::eUndefined,
                .newLayout = Layout::eGeneral,
                .image = target_depth_img,
                .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1},
            },
            vk::ImageMemoryBarrier2{
                .srcStageMask = Stage::eComputeShader | Stage::eTransfer,
                .srcAccessMask = Access::eNone,
                .dstStageMask = Stage::eTransfer,
                .dstAccessMask = Access::eTransferWrite,
                .oldLayout = Layout::eUndefined,
                .newLayout = Layout::eGeneral,
                .image = target_motion,
                .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1},
            },
        };
        cmdbuf.pipelineBarrier2(
            {.imageMemoryBarrierCount = u32(pre.size()), .pImageMemoryBarriers = pre.data()});

        const vk::DescriptorImageInfo in{.sampler = sampler,
                                         .imageView = source_depth,
                                         .imageLayout = Layout::eGeneral};
        const vk::DescriptorImageInfo out{.imageView = target_depth,
                                          .imageLayout = Layout::eGeneral};
        const std::array<vk::WriteDescriptorSet, 2> writes{{
            {.dstBinding = 0,
             .descriptorCount = 1,
             .descriptorType = vk::DescriptorType::eCombinedImageSampler,
             .pImageInfo = &in},
            {.dstBinding = 1,
             .descriptorCount = 1,
             .descriptorType = vk::DescriptorType::eStorageImage,
             .pImageInfo = &out},
        }};
        cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline);
        cmdbuf.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, layout, 0, writes);
        cmdbuf.dispatch((w + 15) / 16, (h + 7) / 8, 1);

        const vk::ImageCopy region{
            .srcSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1},
            .dstSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1},
            .extent = {w, h, 1},
        };
        cmdbuf.copyImage(motion, Layout::eGeneral, target_motion, Layout::eGeneral, region);

        const vk::MemoryBarrier2 post{
            .srcStageMask = Stage::eComputeShader | Stage::eTransfer,
            .srcAccessMask = Access::eShaderStorageWrite | Access::eTransferWrite,
            .dstStageMask = Stage::eComputeShader | Stage::eTransfer,
            .dstAccessMask = Access::eShaderRead | Access::eTransferRead,
        };
        cmdbuf.pipelineBarrier2({.memoryBarrierCount = 1, .pMemoryBarriers = &post});
    });
}

void FrameGenerator::EnsureHudlessFallback() {
    if (hudless_view_unorm) {
        return;
    }
    const auto device = instance.GetDevice();
    const auto allocator = instance.GetAllocator();
    hudless_image = VideoCore::UniqueImage(device, allocator);
    hudless_image.Create(vk::ImageCreateInfo{
        .flags = vk::ImageCreateFlagBits::eMutableFormat |
                 vk::ImageCreateFlagBits::eExtendedUsage,
        .imageType = vk::ImageType::e2D,
        .format = vk::Format::eR8G8B8A8Unorm,
        .extent = {width, height, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = vk::SampleCountFlagBits::e1,
        .tiling = vk::ImageTiling::eOptimal,
        .usage = ColorUsage,
        .initialLayout = vk::ImageLayout::eUndefined,
    });
    const vk::ImageViewUsageCreateInfo sampled_only{.usage = vk::ImageUsageFlagBits::eSampled};
    hudless_view_unorm = Check(device.createImageViewUnique({
        .pNext = &sampled_only,
        .image = vk::Image(hudless_image),
        .viewType = vk::ImageViewType::e2D,
        .format = vk::Format::eR8G8B8A8Unorm,
        .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1},
    }));
    hudless_view_srgb = Check(device.createImageViewUnique({
        .pNext = &sampled_only,
        .image = vk::Image(hudless_image),
        .viewType = vk::ImageViewType::e2D,
        .format = vk::Format::eR8G8B8A8Srgb,
        .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1},
    }));
}

void FrameGenerator::CaptureHudless(Scheduler& scheduler, vk::Image image, vk::ImageView unorm_view,
                                    vk::ImageView srgb_view, vk::Format format, u32 w, u32 h) {
    if (!WantsHudless() || !image ||
        (format != vk::Format::eR8G8B8A8Unorm && format != vk::Format::eR8G8B8A8Srgb)) {
        return;
    }
    hudless_width = w;
    hudless_height = h;
    if (w != width || h != height) {
        return; // Prepare reports the mismatch
    }
    if (dlss_direct_frame && dlss_fg && dlss_fg->Available()) {
        if (dlss_fg->RecordHudlessDirect(scheduler, image, unorm_view, srgb_view, format, w, h)) {
            dlss_hudless_direct_frame = true;
            hudless_frame = true;
            return;
        }
        EnsureHudlessFallback();
    }
    if (!vk::Image(hudless_image)) {
        return;
    }
    hudless_frame = true;
    scheduler.Record([image, w, h, target = vk::Image(hudless_image)](vk::CommandBuffer cmdbuf) {
        using Stage = vk::PipelineStageFlagBits2;
        using Access = vk::AccessFlagBits2;
        using Layout = vk::ImageLayout;
        const std::array pre{
            vk::ImageMemoryBarrier2{
                .srcStageMask = Stage::eComputeShader | Stage::eColorAttachmentOutput |
                                Stage::eTransfer,
                .srcAccessMask = Access::eShaderWrite | Access::eColorAttachmentWrite |
                                 Access::eTransferWrite,
                .dstStageMask = Stage::eTransfer,
                .dstAccessMask = Access::eTransferRead,
                .oldLayout = Layout::eGeneral,
                .newLayout = Layout::eGeneral,
                .image = image,
                .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1},
            },
            vk::ImageMemoryBarrier2{
                .srcStageMask = Stage::eComputeShader | Stage::eFragmentShader,
                .srcAccessMask = Access::eNone,
                .dstStageMask = Stage::eTransfer,
                .dstAccessMask = Access::eTransferWrite,
                .oldLayout = Layout::eUndefined,
                .newLayout = Layout::eGeneral,
                .image = target,
                .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1},
            },
        };
        cmdbuf.pipelineBarrier2(
            {.imageMemoryBarrierCount = u32(pre.size()), .pImageMemoryBarriers = pre.data()});
        const vk::ImageCopy region{
            .srcSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1},
            .dstSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1},
            .extent = {w, h, 1},
        };
        cmdbuf.copyImage(image, Layout::eGeneral, target, Layout::eGeneral, region);
        const vk::ImageMemoryBarrier2 post{
            .srcStageMask = Stage::eTransfer,
            .srcAccessMask = Access::eTransferWrite,
            .dstStageMask = Stage::eComputeShader | Stage::eFragmentShader,
            .dstAccessMask = Access::eShaderSampledRead,
            .oldLayout = Layout::eGeneral,
            .newLayout = Layout::eGeneral,
            .image = target,
            .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1},
        };
        cmdbuf.pipelineBarrier2({.imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &post});
    });
}

void FrameGenerator::Idle(const char* reason) {
    if (running || (reason != idle_reason && !started_logged)) {
        std::printf("Frame generation: no generated frames: %s\n", reason);
        std::fflush(stdout);
    }
    running = false;
    idle_reason = reason;
    auto& s = BbSettings::Get();
    s.frame_gen_active.store(false, std::memory_order_relaxed);
    if (s.frame_gen.load(std::memory_order_relaxed) != BbSettings::FrameGenDlss) {
        s.frame_gen_shown_fps.store(0.0f, std::memory_order_relaxed);
    }
}

std::optional<FrameGenerator::Job> FrameGenerator::Prepare(vk::Extent2D display,
                                                           vk::Format view_format, bool hdr,
                                                           bool other_scaler, u64 tick) {
    const int setting = BbSettings::Get().frame_gen.load(std::memory_order_relaxed);
    const bool dlss = setting == BbSettings::FrameGenDlss;
    if (setting != last_setting) {
        if (last_setting >= 0 || setting != BbSettings::FrameGenOff) {
            std::printf("Frame generation: %s\n",
                        setting == BbSettings::FrameGenFsr3 ? "FSR 3.1 selected"
                        : dlss                              ? "DLSS selected"
                                                            : "off");
        }
        last_setting = setting;
        need_reset = true;
        if (setting == BbSettings::FrameGenOff) {
            running = false;
            idle_reason = nullptr;
            auto& s = BbSettings::Get();
            s.frame_gen_active.store(false, std::memory_order_relaxed);
            s.frame_gen_shown_fps.store(0.0f, std::memory_order_relaxed);
            s.frame_gen_game_fps.store(0.0f, std::memory_order_relaxed);
        }
    }
    if (record_failed.exchange(false) && !failed) {
        failed = true;
        std::printf("Frame generation: off for this session: FSR 3.1 frame interpolation "
                    "failed to record\n");
    }
    const auto now = Clock::now();
    const float ms = std::chrono::duration<float, std::milli>(now - last_prepare).count();
    frame_ms = ms > 0.0f && ms < 200.0f ? ms : 16.6f;
    last_prepare = now;
    const bool inputs = inputs_ready, hudless = hudless_ready;
    const bool dlss_direct = dlss_direct_ready, dlss_hudless_direct = dlss_hudless_direct_ready;
    const u32 dlss_slot = dlss_slot_ready;
    inputs_ready = hudless_ready = dlss_direct_ready = dlss_hudless_direct_ready = false;
    if ((setting != BbSettings::FrameGenFsr3 && !dlss) || (!dlss && failed)) {
        need_reset = true;
        if (dlss_fg) {
            dlss_fg->CancelCaptureSlot();
        }
        return std::nullopt;
    }
    const char* why = nullptr;
    if (dlss && !DlssWanted()) {
        const char* problem = BbSettings::Get().dlss_fg_problem.load(std::memory_order_relaxed);
        why = problem ? problem : "DLSS Frame Generation is not loaded (restart with it selected)";
    } else if (!dlss && !Enabled()) {
        why = "paused (presenting could not keep up)";
    } else if (hdr && dlss && !DlssFrameGenHdr()) {
        why = "HDR output is on (BB_DLSSG_HDR=0)";
    } else if (other_scaler) {
        why = "the presenter's FSR 1 scaling is on";
    } else if (view_format != vk::Format::eR8G8B8A8Unorm &&
               view_format != vk::Format::eR8G8B8A8Srgb &&
               view_format != vk::Format::eB8G8R8A8Unorm &&
               view_format != vk::Format::eB8G8R8A8Srgb) {
        why = "the display buffer is not 8 bits per channel";
    } else if (input_width != 0 &&
               ((dlss ? resources_fsr || render_width == 0 : !context) ||
                display.width != width || display.height != height ||
                input_width != render_width || input_height != render_height)) {
        const u32 rw = input_width, rh = input_height;
        input_width = input_height = 0;
        need_reset = true;
        if (dlss_fg) {
            dlss_fg->CancelCaptureSlot();
        }
        if (!EnsureResources(display.width, display.height, rw, rh, !dlss) && !dlss) {
            failed = true;
            std::printf("Frame generation: off for this session: FSR 3.1 frame interpolation "
                        "could not be created (%ux%u from %ux%u)\n",
                        display.width, display.height, rw, rh);
            Idle("could not be created");
        }
        return std::nullopt;
    } else if (!inputs) {
        why = "no upscaled game frame (menus, movies, loading screens, or no upscaler)";
    } else if (!hudless) {
        why = hudless_width != width || hudless_height != height
                  ? "the frame without the UI is not the display's size"
                  : "no copy of the frame without the UI";
    }
    if (why) {
        Idle(why);
        need_reset = true;
        if (dlss_fg) {
            dlss_fg->CancelCaptureSlot();
        }
        return std::nullopt;
    }
    Job job;
    job.frame_id = next_frame_id++;
    job.tick = tick;
    job.reset = need_reset;
    job.present = !need_reset;
    need_reset = false;
    job.width = width;
    job.height = height;
    job.render_width = render_width;
    job.render_height = render_height;
    job.jitter = input_jitter;
    job.near_plane = std::max(input_near, 0.001f);
    job.vertical_fov = input_fov > 0.01f && input_fov < 3.1f ? input_fov : 1.0f;
    job.frame_ms = frame_ms;
    job.view_format = view_format;
    job.dlss = dlss;
    job.dlss_direct = dlss && dlss_direct;
    job.dlss_hudless_direct = dlss && dlss_hudless_direct;
    job.dlss_slot = dlss_slot;
    job.camera = input_camera;
    if (dlss) {
        job.present = false; // DLSS-G presents its own frames: no generated presentation frame
    }
    if (!running) {
        running = true;
        idle_reason = nullptr;
        if (!started_logged) {
            started_logged = true;
            std::printf("Frame generation: %s, %ux%u interpolated from %ux%u motion and "
                        "depth, UI from the real frame (%s), present mode %s\n",
                        dlss ? "DLSS (Streamline)" : "FSR 3.1, 2x", width, height, render_width,
                        render_height,
                        dlss ? (job.dlss_hudless_direct ? "direct zero-copy HUD-less" : "HUD-less copy")
                             : (direct_compose ? "fused direct compose" : "HUD-less copy"),
                        std::string(EmulatorSettings.GetPresentMode()).c_str());
        } else {
            std::printf("Frame generation: running again\n");
        }
        std::fflush(stdout);
    }
    if (!dlss) {
        BbSettings::Get().frame_gen_multiplier.store(2, std::memory_order_relaxed);
        BbSettings::Get().frame_gen_active.store(true, std::memory_order_relaxed);
    }
    return job;
}

void FrameGenerator::Retire(u64 completed_tick) {
    u64 completed_id = 0;
    while (!in_flight.empty() && in_flight.front().second <= completed_tick) {
        completed_id = in_flight.front().first;
        in_flight.pop_front();
    }
    if (completed_id && context) {
        ffxVkFsr3_3_1_6FrameGenerationContextRetireFrame(context, completed_id);
    }
}

bool FrameGenerator::Record(vk::CommandBuffer cmdbuf, const Job& job, vk::ImageView real,
                            vk::Image direct_dst_image, vk::ImageView direct_dst_view,
                            const ComposePP& pp) {
    if (job.dlss) {
        return false; // the presenter hands DLSS-G its inputs (vk_streamline.h)
    }
    std::scoped_lock lock{record_mutex};
    if (!context || job.frame_id <= last_recorded_id || job.width != width ||
        job.height != height) {
        return false;
    }
    last_recorded_id = job.frame_id;
    const auto device = instance.GetDevice();
    const vk::Semaphore semaphore = draw_scheduler.GetWorkSemaphore()->Handle();
    if (const auto [result, value] = device.getSemaphoreCounterValue(semaphore);
        result == vk::Result::eSuccess) {
        Retire(value);
    }
    in_flight.emplace_back(job.frame_id, job.tick);

    using Stage = vk::PipelineStageFlagBits2;
    using Access = vk::AccessFlagBits2;
    using Layout = vk::ImageLayout;

    // Targeted compute/transfer barrier before FSR 3.1 optical flow + interpolation (avoids
    // draining graphics/RT stages via eAllCommands).
    const vk::MemoryBarrier2 pre_fsr{
        .srcStageMask = Stage::eComputeShader | Stage::eTransfer,
        .srcAccessMask = Access::eShaderWrite | Access::eTransferWrite,
        .dstStageMask = Stage::eComputeShader,
        .dstAccessMask = Access::eShaderRead | Access::eShaderWrite,
    };
    const vk::ImageMemoryBarrier2 gen_to_write{
        .srcStageMask = Stage::eComputeShader,
        .srcAccessMask = Access::eNone,
        .dstStageMask = Stage::eComputeShader,
        .dstAccessMask = Access::eShaderStorageWrite,
        .oldLayout = Layout::eUndefined,
        .newLayout = Layout::eGeneral,
        .image = vk::Image(generated_image),
        .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1},
    };
    cmdbuf.pipelineBarrier2({.memoryBarrierCount = 1,
                             .pMemoryBarriers = &pre_fsr,
                             .imageMemoryBarrierCount = 1,
                             .pImageMemoryBarriers = &gen_to_write});

    const auto color = FfxImage(vk::Image(hudless_image), vk::Format::eR8G8B8A8Unorm, width,
                                height, ColorUsage);
    FfxVkFsr3_3_1_6FrameGenerationPrepareInfo prepare{};
    prepare.commandBuffer = cmdbuf;
    prepare.color = color;
    prepare.depth = FfxImage(vk::Image(depth_image), vk::Format::eR32Sfloat, render_width,
                             render_height, vk::ImageUsageFlagBits::eSampled |
                                                vk::ImageUsageFlagBits::eStorage);
    prepare.motionVectors = FfxImage(vk::Image(motion_image), vk::Format::eR16G16Sfloat,
                                     render_width, render_height,
                                     vk::ImageUsageFlagBits::eSampled |
                                         vk::ImageUsageFlagBits::eTransferDst);
    prepare.renderWidth = render_width;
    prepare.renderHeight = render_height;
    prepare.jitterOffsetX = job.jitter[0];
    prepare.jitterOffsetY = job.jitter[1];
    prepare.motionVectorScaleX = 1.0f;
    prepare.motionVectorScaleY = 1.0f;
    prepare.frameTimeMilliseconds = job.frame_ms;
    prepare.minLuminance = 0.0f;
    prepare.maxLuminance = 1.0f;
    prepare.transferFunction = FFX_VK_FSR3_3_1_6_FRAMEGEN_TRANSFER_SRGB;
    prepare.cameraNear = job.near_plane;
    prepare.cameraFar = std::max(FarPlane, job.near_plane * 2.0f);
    prepare.viewSpaceToMeters = 1.0f;
    prepare.cameraVerticalFovRadians = job.vertical_fov;
    prepare.frameId = job.frame_id;
    prepare.reset = job.reset ? VK_TRUE : VK_FALSE;
    auto result = ffxVkFsr3_3_1_6FrameGenerationContextRecordPrepare(context, &prepare);
    if (result == FFX_VK_FSR3_3_1_6_FRAMEGEN_OK) {
        FfxVkFsr3_3_1_6FrameGenerationDispatchInfo dispatch{};
        dispatch.commandBuffer = cmdbuf;
        dispatch.color = color;
        dispatch.output = FfxImage(vk::Image(generated_image), vk::Format::eR8G8B8A8Unorm, width,
                                   height, ColorUsage);
        dispatch.displayWidth = width;
        dispatch.displayHeight = height;
        dispatch.frameTimeMilliseconds = job.frame_ms;
        dispatch.cameraNear = prepare.cameraNear;
        dispatch.cameraFar = prepare.cameraFar;
        dispatch.viewSpaceToMeters = 1.0f;
        dispatch.cameraVerticalFovRadians = job.vertical_fov;
        dispatch.minLuminance = 0.0f;
        dispatch.maxLuminance = 1.0f;
        dispatch.transferFunction = FFX_VK_FSR3_3_1_6_FRAMEGEN_TRANSFER_SRGB;
        dispatch.frameId = job.frame_id;
        dispatch.reset = prepare.reset;
        result = ffxVkFsr3_3_1_6FrameGenerationContextRecordDispatch(context, &dispatch);
    }
    if (result != FFX_VK_FSR3_3_1_6_FRAMEGEN_OK) {
        std::printf("Frame generation: FSR 3.1 frame interpolation error %d (frame %llu)\n",
                    int(result), static_cast<unsigned long long>(job.frame_id));
        record_failed.store(true);
        return false;
    }
    if (!job.present) {
        return false; // a reset: history only
    }

    const bool use_direct = direct_compose && direct_dst_image && direct_dst_view;
    const vk::Image dst_image = use_direct ? direct_dst_image : vk::Image(composed_image);
    const vk::ImageView dst_view = use_direct ? direct_dst_view : *composed_view;

    const std::array to_compose{
        vk::ImageMemoryBarrier2{
            .srcStageMask = Stage::eComputeShader,
            .srcAccessMask = Access::eShaderStorageWrite,
            .dstStageMask = Stage::eComputeShader,
            .dstAccessMask = Access::eShaderSampledRead,
            .oldLayout = Layout::eGeneral,
            .newLayout = Layout::eGeneral,
            .image = vk::Image(generated_image),
            .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1},
        },
        vk::ImageMemoryBarrier2{
            .srcStageMask = use_direct ? (Stage::eTransfer | Stage::eComputeShader)
                                       : Stage::eFragmentShader,
            .srcAccessMask = Access::eNone,
            .dstStageMask = Stage::eComputeShader,
            .dstAccessMask = Access::eShaderStorageWrite,
            .oldLayout = Layout::eUndefined,
            .newLayout = Layout::eGeneral,
            .image = dst_image,
            .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1},
        },
    };
    cmdbuf.pipelineBarrier2({.imageMemoryBarrierCount = u32(to_compose.size()),
                             .pImageMemoryBarriers = to_compose.data()});

    const bool srgb = job.view_format == vk::Format::eR8G8B8A8Srgb ||
                      job.view_format == vk::Format::eB8G8R8A8Srgb;
    const bool bgra = job.view_format == vk::Format::eB8G8R8A8Unorm ||
                      job.view_format == vk::Format::eB8G8R8A8Srgb;
    const vk::DescriptorImageInfo real_info{.sampler = *sampler,
                                            .imageView = real,
                                            .imageLayout = Layout::eShaderReadOnlyOptimal};
    // bbport: when the game's display buffer is A8R8G8B8 (BGRA, as in Bloodborne), the raw
    // HUD-less copy from ui_image and FSR 3.1's generated output hold [B,G,R,A] bytes in an
    // RGBA8 image while `real` is viewed as BGRA8 (hardware-swizzled to RGB). Swizzling
    // hudless_tex and generated_tex to {B,G,R,A} aligns their channels bit-for-bit with `real`
    // so frame_gen_compose.comp never treats R!=B scene pixels as UI and preserves true colors.
    const vk::DescriptorImageInfo hudless_info{
        .sampler = *sampler,
        .imageView = bgra ? (srgb ? *hudless_view_srgb_bgra : *hudless_view_unorm_bgra)
                          : (srgb ? *hudless_view_srgb : *hudless_view_unorm),
        .imageLayout = Layout::eGeneral};
    const vk::DescriptorImageInfo generated_info{
        .sampler = *sampler,
        .imageView = bgra ? (srgb ? *generated_view_srgb_bgra : *generated_view_unorm_bgra)
                          : (srgb ? *generated_view_srgb : *generated_view_unorm),
        .imageLayout = Layout::eGeneral};
    const vk::DescriptorImageInfo out_info{.imageView = dst_view,
                                           .imageLayout = Layout::eGeneral};
    const std::array<vk::WriteDescriptorSet, 4> writes{{
        {.dstBinding = 0,
         .descriptorCount = 1,
         .descriptorType = vk::DescriptorType::eCombinedImageSampler,
         .pImageInfo = &real_info},
        {.dstBinding = 1,
         .descriptorCount = 1,
         .descriptorType = vk::DescriptorType::eCombinedImageSampler,
         .pImageInfo = &hudless_info},
        {.dstBinding = 2,
         .descriptorCount = 1,
         .descriptorType = vk::DescriptorType::eCombinedImageSampler,
         .pImageInfo = &generated_info},
        {.dstBinding = 3,
         .descriptorCount = 1,
         .descriptorType = vk::DescriptorType::eStorageImage,
         .pImageInfo = &out_info},
    }};
    const ComposePush push{
        .threshold = UiThreshold,
        .gamma_val = pp.gamma,
        .apply_pp = use_direct ? 1u : 0u,
        .hdr = pp.hdr,
        .srgb_input = pp.srgb_input,
        .srgb_views = srgb ? 1u : 0u,
    };
    cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, *compose_pipeline);
    cmdbuf.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, *compose_pipeline_layout, 0,
                                writes);
    cmdbuf.pushConstants(*compose_pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0,
                         sizeof(push), &push);
    cmdbuf.dispatch((width + 15) / 16, (height + 7) / 8, 1);

    const vk::ImageMemoryBarrier2 post_compose =
        use_direct
            ? vk::ImageMemoryBarrier2{
                  .srcStageMask = Stage::eComputeShader,
                  .srcAccessMask = Access::eShaderStorageWrite,
                  .dstStageMask = Stage::eTransfer,
                  .dstAccessMask = Access::eTransferRead,
                  .oldLayout = Layout::eGeneral,
                  .newLayout = Layout::eGeneral,
                  .image = dst_image,
                  .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1},
              }
            : vk::ImageMemoryBarrier2{
                  .srcStageMask = Stage::eComputeShader,
                  .srcAccessMask = Access::eShaderStorageWrite,
                  .dstStageMask = Stage::eFragmentShader,
                  .dstAccessMask = Access::eShaderSampledRead,
                  .oldLayout = Layout::eGeneral,
                  .newLayout = Layout::eShaderReadOnlyOptimal,
                  .image = dst_image,
                  .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1},
              };
    cmdbuf.pipelineBarrier2(
        {.imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &post_compose});
    return true;
}

void FrameGenerator::CreatePipelines() {
    if (depth_pipeline) {
        return;
    }
    const auto device = instance.GetDevice();
    sampler = Check(device.createSamplerUnique({
        .magFilter = vk::Filter::eNearest,
        .minFilter = vk::Filter::eNearest,
        .mipmapMode = vk::SamplerMipmapMode::eNearest,
        .addressModeU = vk::SamplerAddressMode::eClampToEdge,
        .addressModeV = vk::SamplerAddressMode::eClampToEdge,
        .addressModeW = vk::SamplerAddressMode::eClampToEdge}));
    const auto make = [&](u32 samplers, vk::UniqueDescriptorSetLayout& desc_layout,
                          vk::UniquePipelineLayout& pipeline_layout, u32 push_size,
                          const auto& code) {
        std::array<vk::DescriptorSetLayoutBinding, 4> bindings{};
        for (u32 i = 0; i <= samplers; ++i) {
            bindings[i] = {.binding = i,
                           .descriptorType = i < samplers ? vk::DescriptorType::eCombinedImageSampler
                                                          : vk::DescriptorType::eStorageImage,
                           .descriptorCount = 1,
                           .stageFlags = vk::ShaderStageFlagBits::eCompute};
        }
        desc_layout = Check(device.createDescriptorSetLayoutUnique({
            .flags = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR,
            .bindingCount = samplers + 1,
            .pBindings = bindings.data()}));
        const vk::PushConstantRange push{vk::ShaderStageFlagBits::eCompute, 0, push_size};
        pipeline_layout = Check(device.createPipelineLayoutUnique({
            .setLayoutCount = 1,
            .pSetLayouts = &*desc_layout,
            .pushConstantRangeCount = push_size ? 1u : 0u,
            .pPushConstantRanges = &push}));
        const auto module = CompileSPV(code, device);
        auto pipeline = Check(device.createComputePipelineUnique(
            {}, vk::ComputePipelineCreateInfo{
                    .stage = {.stage = vk::ShaderStageFlagBits::eCompute,
                              .module = module,
                              .pName = "main"},
                    .layout = *pipeline_layout,
                }));
        device.destroyShaderModule(module);
        return pipeline;
    };
    compose_pipeline = make(3, compose_desc_layout, compose_pipeline_layout, sizeof(ComposePush),
                            FRAME_GEN_COMPOSE_COMP);
    depth_pipeline = make(1, depth_desc_layout, depth_pipeline_layout, 0, FRAME_GEN_DEPTH_COMP);
}

void FrameGenerator::DestroyResources() {
    std::scoped_lock lock{record_mutex};
    if (context) {
        ffxVkFsr3_3_1_6FrameGenerationContextDestroy(context);
        context = nullptr;
    }
    in_flight.clear();
    hudless_view_unorm.reset();
    hudless_view_srgb.reset();
    hudless_view_unorm_bgra.reset();
    hudless_view_srgb_bgra.reset();
    generated_view_unorm.reset();
    generated_view_srgb.reset();
    generated_view_unorm_bgra.reset();
    generated_view_srgb_bgra.reset();
    composed_view.reset();
    depth_view.reset();
    hudless_image = VideoCore::UniqueImage();
    generated_image = VideoCore::UniqueImage();
    composed_image = VideoCore::UniqueImage();
    depth_image = VideoCore::UniqueImage();
    motion_image = VideoCore::UniqueImage();
    width = height = render_width = render_height = 0;
    resources_fsr = false;
}

bool FrameGenerator::EnsureResources(u32 w, u32 h, u32 rw, u32 rh, bool fsr) {
    // Recorded commands of earlier frames use the old ones.
    draw_scheduler.Finish();
    DestroyResources();
    CreatePipelines();

    resources_fsr = fsr;
    if (!fsr) {
        // bbport: DLSS Frame Generation writes depth, motion, and HUD-less directly into
        // DlssFrameGen's per-frame slots, so none of FSR's scratch images are allocated here.
        width = w;
        height = h;
        render_width = rw;
        render_height = rh;
        std::printf("Frame generation: DLSS inputs %ux%u (render %ux%u, direct zero-copy slots)\n",
                    w, h, rw, rh);
        return true;
    }

    const auto device = instance.GetDevice();
    const auto allocator = instance.GetAllocator();
    const auto image = [&](VideoCore::UniqueImage& target, vk::Format format, u32 iw, u32 ih,
                           vk::ImageUsageFlags usage, bool srgb_view) {
        target = VideoCore::UniqueImage(device, allocator);
        target.Create(vk::ImageCreateInfo{
            .flags = srgb_view ? vk::ImageCreateFlagBits::eMutableFormat |
                                     vk::ImageCreateFlagBits::eExtendedUsage
                               : vk::ImageCreateFlags{},
            .imageType = vk::ImageType::e2D,
            .format = format,
            .extent = {iw, ih, 1},
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = vk::SampleCountFlagBits::e1,
            .tiling = vk::ImageTiling::eOptimal,
            .usage = usage,
            .initialLayout = vk::ImageLayout::eUndefined,
        });
    };
    const auto view = [&](const VideoCore::UniqueImage& source, vk::Format format,
                          bool sampled_only,
                          vk::ComponentMapping components = {}) {
        const vk::ImageViewUsageCreateInfo usage{.usage = vk::ImageUsageFlagBits::eSampled};
        return Check(device.createImageViewUnique({
            .pNext = sampled_only ? &usage : nullptr,
            .image = vk::Image(source),
            .viewType = vk::ImageViewType::e2D,
            .format = format,
            .components = components,
            .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1}}));
    };
    const vk::ComponentMapping bgra_swizzle{
        vk::ComponentSwizzle::eB, vk::ComponentSwizzle::eG,
        vk::ComponentSwizzle::eR, vk::ComponentSwizzle::eA};
    image(hudless_image, vk::Format::eR8G8B8A8Unorm, w, h, ColorUsage, true);
    image(generated_image, vk::Format::eR8G8B8A8Unorm, w, h, ColorUsage, true);
    if (!direct_compose) {
        image(composed_image, vk::Format::eR16G16B16A16Sfloat, w, h,
              vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eStorage, false);
        composed_view = view(composed_image, vk::Format::eR16G16B16A16Sfloat, false);
    }
    image(depth_image, vk::Format::eR32Sfloat, rw, rh,
          vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eStorage, false);
    image(motion_image, vk::Format::eR16G16Sfloat, rw, rh,
          vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eTransferDst, false);
    hudless_view_unorm = view(hudless_image, vk::Format::eR8G8B8A8Unorm, true);
    hudless_view_srgb = view(hudless_image, vk::Format::eR8G8B8A8Srgb, true);
    hudless_view_unorm_bgra = view(hudless_image, vk::Format::eR8G8B8A8Unorm, true, bgra_swizzle);
    hudless_view_srgb_bgra = view(hudless_image, vk::Format::eR8G8B8A8Srgb, true, bgra_swizzle);
    generated_view_unorm = view(generated_image, vk::Format::eR8G8B8A8Unorm, true);
    generated_view_srgb = view(generated_image, vk::Format::eR8G8B8A8Srgb, true);
    generated_view_unorm_bgra =
        view(generated_image, vk::Format::eR8G8B8A8Unorm, true, bgra_swizzle);
    generated_view_srgb_bgra = view(generated_image, vk::Format::eR8G8B8A8Srgb, true, bgra_swizzle);
    depth_view = view(depth_image, vk::Format::eR32Sfloat, false);

    // Match maxRenderWidth/Height to the actual render resolution (EnsureResources recreates on
    // any render-size change), avoiding 2.25x oversized dilated depth/motion buffers.
    FfxVkFsr3_3_1_6FrameGenerationCreateInfo create{};
    create.physicalDevice = instance.GetPhysicalDevice();
    create.device = device;
    create.maxRenderWidth = rw;
    create.maxRenderHeight = rh;
    create.displayWidth = w;
    create.displayHeight = h;
    create.colorFormat = VK_FORMAT_R8G8B8A8_UNORM;
    FfxVkFsr3_3_1_6FrameGenerationContext* created = nullptr;
    const auto result = ffxVkFsr3_3_1_6FrameGenerationContextCreate(&create, &created);
    if (result != FFX_VK_FSR3_3_1_6_FRAMEGEN_OK || !created) {
        std::printf("Frame generation: FSR 3.1 context creation failed (%d)\n", int(result));
        DestroyResources();
        return false;
    }
    {
        std::scoped_lock lock{record_mutex};
        context = created;
    }
    width = w;
    height = h;
    render_width = rw;
    render_height = rh;
    ToGeneral();
    FfxVkFsr3_3_1_6FrameGenerationMemoryUsage usage{};
    if (ffxVkFsr3_3_1_6FrameGenerationContextGetMemoryUsage(context, &usage) ==
        FFX_VK_FSR3_3_1_6_FRAMEGEN_OK) {
        std::printf("Frame generation: FSR 3.1 context %ux%u (render %ux%u), %llu MiB%s\n", w, h,
                    rw, rh, static_cast<unsigned long long>(usage.totalUsageInBytes >> 20),
                    direct_compose ? ", direct fused compose" : "");
    }
    return true;
}

void FrameGenerator::ToGeneral() {
    std::array<vk::Image, 5> imgs{};
    u32 count = 0;
    const auto add = [&](const VideoCore::UniqueImage& img) {
        if (vk::Image(img)) {
            imgs[count++] = vk::Image(img);
        }
    };
    add(hudless_image);
    add(generated_image);
    add(composed_image);
    add(depth_image);
    add(motion_image);
    if (count == 0) {
        return;
    }
    draw_scheduler.Record([imgs, count](vk::CommandBuffer cmdbuf) {
        std::array<vk::ImageMemoryBarrier2, 5> barriers{};
        for (u32 i = 0; i < count; ++i) {
            barriers[i] = {
                .srcStageMask = vk::PipelineStageFlagBits2::eTopOfPipe,
                .srcAccessMask = vk::AccessFlagBits2::eNone,
                .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader |
                                vk::PipelineStageFlagBits2::eTransfer,
                .dstAccessMask = vk::AccessFlagBits2::eShaderRead |
                                 vk::AccessFlagBits2::eShaderWrite |
                                 vk::AccessFlagBits2::eTransferWrite,
                .oldLayout = vk::ImageLayout::eUndefined,
                .newLayout = vk::ImageLayout::eGeneral,
                .image = imgs[i],
                .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1},
            };
        }
        cmdbuf.pipelineBarrier2({.imageMemoryBarrierCount = count,
                                 .pImageMemoryBarriers = barriers.data()});
    });
}

void FrameGenerator::NoteFlipQueued(int delta, u64 ready_tick) {
    queued_flips.fetch_add(delta, std::memory_order_relaxed);
    std::scoped_lock lock{queued_mutex};
    if (delta > 0) {
        queued_ticks.push_back(ready_tick);
    } else if (delta < 0 && !queued_ticks.empty()) {
        if (ready_tick != 0 && queued_ticks.front() != ready_tick) {
            if (const auto it = std::ranges::find(queued_ticks, ready_tick);
                it != queued_ticks.end()) {
                queued_ticks.erase(it);
                return;
            }
        }
        queued_ticks.pop_front();
    }
}

bool FrameGenerator::ShouldPresentGenerated(vk::Semaphore draw_semaphore) {
    size_t pending = 0;
    u64 next_tick = 0;
    {
        std::scoped_lock lock{queued_mutex};
        pending = queued_ticks.size();
        if (pending > 0) {
            next_tick = queued_ticks.front();
        }
    }
    if (pending >= 2) {
        ++stats_dropped_backlog;
        return false;
    }
    if (pending == 1 && next_tick != 0 && draw_semaphore) {
        const auto [res, completed] = instance.GetDevice().getSemaphoreCounterValue(draw_semaphore);
        if (res == vk::Result::eSuccess && completed >= next_tick) {
            ++stats_dropped_backlog;
            return false;
        }
    }
    return true;
}

void FrameGenerator::WaitForRealSlot(Clock::time_point ready_at, Clock::time_point gen_gpu_done) {
    if (interval_ms <= 0.0) {
        return;
    }
    const double clamped_ms = std::min(interval_ms, 50.0);
    const auto half = std::chrono::duration_cast<Clock::duration>(
        std::chrono::duration<double, std::milli>(clamped_ms * 0.5));
    const auto min_gap = std::chrono::duration_cast<Clock::duration>(
        std::chrono::duration<double, std::milli>(clamped_ms * 0.425));
    const auto max_slot = std::chrono::duration_cast<Clock::duration>(
        std::chrono::duration<double, std::milli>(clamped_ms * 0.72));
    // Target the exact half-frame midpoint after GPU completion of the game frame, while ensuring
    // at least min_gap after generated->present_done actually reached WSI so Mailbox/Immediate
    // never overwrites the generated frame before scanout.
    const auto deadline = std::min(ready_at + max_slot, std::max(ready_at + half, gen_gpu_done + min_gap));
    LanternPacing::WaitUntil(deadline, true);
}

void FrameGenerator::OnRealPresented(Clock::time_point ready_at, double gpu_gap_ms,
                                     bool generated_shown, bool generated_made) {
    const auto now = Clock::now();
    if (last_real != Clock::time_point{}) {
        const double dt = std::chrono::duration<double, std::milli>(ready_at - last_real).count();
        if (dt > 1.0 && dt < 100.0) {
            interval_ms = interval_ms > 0.0 ? interval_ms * 0.9 + dt * 0.1 : dt;
        }
    }
    last_real = ready_at;
    shown_ratio = shown_ratio * 0.9 + (generated_shown ? 2.0 : 1.0) * 0.1;
    if (interval_ms > 0.0) {
        auto& s = BbSettings::Get();
        const float game_fps = float(1000.0 / interval_ms);
        s.frame_gen_game_fps.store(game_fps, std::memory_order_relaxed);
        s.frame_gen_shown_fps.store(game_fps * float(shown_ratio), std::memory_order_relaxed);
    }
    ++stats_real;
    if (!generated_made) {
        ++stats_not_made;
    }
    if (generated_shown && interval_ms > 0.0) {
        ++stats_shown;
        const double cycle = std::chrono::duration<double, std::milli>(now - ready_at).count();
        stats_cycle_ms += cycle;
        stats_gpu_gap_ms += gpu_gap_ms;
        load_avg = load_avg * 0.9 + std::min(cycle / interval_ms, 2.0) * 0.1;
        over_frames = load_avg > 1.15 ? over_frames + 1 : 0;
        if (over_frames >= 30) {
            const auto until = now + std::chrono::seconds(3);
            paused_until_ns.store(
                std::chrono::duration_cast<std::chrono::nanoseconds>(until.time_since_epoch())
                    .count(),
                std::memory_order_relaxed);
            std::printf("Frame generation: paused for 3 s: presenting both frames took %.1f ms "
                        "of the game's %.1f ms frame interval\n",
                        cycle, interval_ms);
            std::fflush(stdout);
            load_avg = 0.0;
            over_frames = 0;
        }
    }
    if (!FrameStats()) {
        return;
    }
    if (stats_start == Clock::time_point{}) {
        stats_start = now;
    }
    const double window = std::chrono::duration<double>(now - stats_start).count();
    if (window >= 5.0) {
        std::printf("Frame generation: %.1f s: game %.1f FPS, shown %.1f FPS, %u generated shown, "
                    "dropped %u (next frame queued), %u real frames without one; gen->real GPU gap "
                    "%.2f ms, present cycle %.2f ms of %.2f ms, load %.2f; VRAM %llu MiB in use\n",
                    window, stats_real / window, (stats_real + stats_shown) / window, stats_shown,
                    stats_dropped_backlog, stats_not_made,
                    stats_shown ? stats_gpu_gap_ms / stats_shown : 0.0,
                    stats_shown ? stats_cycle_ms / stats_shown : 0.0, interval_ms, load_avg,
                    static_cast<unsigned long long>(
                        instance.CanReportMemoryUsage() ? instance.GetDeviceMemoryUsage() >> 20
                                                        : 0));
        std::fflush(stdout);
        stats_start = now;
        stats_real = stats_shown = stats_dropped_backlog = stats_not_made = 0;
        stats_cycle_ms = 0.0;
        stats_gpu_gap_ms = 0.0;
    }
}

} // namespace Vulkan
