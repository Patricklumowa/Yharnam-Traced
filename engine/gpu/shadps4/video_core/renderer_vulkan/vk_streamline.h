// SPDX-License-Identifier: GPL-3.0-or-later
// bbport: NVIDIA DLSS Frame Generation (DLSS-G) through NVIDIA Streamline
// (docs/dlss_frame_generation.md). frame_gen=dlss at start loads sl.interposer.dll (next to the
// engine, NVIDIA-signed) before the Vulkan instance: its vkGetInstanceProcAddr is the engine's
// Vulkan loader from then on, so the instance, the device and the swapchain go through
// Streamline's proxies, which add what its plugins need and let DLSS-G present the real and the
// generated frames. Reflex runs with it, as NVIDIA requires.
//
// Per game frame: the GPU command thread numbers it (Reflex sleep and markers), the frame
// generator writes depth, motion vectors and the HUD-less frame directly into a free DLSS-G
// slot (avoiding duplicate copies), and on the swap thread the frame's constants and tags go out
// right before its present, with a UI alpha image computed directly from the swapchain backbuffer
// (when eSampled is supported) and the HUD-less slot. Streamline runs with eBlockNoClientQueues
// so DLSS-G compute overlaps with the next frame's rendering, synchronized per slot via
// inputsProcessingCompletionFence.

#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <vector>

#include "common/types.h"
#include "video_core/renderer_vulkan/vk_camera_motion.h"
#include "video_core/renderer_vulkan/vk_common.h"
#include "video_core/renderer_vulkan/vk_streamline_loader.h"
#include "video_core/texture_cache/image.h"

namespace Vulkan {

class Instance;
class Scheduler;

/// bbport: DLSS-G with HDR output: the presenter encodes the frame without its UI as it encodes
/// the back buffer (PresentHdr), so the two differ only in the UI, and hands it over as with SDR.
/// BB_DLSSG_HDR=0: no generated frames with HDR output, as before 0.9.37 beta 9.
bool DlssFrameGenHdr();

/// One game frame's DLSS-G inputs: with its presentation frame to the swap thread.
struct DlssFrameInfo {
    u32 index = 0;       ///< Streamline's frame index (0: Streamline is not loaded)
    bool inputs = false; ///< depth, motion vectors and the HUD-less frame are in slot `slot`
    u32 slot = 0;
    u32 render_width = 0, render_height = 0;
    std::array<float, 2> jitter{};
    float near_plane = 0.1f, vertical_fov = 1.0f;
    bool reset = true;
    CameraMotion::Matrices camera{};
};

class DlssFrameGen {
public:
    /// `slots`: number of independent capture/present slots (>= number of presentation frames).
    /// `sdr_format`: swapchain SDR format used for HUD-less frame storage.
    DlssFrameGen(const Instance& instance, Scheduler& draw_scheduler, u32 slots,
                 vk::Format sdr_format);
    ~DlssFrameGen();

    /// Streamline is loaded and DLSS-G runs on this GPU.
    [[nodiscard]] bool Available() const;
    /// Streamline Reflex sleep is actively pacing frames on this session.
    [[nodiscard]] bool ReflexSleepActive() const;

    /// Updates the presenter's expected SDR frame extent (swap thread -> draw thread) so direct
    /// HUD-less capture matches `Frame` dimensions even when output_res != monitor size.
    void SetTargetExtent(u32 width, u32 height) {
        target_extent_packed.store((u64(width) << 32) | u64(height), std::memory_order_relaxed);
    }
    /// Updates the swapchain extent and letterbox fit rect (swap thread -> draw thread) so
    /// direct HUD-less capture can write the fitted swapchain-size image in a single pass.
    void SetPresentLayout(vk::Extent2D swap_extent, vk::Rect2D fit) {
        std::scoped_lock lk{present_layout_mutex};
        present_layout_extent = swap_extent;
        present_layout_fit = fit;
    }

    // GPU command thread.

    /// The index of the game frame being recorded (its Reflex sleep and first markers went out
    /// with the first call), 0 without Streamline.
    u32 CurrentFrame();
    /// Right after the frame's submission (PrepareFrame): marks render submit end.
    void OnRenderSubmitEnd();
    /// After any frames-ahead wait: advances to the next frame, runs Reflex sleep, and marks
    /// the next frame's simulation / render submit start.
    void OnNextFrameStart();
    /// Acquires a free slot for direct depth/motion capture (waits on DLSS-G's completion fence
    /// for that slot if eBlockNoClientQueues is active).
    bool AcquireCaptureSlot(u32 rw, u32 rh, u32& out_slot, vk::Image& out_depth_image,
                            vk::ImageView& out_depth_view, vk::Image& out_motion,
                            vk::ImageView* out_motion_view = nullptr);
    /// Writes the HUD-less frame directly into the active capture slot in `sdr_format`
    /// (avoiding an intermediate copy + second post-process render pass). Returns false if
    /// the caller should fall back to FrameGenerator's hudless image + pp_pass.
    bool RecordHudlessDirect(Scheduler& scheduler, vk::Image src, vk::ImageView src_unorm_view,
                             vk::ImageView src_srgb_view, vk::Format src_format, u32 w, u32 h);
    /// Marks `slot` as owned by a submitted presentation frame (released in ReleaseSlot).
    void CommitSlot(u32 slot);
    /// Cancels an uncommitted capture slot (if the frame was dropped before PrepareFrame).
    void CancelCaptureSlot() {
        active_capture_valid = false;
    }
    /// Ensures `slot`'s HUD-less image exists at `w` x `h` (for pp_pass fallback in PrepareFrame).
    void EnsureSlotHudless(u32 slot, u32 w, u32 h);
    /// Accessors for a slot's HUD-less image (fallback pp_pass in PrepareFrame, Present / PresentHdr).
    [[nodiscard]] vk::Image SlotHudlessImage(u32 slot) const;
    [[nodiscard]] vk::ImageView SlotHudlessView(u32 slot) const;
    [[nodiscard]] vk::Extent2D SlotHudlessExtent(u32 slot) const;
    /// Fallback: makes `slot`'s depth and motion images `w` x `h`.
    void EnsureSlot(u32 slot, u32 w, u32 h);
    /// Fallback: records copies of captured depth & motion into `slot`.
    void RecordInputs(vk::CommandBuffer cmdbuf, u32 slot, vk::Image depth, vk::Image motion,
                      u32 w, u32 h) const;

    // Swap thread.

    /// Releases `slot` back to the draw thread once Present finishes (even on skipped frames).
    void ReleaseSlot(u32 slot);
    /// Waits for DLSS-G to finish reading the shared HDR HUD-less target before overwriting it.
    void WaitHdrInputs();
    /// Into the present command buffer, once the back buffer is complete: computes the UI alpha
    /// image (1 where the back buffer differs from HUD-less, 0 elsewhere).
    /// When `backbuffer_sampled` is true, `backbuffer` must arrive in eShaderReadOnlyOptimal and
    /// is transitioned to ePresentSrcKHR after the compute pass (zero backbuffer copy!).
    /// When `backbuffer_sampled` is false, `backbuffer` arrives and leaves in ePresentSrcKHR.
    void RecordPresent(vk::CommandBuffer cmdbuf, const DlssFrameInfo& info, vk::Image hudless,
                       vk::ImageView hudless_view, vk::Extent2D frame_extent,
                       vk::Image backbuffer, vk::ImageView backbuffer_view,
                       bool backbuffer_sampled, vk::Format format, vk::Extent2D extent,
                       vk::Rect2D fit);
    /// Right before vkQueuePresentKHR: DLSS-G's mode, the frame's constants and tags, the present
    /// start marker. `info` null: not a game frame.
    void BeforePresent(const DlssFrameInfo* info, bool menu_open, bool hdr);
    /// Right after vkQueuePresentKHR: the present end marker, DLSS-G's state, completion fence
    /// tracking, and FPS stats.
    void AfterPresent(const DlssFrameInfo* info, bool hdr);
    /// Before the swapchain is made again (a resize, a fullscreen switch): DLSS-G off first.
    void BeforeSwapchainChange();

private:
    struct Slot {
        VideoCore::UniqueImage depth, motion;
        vk::UniqueImageView depth_view, motion_view;
        u32 width = 0, height = 0;

        VideoCore::UniqueImage hudless;
        vk::UniqueImageView hudless_view;
        u32 hudless_width = 0, hudless_height = 0;
        vk::Rect2D hudless_fit{};

        VideoCore::UniqueImage ui_image;
        vk::UniqueImageView ui_view;
        vk::Extent2D ui_extent{};

        VideoCore::UniqueImage letterbox_image;
        vk::UniqueImageView letterbox_view;
        vk::Format letterbox_format{};
        vk::Extent2D letterbox_extent{};

        std::atomic<bool> in_use{false};
        std::atomic<u64> inputs_fence_value{0};
    };
    void CreatePipeline();
    void CreateHudlessCopyPipeline();
    void EnsureSlotUi(Slot& slot, vk::Extent2D extent);
    void EnsureSlotLetterbox(Slot& slot, vk::Format format, vk::Extent2D extent);
    void EnsureFinalCopy(vk::Format format, vk::Extent2D extent);
    void WaitForFenceValue(u64 needed);
    void WaitAllInputs();
    void SetMode(bool on);

    const Instance& instance;
    Scheduler& draw_scheduler;
    vk::Format sdr_format{};
    bool hudless_storage_write = false;
    bool parallel_queues = true;
    std::atomic<u64> target_extent_packed{0};
    std::mutex present_layout_mutex;
    vk::Extent2D present_layout_extent{};
    vk::Rect2D present_layout_fit{};
    u32 slot_count = 0;
    std::unique_ptr<Slot[]> slots;
    std::mutex slot_mutex;
    std::condition_variable slot_cv;

    // GPU command thread.
    u32 current_frame = 0;
    u32 next_slot = 0;
    u32 active_capture_slot = 0;
    bool active_capture_valid = false;
    vk::UniqueSampler hudless_sampler;
    vk::UniqueDescriptorSetLayout hudless_desc_layout;
    vk::UniquePipelineLayout hudless_pipeline_layout;
    vk::UniquePipeline hudless_copy_pipeline;

    // Cross-thread DLSS-G inputs completion timeline semaphore (written on swap thread in
    // AfterPresent, waited on draw/swap thread before reusing/destroying tagged resources).
    std::atomic<VkSemaphore> inputs_semaphore{VK_NULL_HANDLE};
    std::atomic<u64> max_inputs_fence{0};
    std::atomic<u64> known_inputs_fence{0};
    u64 hdr_inputs_fence = 0;
    bool logged_parallel_active = false;

    // Swap thread.
    VideoCore::UniqueImage final_image;
    vk::UniqueImageView final_view;
    vk::Format final_format{};
    vk::Extent2D final_extent{};
    vk::Format present_format{};
    vk::Extent2D present_extent{};
    vk::UniqueDescriptorSetLayout desc_layout;
    vk::UniquePipelineLayout pipeline_layout;
    vk::UniquePipeline ui_pipeline;
    /// What RecordPresent made for this present: the HUD-less image to tag (the slot's own when
    /// it covers the back buffer) and whether the UI alpha image is valid.
    vk::Image tag_hudless{};
    vk::ImageView tag_hudless_view{};
    u32 tag_slot = 0;
    bool tag_ui = false;
    bool mode_on = false;
    int applied_frames = 0;
    bool applied_dynamic = false;  ///< bbport: DLSSGMode::eDynamic given
    int applied_target_fps = 0;
    /// What the options were last given: the back buffer's format and size, the render size.
    vk::Format options_format{};
    vk::Extent2D options_extent{}, options_render{}, options_applied_render{};
    double presented_avg = 1.0;
    std::chrono::steady_clock::time_point stats_start{};
    u32 stats_frames = 0, stats_presented = 0;
    int applied_reflex = -1;
    bool failed = false;
    std::chrono::steady_clock::time_point last_present{};
    double interval_ms = 0.0;
    u32 status_logged = 0;
};

} // namespace Vulkan
