// SPDX-License-Identifier: GPL-3.0-or-later
// bbport: frame generation, FSR 3.1 frame interpolation and DLSS-G capture plumbing.
// FSR 3.1 (the vendored FireBurn/FSR-Vulkan 3.1.6 C API) makes one frame between two of the
// game's own: 2x the frames shown, at the cost of holding each real frame back by half a frame.
//
// With DLSS Frame Generation (frame_gen=dlss, vk_streamline.h), depth, motion vectors, and the
// HUD-less frame write directly into DlssFrameGen's per-frame slots (zero intermediate copies
// and zero unused FSR images).

#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <deque>
#include <mutex>
#include <optional>

#include "common/types.h"
#include "video_core/renderer_vulkan/vk_camera_motion.h"
#include "video_core/renderer_vulkan/vk_common.h"
#include "video_core/texture_cache/image.h"

struct FfxVkFsr3_3_1_6FrameGenerationContext;

namespace Vulkan {

class DlssFrameGen;
class Instance;
class Scheduler;

class FrameGenerator {
public:
    using Clock = std::chrono::steady_clock;

    struct ComposePP {
        float gamma = 1.0f;
        u32 hdr = 0;
        u32 srgb_input = 0;
    };

    FrameGenerator(const Instance& instance, Scheduler& draw_scheduler, vk::Format surface_format);
    ~FrameGenerator();

    /// Connects DlssFrameGen so DLSS-G captures write directly into its per-frame slots.
    void SetDlssFrameGen(DlssFrameGen* dlss) {
        dlss_fg = dlss;
    }

    /// True when frame_gen_compose.comp writes directly into generated->image with fused PP.
    [[nodiscard]] bool UsesDirectCompose() const {
        return direct_compose;
    }

    /// FSR 3.1 chosen in the menu or lantern.ini, not failed, and not paused by the overload guard.
    [[nodiscard]] bool Enabled() const;
    /// bbport: DLSS Frame Generation chosen, and Streamline runs it on this GPU (vk_streamline.h).
    [[nodiscard]] static bool DlssWanted();
    /// The upscaler's captures are wanted: FSR 3.1 or DLSS Frame Generation.
    [[nodiscard]] bool Capturing() const {
        return Enabled() || DlssWanted();
    }
    /// The swapchain should have one more image (Enabled, also while idle in menus).
    [[nodiscard]] bool WantsExtraImage() const {
        return Enabled();
    }

    // Draw thread (the upscaler).

    /// Start of a frame in the command stream: the inputs below belong to the next frame.
    void OnFrameStart();
    /// Acquires direct DLSS-G capture targets BEFORE camera_motion.RecordMotion so depth (R32F)
    /// and motion (RG16F) are written directly into the slot in one fused dispatch (eliminating
    /// frame_gen_depth.comp and vkCmdCopyImage). Returns true when fused capture is active.
    bool BeginFusedCapture(u32 w, u32 h, std::array<float, 2> jitter, float near_plane,
                           float vertical_fov, const CameraMotion::Matrices& camera,
                           vk::Image& out_depth_img, vk::ImageView& out_depth_view,
                           vk::Image& out_motion_img, vk::ImageView& out_motion_view);
    /// Right after the upscaler's motion pass: the scene depth (`depth_view`, depth aspect,
    /// General layout) and the motion vectors (`motion`, RG16F, General), render size `w` x `h`.
    /// `jitter` in render pixels with the upscaler's sign.
    void CaptureInputs(Scheduler& scheduler, vk::ImageView depth_view, vk::Image motion, u32 w,
                       u32 h, std::array<float, 2> jitter, float near_plane, float vertical_fov,
                       const CameraMotion::Matrices& camera);
    /// The upscaled inputs of this frame were captured (the HUD-less copy is wanted).
    [[nodiscard]] bool WantsHudless() const {
        return inputs_frame && !hudless_frame;
    }
    /// The finished frame before its UI: `image` (RGBA8, General layout), optional UNORM/SRGB
    /// views for direct DLSS-G copy/scale, `w` x `h`.
    void CaptureHudless(Scheduler& scheduler, vk::Image image, vk::ImageView unorm_view,
                        vk::ImageView srgb_view, vk::Format format, u32 w, u32 h);

    // Presenter.

    /// What PrepareFrame's recorded commands need to make this frame's generated one.
    struct Job {
        u64 frame_id = 0; ///< FSR's frame id (from 1, consecutive while running)
        u64 tick = 0;     ///< the draw scheduler tick the commands go out in
        bool reset = false;
        bool present = false;      ///< false on a reset: the generated frame only starts history
        u32 width = 0, height = 0; ///< display (HUD-less, output) size
        u32 render_width = 0, render_height = 0;
        std::array<float, 2> jitter{};
        float near_plane = 0.1f, vertical_fov = 1.0f, frame_ms = 16.6f;
        vk::Format view_format{}; ///< the real frame's view format (RGBA8/BGRA8, Unorm or Srgb)
        /// bbport: DLSS Frame Generation job metadata.
        bool dlss = false;
        bool dlss_direct = false;         ///< depth & motion already in dlss_slot
        bool dlss_hudless_direct = false; ///< HUD-less already in dlss_slot.hudless
        u32 dlss_slot = 0;
        CameraMotion::Matrices camera{};
    };
    /// PrepareFrame (draw thread): a job when this frame can have a generated one; else the
    /// reason is logged on a change and the next one starts over (reset). May wait for the GPU
    /// when the resources are made again (a size change, the first frame).
    std::optional<Job> Prepare(vk::Extent2D display, vk::Format view_format, bool hdr,
                               bool other_scaler, u64 tick);
    /// Records FSR 3.1 interpolation and composition (a recording thread). When `direct_dst_image`
    /// and `direct_dst_view` are provided and `UsesDirectCompose()` is true, composition fuses
    /// post-processing and writes straight into `direct_dst_image` (leaving it in General layout).
    bool Record(vk::CommandBuffer cmdbuf, const Job& job, vk::ImageView real,
                vk::Image direct_dst_image, vk::ImageView direct_dst_view, const ComposePP& pp);
    /// The composed frame (RGBA16F, ShaderReadOnlyOptimal after Record), used only when
    /// `!UsesDirectCompose()`.
    [[nodiscard]] vk::ImageView ComposedView() const {
        return *composed_view;
    }
    /// Fallback captures (General layout) when DLSS direct capture is unavailable.
    [[nodiscard]] vk::Image DepthImage() const {
        return vk::Image(depth_image);
    }
    [[nodiscard]] vk::Image MotionImage() const {
        return vk::Image(motion_image);
    }
    [[nodiscard]] vk::Image HudlessImage() const {
        return vk::Image(hudless_image);
    }
    [[nodiscard]] vk::ImageView HudlessView(bool srgb) const {
        return srgb ? *hudless_view_srgb : *hudless_view_unorm;
    }

    // Swap thread.

    /// A flip was queued for the swap thread (+1) or reached it (-1), with its draw ready_tick.
    void NoteFlipQueued(int delta, u64 ready_tick = 0);
    /// A real frame with a generated one finished on the GPU: whether to show the generated one.
    /// Drops only on a genuine backlog (2+ queued flips, or the next queued flip's GPU work is
    /// already complete), never merely because BB_FRAMES_AHEAD has 1 frame rendering on the GPU.
    bool ShouldPresentGenerated(vk::Semaphore draw_semaphore);
    /// After the generated frame finished presenting on the GPU at `gen_gpu_done` (for a game
    /// frame that became GPU-ready at `ready_at`): waits until the real frame's half-frame slot.
    void WaitForRealSlot(Clock::time_point ready_at, Clock::time_point gen_gpu_done);
    /// After every real frame: when its GPU work finished (`ready_at`), the actual GPU completion
    /// gap between the generated and real presents (`gpu_gap_ms`), and whether a generated frame
    /// was shown. Measures the game's interval, actual shown FPS, overload guard, and stats.
    void OnRealPresented(Clock::time_point ready_at, double gpu_gap_ms, bool generated_shown,
                         bool generated_made);

private:
    /// `fsr`: with the FSR 3.1 context (DLSS Frame Generation skips all FSR images).
    bool EnsureResources(u32 w, u32 h, u32 rw, u32 rh, bool fsr);
    void EnsureHudlessFallback();
    void DestroyResources();
    /// Records the images' first barrier (Undefined to General).
    void ToGeneral();
    void CreatePipelines();
    void Idle(const char* reason);
    void Retire(u64 completed_tick);

    const Instance& instance;
    Scheduler& draw_scheduler;
    DlssFrameGen* dlss_fg = nullptr;
    bool direct_compose = false;

    // Draw thread.
    bool inputs_frame = false;  ///< this frame's inputs were captured
    bool hudless_frame = false; ///< ... and its HUD-less copy
    bool dlss_direct_frame = false;
    bool dlss_hudless_direct_frame = false;
    u32 dlss_slot_frame = 0;
    bool inputs_ready = false, hudless_ready = false; ///< for the next PrepareFrame
    bool dlss_direct_ready = false, dlss_hudless_direct_ready = false;
    u32 dlss_slot_ready = 0;
    u32 input_width = 0, input_height = 0, hudless_width = 0, hudless_height = 0;
    std::array<float, 2> input_jitter{};
    float input_near = 0.1f, input_fov = 1.0f;
    CameraMotion::Matrices input_camera{};
    bool resources_fsr = false; ///< the resources have the FSR 3.1 context
    bool need_reset = true;
    u64 next_frame_id = 1;
    Clock::time_point last_prepare{};
    float frame_ms = 16.6f;
    bool running = false; ///< logged state
    const char* idle_reason = nullptr;
    bool started_logged = false;
    int last_setting = -1;

    // Resources (made on the draw thread after the GPU is idle).
    u32 width = 0, height = 0, render_width = 0, render_height = 0;
    FfxVkFsr3_3_1_6FrameGenerationContext* context = nullptr;
    VideoCore::UniqueImage hudless_image;   ///< RGBA8 Unorm (FSR + DLSS fallback only)
    VideoCore::UniqueImage generated_image; ///< FSR's output, RGBA8 Unorm
    VideoCore::UniqueImage composed_image;  ///< RGBA16F (allocated only when !direct_compose)
    VideoCore::UniqueImage depth_image;     ///< R32F, render size (FSR only)
    VideoCore::UniqueImage motion_image;    ///< RG16F, render size (FSR only)
    vk::UniqueImageView hudless_view_unorm, hudless_view_srgb;
    vk::UniqueImageView hudless_view_unorm_bgra, hudless_view_srgb_bgra;
    vk::UniqueImageView generated_view_unorm, generated_view_srgb;
    vk::UniqueImageView generated_view_unorm_bgra, generated_view_srgb_bgra;
    vk::UniqueImageView composed_view, depth_view;
    vk::UniqueSampler sampler;
    vk::UniqueDescriptorSetLayout compose_desc_layout, depth_desc_layout;
    vk::UniquePipelineLayout compose_pipeline_layout, depth_pipeline_layout;
    vk::UniquePipeline compose_pipeline, depth_pipeline;
    bool failed = false;

    // Recording threads.
    std::mutex record_mutex;
    std::deque<std::pair<u64, u64>> in_flight; ///< (frame id, tick) not yet retired
    u64 last_recorded_id = 0;
    std::atomic<bool> record_failed{false};

    // Swap thread.
    std::mutex queued_mutex;
    std::deque<u64> queued_ticks; ///< ready_tick of flips queued behind the current one
    std::atomic<int> queued_flips{0};
    std::atomic<s64> paused_until_ns{0};
    Clock::time_point last_real{};
    double interval_ms = 0.0; ///< smoothed GPU game frame interval
    double shown_ratio = 1.0; ///< smoothed presented frames per game frame (1.0..2.0)
    double load_avg = 0.0;    ///< hitch-tolerant average of (present cycle / interval)
    u32 over_frames = 0;
    // BB_FRAME_STATS (5 s windows).
    Clock::time_point stats_start{};
    u32 stats_real = 0, stats_shown = 0, stats_dropped_backlog = 0, stats_not_made = 0;
    double stats_cycle_ms = 0.0;
    double stats_gpu_gap_ms = 0.0;
};

} // namespace Vulkan
