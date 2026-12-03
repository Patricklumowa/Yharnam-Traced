// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include "video_core/renderer_vulkan/vk_dlss.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_optiscaler.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_streamline.h"
#include "bbport_settings.h"

namespace Vulkan {

namespace {

// The NGX interface, as the driver's core exports it (NVIDIA DLSS SDK 310.x, NGX API 1.5).
// Calls are cdecl, which is the platform calling convention on x86-64.
using NgxResult = unsigned int;
constexpr bool Failed(NgxResult r) {
    return (r & 0xFFF00000u) == 0xBAD00000u;
}
constexpr unsigned kNgxApiVersion = 0x15;
constexpr int kFeatureSuperSampling = 1;
constexpr int kFeatureRayReconstruction = 13;
constexpr unsigned long long kApplicationId = 231313132; // NVIDIA's id for unregistered apps

enum DlssFlags : int {
    FlagIsHdr = 1 << 0,
    FlagMvLowRes = 1 << 1,
    FlagAutoExposure = 1 << 6,
};
// NVSDK_NGX_PerfQuality_Value
enum PerfQuality : int { MaxPerf = 0, Balanced = 1, MaxQuality = 2, UltraPerformance = 3, Dlaa = 5 };

struct NgxParameter; ///< NVSDK_NGX_Parameter: a C++ interface implemented by the core
struct NgxHandle;

struct PathListInfo {
    const wchar_t* const* path;
    unsigned int length;
};
using LogCallback = void (*)(const char* message, int level, int feature);
struct LoggingInfo {
    LogCallback callback;
    int minimum_level; ///< 0 off, 1 on, 2 verbose
    bool disable_other_sinks;
};
struct FeatureCommonInfo {
    PathListInfo path_list;
    void* internal_data;
    LoggingInfo logging;
};

struct ImageViewInfoVk {
    VkImageView image_view;
    VkImage image;
    VkImageSubresourceRange subresource_range;
    VkFormat format;
    unsigned int width;
    unsigned int height;
};
struct BufferInfoVk {
    VkBuffer buffer;
    unsigned int size_in_bytes;
};
struct ResourceVk {
    union {
        ImageViewInfoVk image_view_info;
        BufferInfoVk buffer_info;
    } resource;
    int type; ///< 0 image view, 1 buffer
    bool read_write;
};

using PFN_InitExt2 = NgxResult (*)(unsigned long long app_id, const wchar_t* data_path,
                                   VkInstance, VkPhysicalDevice, VkDevice, PFN_vkGetInstanceProcAddr,
                                   PFN_vkGetDeviceProcAddr, unsigned version,
                                   const FeatureCommonInfo*);
using PFN_GetParameters = NgxResult (*)(NgxParameter**);
using PFN_DestroyParameters = NgxResult (*)(NgxParameter*);
using PFN_CreateFeature1 = NgxResult (*)(VkDevice, VkCommandBuffer, int feature, NgxParameter*,
                                         NgxHandle**);
using PFN_EvaluateFeature = NgxResult (*)(VkCommandBuffer, const NgxHandle*, const NgxParameter*,
                                          void* progress_callback);
using PFN_ReleaseFeature = NgxResult (*)(NgxHandle*);
// The raw NGX core export also writes the number of remaining devices.
// The SDK's single-argument public wrapper normally supplies this storage.
using PFN_Shutdown1 = NgxResult (*)(VkDevice, unsigned int& devices_left);

// NVSDK_NGX_Parameter declares Set and Get overloads for unsigned long long, float, double,
// unsigned int, int, two D3D resource pointers and void*, then Reset. Calls go through its
// vtable: MSVC (the Windows core) lays an overload set out in reverse order of declaration,
// the Itanium ABI (Linux core) in declaration order. This build may use either ABI itself, so
// the slots are fixed here rather than taken from a C++ declaration.
#ifdef _WIN32
enum ParamSlot : int { SetVoid = 0, SetInt = 3, SetUint = 4, SetFloat = 6,
                       GetVoid = 8, GetInt = 11, GetUint = 12, GetFloat = 14 };
#else
enum ParamSlot : int { SetFloat = 1, SetUint = 3, SetInt = 4, SetVoid = 7,
                       GetFloat = 9, GetUint = 11, GetInt = 12, GetVoid = 15 };
#endif

template <typename Fn>
Fn Slot(NgxParameter* p, int slot) {
    return reinterpret_cast<Fn>((*reinterpret_cast<void***>(p))[slot]);
}
void SetI(NgxParameter* p, const char* name, int v) {
    Slot<void (*)(NgxParameter*, const char*, int)>(p, SetInt)(p, name, v);
}
void SetUI(NgxParameter* p, const char* name, unsigned v) {
    Slot<void (*)(NgxParameter*, const char*, unsigned)>(p, SetUint)(p, name, v);
}
void SetF(NgxParameter* p, const char* name, float v) {
    Slot<void (*)(NgxParameter*, const char*, float)>(p, SetFloat)(p, name, v);
}
void SetP(NgxParameter* p, const char* name, void* v) {
    Slot<void (*)(NgxParameter*, const char*, void*)>(p, SetVoid)(p, name, v);
}
/// bbport: NVSDK_NGX_DLSS_Hint_Render_Preset (0 the DLL's default, 1 A ... 11 K): dlss_preset in
/// lantern.ini, BB_DLSS_PRESET overrides it ("k" when neither); live from the menu.
unsigned DlssPreset(int quality);
/// The same preset for every quality mode: the feature is created again when the mode changes.
void SetPreset(NgxParameter* p, unsigned preset) {
    for (const char* name : {"DLSS.Hint.Render.Preset.DLAA", "DLSS.Hint.Render.Preset.Quality",
                             "DLSS.Hint.Render.Preset.Balanced", "DLSS.Hint.Render.Preset.Performance",
                             "DLSS.Hint.Render.Preset.UltraPerformance",
                             "DLSS.Hint.Render.Preset.UltraQuality"}) {
        SetUI(p, name, preset);
    }
}
void SetRrPreset(NgxParameter* p, unsigned preset) {
    for (const char* name : {"RayReconstruction.Hint.Render.Preset.DLAA",
                             "RayReconstruction.Hint.Render.Preset.Quality",
                             "RayReconstruction.Hint.Render.Preset.Balanced",
                             "RayReconstruction.Hint.Render.Preset.Performance",
                             "RayReconstruction.Hint.Render.Preset.UltraPerformance",
                             "RayReconstruction.Hint.Render.Preset.UltraQuality"}) {
        SetUI(p, name, preset);
    }
}
NgxResult GetI(NgxParameter* p, const char* name, int* v) {
    return Slot<NgxResult (*)(NgxParameter*, const char*, int*)>(p, GetInt)(p, name, v);
}
NgxResult GetUI(NgxParameter* p, const char* name, unsigned* v) {
    return Slot<NgxResult (*)(NgxParameter*, const char*, unsigned*)>(p, GetUint)(p, name, v);
}
NgxResult GetF(NgxParameter* p, const char* name, float* v) {
    return Slot<NgxResult (*)(NgxParameter*, const char*, float*)>(p, GetFloat)(p, name, v);
}

void Log(const char* message, int, int) {
    std::printf("DLSS: NGX %s%s", message,
                *message && message[std::strlen(message) - 1] == '\n' ? "" : "\n");
}

bool IsFloatFormat(vk::Format f) {
    switch (f) {
    case vk::Format::eR16G16B16A16Sfloat:
    case vk::Format::eR32G32B32A32Sfloat:
    case vk::Format::eB10G11R11UfloatPack32:
    case vk::Format::eR16G16B16Sfloat:
        return true;
    default:
        return false;
    }
}

int Quality(int preset) {
    switch (preset) {
    case BbSettings::NativeAA:
        return Dlaa;
    case BbSettings::Quality:
        return MaxQuality;
    case BbSettings::Balanced:
        return Balanced;
    case BbSettings::Performance:
        return MaxPerf;
    default:
        return UltraPerformance;
    }
}

/// The preset for a quality mode: dlss_preset, or with "auto" the model NVIDIA's DLSS 4.5 pairs
/// with the mode (M for Performance, L for Ultra Performance, K for the others).
unsigned DlssPreset(int quality) {
    const int preset = BbSettings::Get().dlss_preset.load(std::memory_order_relaxed);
    if (preset == BbSettings::DlssPresetAuto) {
        return unsigned(quality == MaxPerf            ? BbSettings::DlssPresetM
                        : quality == UltraPerformance ? BbSettings::DlssPresetL
                                                      : BbSettings::DlssPresetK);
    }
    return unsigned(std::clamp(preset, BbSettings::DlssPresetDefault, BbSettings::DlssPresetMax));
}

ResourceVk Resource(const Fsr4Upscaler::Image& image, vk::ImageAspectFlags aspect, bool rw) {
    ResourceVk r{};
    r.resource.image_view_info = {
        .image_view = static_cast<VkImageView>(image.view),
        .image = static_cast<VkImage>(image.image),
        .subresource_range = {static_cast<VkImageAspectFlags>(aspect), 0, 1, 0, 1},
        .format = static_cast<VkFormat>(image.format),
        .width = image.width,
        .height = image.height,
    };
    r.type = 0;
    r.read_write = rw;
    return r;
}

} // namespace

struct DlssUpscaler::Impl {
    const Instance& instance;
    Scheduler& scheduler;
    bool available = false;
    bool ray_reconstruction_available = false;
    bool rr_failed = false;
    bool fatal = false;
    u32 rr_missing_streak = 0;
    Fsr4Upscaler::RayReconGuides last_valid_rr{};
    std::string problem;
    unsigned applied_preset = 0; ///< the render preset the feature was created with (0: default)

#ifdef _WIN32
    HMODULE core = nullptr;
#else
    void* core = nullptr;
#endif
    PFN_InitExt2 init = nullptr;
    PFN_GetParameters get_capability_parameters = nullptr;
    PFN_GetParameters allocate_parameters = nullptr;
    PFN_DestroyParameters destroy_parameters = nullptr;
    PFN_CreateFeature1 create_feature = nullptr;
    PFN_EvaluateFeature evaluate_feature = nullptr;
    PFN_ReleaseFeature release_feature = nullptr;
    PFN_Shutdown1 shutdown = nullptr;

    bool initialized = false;
    NgxParameter* capabilities = nullptr;
    NgxParameter* params = nullptr;
    NgxHandle* feature = nullptr;
    struct Key {
        u32 render_width, render_height, out_width, out_height;
        int quality;
        bool hdr;
        unsigned preset; ///< the one asked for (a refused one stays the key: not retried each frame)
        bool auto_exposure; ///< bbport: dlss_auto_exposure (HDR inputs have it regardless)
        bool ray_recon;     ///< bbport: true when using NVSDK_NGX_Feature_RayReconstruction (nvngx_dlssd)
        bool operator==(const Key&) const = default;
    } key{};

    /// OptiScaler's NGX calls may run vkDeviceWaitIdle (a feature released or its backend
    /// changed), which needs every queue externally synchronized: they go out under the lock
    /// our submissions and presents take (BB_OPTISCALER_NGX_LOCK).
    const bool ngx_lock = OptiScaler::Part("BB_OPTISCALER_NGX_LOCK");
    std::unique_lock<std::mutex> QueueLock() {
        return ngx_lock ? std::unique_lock{Scheduler::submit_mutex} : std::unique_lock<std::mutex>{};
    }

    Impl(const Instance& instance_, Scheduler& scheduler_)
        : instance{instance_}, scheduler{scheduler_} {}

    void Fail(std::string why, bool permanent) {
        if (problem != why) {
            std::printf("DLSS: %s\n", why.c_str());
        }
        problem = std::move(why);
        fatal = fatal || permanent;
    }

    template <typename Fn>
    bool Load(Fn& fn, const char* name) {
#ifdef _WIN32
        fn = reinterpret_cast<Fn>(GetProcAddress(core, name));
#else
        fn = reinterpret_cast<Fn>(dlsym(core, name));
#endif
        return fn != nullptr;
    }

    bool LoadCore() {
#ifdef _WIN32
        // The driver records its NGX core under this key (nvsdk_ngx_loader.h does the same).
        wchar_t dir[MAX_PATH];
        DWORD size = sizeof(dir);
        if (RegGetValueW(HKEY_LOCAL_MACHINE, L"SOFTWARE\\NVIDIA Corporation\\Global\\NGXCore",
                         L"FullPath", RRF_RT_REG_SZ, nullptr, dir, &size) == ERROR_SUCCESS) {
            core = LoadLibraryW((std::wstring(dir) + L"\\_nvngx.dll").c_str());
        }
        // bbport: some driver installs (laptops) leave that key out; the core is then in the
        // display driver's DriverStore folder (nv*.inf_amd64_*), the newest one in use.
        if (!core) {
            wchar_t windows[MAX_PATH];
            const UINT length = GetSystemDirectoryW(windows, MAX_PATH);
            if (length > 0 && length < MAX_PATH) {
                const std::wstring repo = std::wstring(windows) + L"\\DriverStore\\FileRepository\\";
                WIN32_FIND_DATAW found;
                std::wstring newest;
                FILETIME newest_time{};
                const HANDLE find = FindFirstFileW((repo + L"nv*").c_str(), &found);
                if (find != INVALID_HANDLE_VALUE) {
                    do {
                        if (!(found.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) continue;
                        const std::wstring file = repo + found.cFileName + L"\\_nvngx.dll";
                        WIN32_FILE_ATTRIBUTE_DATA info;
                        if (GetFileAttributesExW(file.c_str(), GetFileExInfoStandard, &info) &&
                            CompareFileTime(&info.ftLastWriteTime, &newest_time) > 0) {
                            newest = file;
                            newest_time = info.ftLastWriteTime;
                        }
                    } while (FindNextFileW(find, &found));
                    FindClose(find);
                }
                if (!newest.empty()) core = LoadLibraryW(newest.c_str());
            }
        }
#else
        core = dlopen("libnvidia-ngx.so.1", RTLD_NOW);
#endif
        if (!core) {
            Fail("NVIDIA NGX core not found (an NVIDIA driver with DLSS support is needed)", true);
            return false;
        }
        if (!Load(init, "NVSDK_NGX_VULKAN_Init_Ext2") ||
            !Load(get_capability_parameters, "NVSDK_NGX_VULKAN_GetCapabilityParameters") ||
            !Load(allocate_parameters, "NVSDK_NGX_VULKAN_AllocateParameters") ||
            !Load(destroy_parameters, "NVSDK_NGX_VULKAN_DestroyParameters") ||
            !Load(create_feature, "NVSDK_NGX_VULKAN_CreateFeature1") ||
            !Load(evaluate_feature, "NVSDK_NGX_VULKAN_EvaluateFeature") ||
            !Load(release_feature, "NVSDK_NGX_VULKAN_ReleaseFeature") ||
            !Load(shutdown, "NVSDK_NGX_VULKAN_Shutdown1")) {
            Fail("the NVIDIA NGX core lacks the Vulkan entry points", true);
            return false;
        }
        return true;
    }

    /// Directories searched for nvngx_dlss: BB_DLSS_DIR, then the executable's directory.
    std::vector<std::wstring> SearchPaths() {
        std::vector<std::wstring> paths;
        if (const char* env = std::getenv("BB_DLSS_DIR"); env && *env) {
            paths.push_back(std::filesystem::path(env).wstring());
        }
#ifdef _WIN32
        wchar_t exe[MAX_PATH];
        if (GetModuleFileNameW(nullptr, exe, MAX_PATH)) {
            paths.push_back(std::filesystem::path(exe).parent_path().wstring());
        }
#else
        std::error_code ec;
        const auto exe = std::filesystem::read_symlink("/proc/self/exe", ec);
        if (!ec) {
            paths.push_back(exe.parent_path().wstring());
        }
#endif
        return paths;
    }

    /// Checks the parameter vtable slots: values set through it read back unchanged.
    bool ParameterAbiOk(NgxParameter* p) {
        SetI(p, "bbport.Probe.I", 0x5A5A);
        SetUI(p, "bbport.Probe.UI", 77u);
        SetF(p, "bbport.Probe.F", 1.25f);
        int i = 0;
        unsigned ui = 0;
        float f = 0.0f;
        return !Failed(GetI(p, "bbport.Probe.I", &i)) && i == 0x5A5A &&
               !Failed(GetUI(p, "bbport.Probe.UI", &ui)) && ui == 77u &&
               !Failed(GetF(p, "bbport.Probe.F", &f)) && f == 1.25f;
    }

    void Initialize() {
        if (!instance.IsDlssCapable()) {
            Fail("the Vulkan device lacks VK_NVX_binary_import / VK_NVX_image_view_handle "
                 "(DLSS needs an NVIDIA RTX GPU)",
                 true);
            return;
        }
        if (!LoadCore()) {
            return;
        }
        std::error_code ec;
        const auto data_dir = std::filesystem::temp_directory_path(ec) / "lantern-ngx";
        std::filesystem::create_directories(data_dir, ec);
        const std::wstring data_path = data_dir.wstring();
        const auto paths = SearchPaths();
        std::vector<const wchar_t*> path_ptrs;
        for (const auto& p : paths) {
            path_ptrs.push_back(p.c_str());
        }
        const FeatureCommonInfo info{
            .path_list = {path_ptrs.data(), static_cast<unsigned>(path_ptrs.size())},
            .internal_data = nullptr,
            .logging = {&Log, std::getenv("BB_DLSS_LOG") ? 2 : 0, false},
        };
        const auto& dispatcher = VULKAN_HPP_DEFAULT_DISPATCHER;
        const NgxResult r =
            init(kApplicationId, data_path.c_str(), VkInstance(instance.GetInstance()),
                 VkPhysicalDevice(instance.GetPhysicalDevice()), VkDevice(instance.GetDevice()),
                 dispatcher.vkGetInstanceProcAddr, dispatcher.vkGetDeviceProcAddr, kNgxApiVersion,
                 &info);
        if (Failed(r)) {
            Fail(fmt_hex("NGX initialization failed", r), true);
            return;
        }
        initialized = true;
        if (Failed(get_capability_parameters(&capabilities)) || !capabilities) {
            Fail("NGX capability query failed", true);
            return;
        }
        if (!ParameterAbiOk(capabilities)) {
            Fail("NGX parameter interface mismatch (unexpected vtable layout)", true);
            return;
        }
        int dlss_available = 0, needs_driver = 0;
        GetI(capabilities, "SuperSampling.NeedsUpdatedDriver", &needs_driver);
        if (Failed(GetI(capabilities, "SuperSampling.Available", &dlss_available)) ||
            !dlss_available) {
            int init_result = 0;
            GetI(capabilities, "SuperSampling.FeatureInitResult", &init_result);
            Fail(needs_driver ? "DLSS needs a newer NVIDIA driver"
                              : fmt_hex("DLSS unavailable (nvngx_dlss not found next to the "
                                        "executable or in BB_DLSS_DIR; tools/fetch_dlss.sh)",
                                        unsigned(init_result)),
                 true);
            return;
        }
        if (Failed(allocate_parameters(&params)) || !params) {
            Fail("NGX parameter allocation failed", true);
            return;
        }
        available = true;
        std::printf("DLSS: Super Resolution available (NGX core loaded)\n");
        if (capabilities) {
            int rr_avail = 0;
            if (!Failed(GetI(capabilities, "SuperSamplingDenoising.Available", &rr_avail)) && rr_avail) {
                ray_reconstruction_available = true;
                BbSettings::Get().pt_dlss_rr_supported.store(true, std::memory_order_relaxed);
                std::printf("DLSS: Ray Reconstruction (nvngx_dlssd) available\n");
            }
        }
    }

    static std::string fmt_hex(const char* what, unsigned value) {
        char text[256];
        std::snprintf(text, sizeof(text), "%s (0x%08x)", what, value);
        return text;
    }

    bool Record(const Fsr4Upscaler::Frame& f) {
        if (!available) {
            return false;
        }
        // bbport: a scene at the output size (a native scene) is DLAA, whatever the preset.
        const bool native = f.render_width == f.output.width && f.render_height == f.output.height;
        const int quality = native ? int(Dlaa) : Quality(f.preset);
        const bool rr_guides_fresh = f.ray_recon.valid &&
                                     f.ray_recon.diffuse_albedo.view && f.ray_recon.specular_albedo.view &&
                                     f.ray_recon.normals_roughness.view &&
                                     f.ray_recon.diffuse_albedo.width == f.render_width &&
                                     f.ray_recon.diffuse_albedo.height == f.render_height;
        const bool loading_screen = f.reset;
        const bool rr_user_on = f.ray_recon.valid || (feature && key.ray_recon && rr_missing_streak < 2u);
        if (rr_guides_fresh && !loading_screen) {
            rr_missing_streak = 0;
            last_valid_rr = f.ray_recon;
        } else if (rr_user_on && feature && key.ray_recon && !loading_screen && !f.reset) {
            ++rr_missing_streak;
        } else {
            rr_missing_streak = 999u;
            last_valid_rr = {};
        }
        // Tight 2-frame hysteresis prevents DLSS-RR <-> DLSS-SR ping-pong on single skipped frames
        // while never feeding stale G-buffer guides/camera matrices across loading screens or cuts.
        const bool rr_hold_transient = !rr_guides_fresh && rr_user_on && feature && key.ray_recon &&
                                       !loading_screen && !f.reset &&
                                       rr_missing_streak <= 2u && last_valid_rr.valid &&
                                       last_valid_rr.diffuse_albedo.width == f.render_width &&
                                       last_valid_rr.diffuse_albedo.height == f.render_height;
        const bool want_rr = ray_reconstruction_available && !rr_failed && (rr_guides_fresh || rr_hold_transient);
        const auto& active_rr = rr_guides_fresh ? f.ray_recon : last_valid_rr;
        Key wanted{f.render_width, f.render_height, f.output.width, f.output.height,
                   quality, IsFloatFormat(f.color.format),
                   DlssPreset(quality),
                   BbSettings::Get().dlss_auto_exposure.load(std::memory_order_relaxed),
                   want_rr};
        bool force_reset = false;
        if (!feature || !(wanted == key)) {
            const bool mode_switched = feature && (key.ray_recon != wanted.ray_recon);
            if (feature) {
                scheduler.WaitSubmittedWork();
                const auto lock = QueueLock();
                release_feature(feature);
                feature = nullptr;
            }
            if (mode_switched && params) {
                // Fresh parameter bag prevents stale DLSS-RR keys from polluting DLSS-SR (and vice versa).
                destroy_parameters(params);
                params = nullptr;
                if (Failed(allocate_parameters(&params)) || !params) {
                    Fail("NGX parameter re-allocation failed", true);
                    return false;
                }
                force_reset = true;
            }
            auto set_common_create = [&] {
                SetUI(params, "CreationNodeMask", 1);
                SetUI(params, "VisibilityNodeMask", 1);
                SetUI(params, "Width", wanted.render_width);
                SetUI(params, "Height", wanted.render_height);
                SetUI(params, "OutWidth", wanted.out_width);
                SetUI(params, "OutHeight", wanted.out_height);
                SetI(params, "PerfQualityValue", wanted.quality);
                int flags = FlagMvLowRes;
                if (wanted.hdr) {
                    flags |= FlagIsHdr | FlagAutoExposure;
                } else if (wanted.auto_exposure) {
                    flags |= FlagAutoExposure;
                }
                SetI(params, "DLSS.Feature.Create.Flags", flags);
                SetI(params, "DLSS.Enable.Output.Subrects", 0);
            };

            NgxResult r = 0;
            if (wanted.ray_recon) {
                set_common_create();
                SetI(params, "DLSS.Denoise.Mode", 1);    // NVSDK_NGX_DLSS_Denoise_Mode_DLUnified
                SetUI(params, "DLSS.Roughness.Mode", 1); // NVSDK_NGX_DLSS_Roughness_Mode_Packed (normals.w)
                SetUI(params, "DLSS.Use.HW.Depth", 1);   // NVSDK_NGX_DLSS_Depth_Type_HW
                // Try Transformer Preset E (5) -> D (4) -> Default (0)
                const unsigned rr_presets[]{5u, 4u, 0u};
                unsigned chosen_rr = 0u;
                for (unsigned rp : rr_presets) {
                    SetRrPreset(params, rp);
                    const auto lock = QueueLock();
                    r = create_feature(VkDevice(instance.GetDevice()), VkCommandBuffer(f.cmdbuf),
                                       kFeatureRayReconstruction, params, &feature);
                    if (!Failed(r) && feature) {
                        chosen_rr = rp;
                        break;
                    }
                    feature = nullptr;
                }
                if (!feature) {
                    std::printf("DLSS: Ray Reconstruction creation failed (0x%08x); falling back to DLSS Super Resolution\n", r);
                    rr_failed = true;
                    wanted.ray_recon = false;
                    destroy_parameters(params);
                    params = nullptr;
                    if (Failed(allocate_parameters(&params)) || !params) {
                        Fail("NGX parameter re-allocation failed", true);
                        return false;
                    }
                } else {
                    applied_preset = chosen_rr;
                    key = wanted;
                    std::printf("DLSS-RR: %ux%u -> %ux%u, quality mode %d, %s input, Transformer preset %s\n",
                                key.render_width, key.render_height, key.out_width, key.out_height,
                                key.quality, key.hdr ? "HDR" : "LDR",
                                chosen_rr ? std::string(1, char('A' + chosen_rr - 1)).c_str() : "default");
                }
            }
            if (!wanted.ray_recon) {
                set_common_create();
                const unsigned preset = wanted.preset;
                SetPreset(params, preset);
                const auto lock = QueueLock();
                r = create_feature(VkDevice(instance.GetDevice()), VkCommandBuffer(f.cmdbuf),
                                   kFeatureSuperSampling, params, &feature);
                if ((Failed(r) || !feature) && preset != 0) {
                    std::printf("DLSS: preset %c refused (%#x); the DLL's default\n", char('A' + preset - 1), r);
                    feature = nullptr;
                    applied_preset = 0;
                    SetPreset(params, 0);
                    r = create_feature(VkDevice(instance.GetDevice()), VkCommandBuffer(f.cmdbuf),
                                       kFeatureSuperSampling, params, &feature);
                } else if (!Failed(r) && feature) {
                    applied_preset = preset;
                }
                if (Failed(r) || !feature) {
                    feature = nullptr;
                    Fail(fmt_hex("DLSS feature creation failed", r), false);
                    return false;
                }
                key = wanted;
                BbSettings::Get().dlss_applied_preset = int(applied_preset);
                std::printf("DLSS: %ux%u -> %ux%u, quality mode %d, %s input, preset %s\n",
                            key.render_width, key.render_height, key.out_width, key.out_height,
                            key.quality, key.hdr ? "HDR" : "LDR",
                            applied_preset ? std::string(1, char('A' + applied_preset - 1)).c_str() : "default");
            }
        }
        ResourceVk color = Resource(f.color, vk::ImageAspectFlagBits::eColor, false);
        ResourceVk depth = Resource(f.depth, vk::ImageAspectFlagBits::eDepth, false);
        ResourceVk motion = Resource(f.motion, vk::ImageAspectFlagBits::eColor, false);
        ResourceVk output = Resource(f.output, vk::ImageAspectFlagBits::eColor, true);
        SetP(params, "Color", &color);
        SetP(params, "Depth", &depth);
        SetP(params, "MotionVectors", &motion);
        SetP(params, "Output", &output);
        ResourceVk bias{};
        if (f.reactive.view) {
            bias = Resource(f.reactive, vk::ImageAspectFlagBits::eColor, false);
        }
        SetP(params, "DLSS.Input.Bias.Current.Color.Mask", f.reactive.view ? &bias : nullptr);
        SetUI(params, "DLSS.Input.Bias.Current.Color.Subrect.Base.X", 0);
        SetUI(params, "DLSS.Input.Bias.Current.Color.Subrect.Base.Y", 0);
        SetF(params, "Jitter.Offset.X", f.jitter[0]);
        SetF(params, "Jitter.Offset.Y", f.jitter[1]);
        SetF(params, "Sharpness", 0.0f);
        SetI(params, "Reset", (f.reset || force_reset) ? 1 : 0);
        SetF(params, "MV.Scale.X", 1.0f);
        SetF(params, "MV.Scale.Y", 1.0f);
        SetUI(params, "DLSS.Render.Subrect.Dimensions.Width", f.render_width);
        SetUI(params, "DLSS.Render.Subrect.Dimensions.Height", f.render_height);
        SetF(params, "FrameTimeDeltaInMsec", f.frame_ms);

        // Bind Path Tracing guide buffers when evaluating DLSS Ray Reconstruction
        ResourceVk rr_diff_alb{}, rr_spec_alb{}, rr_norm_rough{}, rr_hit_dist{}, rr_spec_mv{};
        std::array<float, 16> w2v = active_rr.world_to_view;
        std::array<float, 16> v2c = active_rr.view_to_clip;
        if (key.ray_recon) {
            rr_diff_alb = Resource(active_rr.diffuse_albedo, vk::ImageAspectFlagBits::eColor, false);
            rr_spec_alb = Resource(active_rr.specular_albedo, vk::ImageAspectFlagBits::eColor, false);
            rr_norm_rough = Resource(active_rr.normals_roughness, vk::ImageAspectFlagBits::eColor, false);
            SetP(params, "DLSS.Input.DiffuseAlbedo", &rr_diff_alb);
            SetP(params, "DLSS.Input.SpecularAlbedo", &rr_spec_alb);
            SetP(params, "GBuffer.Normals", &rr_norm_rough);
            SetUI(params, "DLSS.Input.DiffuseAlbedo.Subrect.Base.X", 0);
            SetUI(params, "DLSS.Input.DiffuseAlbedo.Subrect.Base.Y", 0);
            SetUI(params, "DLSS.Input.SpecularAlbedo.Subrect.Base.X", 0);
            SetUI(params, "DLSS.Input.SpecularAlbedo.Subrect.Base.Y", 0);
            SetUI(params, "DLSS.Input.Normals.Subrect.Base.X", 0);
            SetUI(params, "DLSS.Input.Normals.Subrect.Base.Y", 0);
            if (active_rr.spec_hit_distance.view) {
                rr_hit_dist = Resource(active_rr.spec_hit_distance, vk::ImageAspectFlagBits::eColor, false);
                SetP(params, "DLSSD.SpecularHitDistance", &rr_hit_dist);
                SetUI(params, "DLSSD.SpecularHitDistance.Subrect.Base.X", 0);
                SetUI(params, "DLSSD.SpecularHitDistance.Subrect.Base.Y", 0);
            } else {
                SetP(params, "DLSSD.SpecularHitDistance", nullptr);
            }
            // Let DLSS-RR compute reflection motion internally from object+camera MotionVectors,
            // Depth, Normals, Roughness, SpecularHitDistance, and fixed WorldToView/ViewToClip
            // (passing camera-only GBuffer.SpecularMvec contradicted moving-character object motion!).
            SetP(params, "GBuffer.SpecularMvec", nullptr);
            SetP(params, "WorldToViewMatrix", w2v.data());
            SetP(params, "ViewToClipMatrix", v2c.data());
            SetF(params, "DLSS.Pre.Exposure", 1.0f);
            SetF(params, "DLSS.Exposure.Scale", 1.0f);
        }

        const NgxResult r = [&] {
            const auto lock = QueueLock();
            return evaluate_feature(VkCommandBuffer(f.cmdbuf), feature, params, nullptr);
        }();
        if (Failed(r)) {
            if (key.ray_recon) {
                std::printf("DLSS-RR evaluation failed (0x%08x); falling back to DLSS Super Resolution\n", r);
                rr_failed = true;
                return false;
            }
            Fail(fmt_hex("DLSS evaluation failed", r), false);
            return false;
        }
        problem.clear();
        return true;
    }

    ~Impl() {
        if (!initialized) {
            return;
        }
        scheduler.Finish();
        if (feature) {
            const auto lock = QueueLock();
            release_feature(feature);
        }
        if (params) {
            destroy_parameters(params);
        }
        if (capabilities) {
            destroy_parameters(capabilities);
        }
        // bbport: with Streamline loaded its DLSS Frame Generation shares NGX on this device and
        // shuts it down itself (slShutdown, after this).
        if (!Streamline::Loaded()) {
            unsigned int devices_left = 0;
            shutdown(VkDevice(instance.GetDevice()), devices_left);
        }
    }
};

DlssUpscaler::DlssUpscaler(const Instance& instance, Scheduler& scheduler)
    : impl{std::make_unique<Impl>(instance, scheduler)} {
    impl->Initialize();
}

DlssUpscaler::~DlssUpscaler() = default;

bool DlssUpscaler::Available() const noexcept {
    return impl->available;
}

bool DlssUpscaler::RayReconstructionAvailable() const noexcept {
    return impl->ray_reconstruction_available && !impl->rr_failed;
}

bool DlssUpscaler::UsingRayReconstruction() const noexcept {
    return impl->feature && impl->key.ray_recon && !impl->rr_failed;
}

bool DlssUpscaler::Record(const Fsr4Upscaler::Frame& frame) {
    return impl->Record(frame);
}

const char* DlssUpscaler::Problem() const noexcept {
    return impl->problem.empty() ? nullptr : impl->problem.c_str();
}

bool DlssUpscaler::Fatal() const noexcept {
    return impl->fatal;
}

} // namespace Vulkan
