#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <vector>

#include "video_core/renderer_vulkan/rt/rt_gi.h"

namespace Vulkan::Rt {

inline constexpr size_t MaxCustomLights = 64;
inline constexpr size_t MaxGameLightOverrides = 128;
inline constexpr float GameLightMatchRadius = 0.45f;

struct CustomLight {
    uint32_t id = 0;
    char name[40] = "Custom Light";
    bool enabled = true;
    std::array<float, 3> world{0.0f, 0.0f, 0.0f};
    std::array<float, 3> color{1.0f, 0.72f, 0.36f};
    float intensity = 6.0f;    // luminous power at ~1 m
    float radius = 18.0f;      // culling / reach radius (m)
    float source_size = 0.35f; // physical emitter radius (m)
    float shadow_gap = 0.25f;  // shadow ray end clearance (m)
    bool shadowed = true;
    bool flicker = false;
    float flicker_amp = 0.14f;
};

struct GameLightOverride {
    std::array<float, 3> anchor{0.0f, 0.0f, 0.0f};
    std::array<float, 3> offset{0.0f, 0.0f, 0.0f};
    bool enabled = true;
    bool override_color = false;
    std::array<float, 3> color{1.0f, 0.75f, 0.45f};
    float intensity_mul = 1.0f;
    float radius_mul = 1.0f;
    float shadow_gap = -1.0f; // < 0 = keep engine auto clearance
    bool force_unshadowed = false;
    char label[32] = "GameLight";
};

struct LiveLightInfo {
    std::array<float, 3> orig_world{};
    std::array<float, 3> world{};
    std::array<float, 3> color{1.0f, 1.0f, 1.0f}; // normalized RGB for UI swatch/marker
    float intensity = 0.0f;
    float radius = 0.0f;
    float distance = 0.0f;
    float shadow_gap = 0.0f;
    bool is_custom = false;
    bool enabled = true;
    bool shadowed = true;
    bool has_override = false;
    uint32_t custom_id = 0;
    int override_index = -1;
    char name[40]{};
};

struct LightCameraSnapshot {
    bool valid = false;
    Affine inv_view{};
    Affine view{};
    std::array<float, 2> proj_scale{1.0f, 1.0f};

    std::array<float, 3> Position() const {
        return {inv_view[3], inv_view[7], inv_view[11]};
    }
    std::array<float, 3> Right() const {
        return {inv_view[0], inv_view[4], inv_view[8]};
    }
    std::array<float, 3> Up() const {
        return {inv_view[1], inv_view[5], inv_view[9]};
    }
    std::array<float, 3> Forward() const {
        return {inv_view[2], inv_view[6], inv_view[10]};
    }
    std::array<float, 3> FlatForward() const {
        std::array<float, 3> f{inv_view[2], 0.0f, inv_view[10]};
        const float len = std::sqrt(f[0] * f[0] + f[2] * f[2]);
        if (len > 1e-4f) {
            f[0] /= len;
            f[2] /= len;
            return f;
        }
        return {0.0f, 0.0f, 1.0f};
    }
    std::array<float, 3> FlatRight() const {
        std::array<float, 3> r{inv_view[0], 0.0f, inv_view[8]};
        const float len = std::sqrt(r[0] * r[0] + r[2] * r[2]);
        if (len > 1e-4f) {
            r[0] /= len;
            r[2] /= len;
            return r;
        }
        return {1.0f, 0.0f, 0.0f};
    }
    bool Project(const std::array<float, 3>& world, float disp_w, float disp_h, float& out_x,
                 float& out_y, float& out_z) const {
        if (!valid || !(disp_w > 0.0f) || !(disp_h > 0.0f)) {
            return false;
        }
        const std::array<float, 3> vp = Transform(view, world);
        if (!(vp[2] > 0.08f) || !std::isfinite(vp[0]) || !std::isfinite(vp[1]) ||
            !std::isfinite(vp[2])) {
            return false;
        }
        const float u = 0.5f + 0.5f * vp[0] * proj_scale[0] / vp[2];
        const float v = 0.5f - 0.5f * vp[1] * proj_scale[1] / vp[2];
        if (!std::isfinite(u) || !std::isfinite(v)) {
            return false;
        }
        out_x = u * disp_w;
        out_y = v * disp_h;
        out_z = vp[2];
        return u >= -0.15f && u <= 1.15f && v >= -0.15f && v <= 1.15f;
    }
};

inline bool LightFinite3(const std::array<float, 3>& v) {
    return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
}

inline void CopySafeLabel(char* dst, size_t dst_size, const char* src, const char* fallback) {
    if (!dst || dst_size == 0) {
        return;
    }
    const char* s = (src && src[0]) ? src : fallback;
    size_t n = 0;
    while (s[n] && n + 1 < dst_size) {
        char c = s[n];
        if (c == '\r' || c == '\n' || c == '|') {
            c = ' ';
        }
        dst[n++] = c;
    }
    while (n > 0 && dst[n - 1] == ' ') {
        --n;
    }
    dst[n] = '\0';
    if (n == 0 && fallback) {
        std::snprintf(dst, dst_size, "%s", fallback);
    }
}

class LightStudio {
public:
    static std::string ResolveFilePath() {
        if (const char* env = std::getenv("BB_RT_CUSTOM_LIGHTS"); env && env[0]) {
            return std::string(env);
        }
        if (const char* cfg = std::getenv("BB_CONFIG"); cfg && cfg[0]) {
            std::string p(cfg);
            const size_t sep = p.find_last_of("/\\");
            if (sep != std::string::npos) {
                return p.substr(0, sep + 1) + "rt_custom_lights.txt";
            }
        }
        return "rt_custom_lights.txt";
    }

    void EnsureLoaded() {
        if (loaded.load(std::memory_order_acquire)) {
            return;
        }
        std::scoped_lock lock{mutex};
        if (loaded.load(std::memory_order_relaxed)) {
            return;
        }
        file_path = ResolveFilePath();
        LoadLocked(file_path.c_str());
        loaded.store(true, std::memory_order_release);
    }

    bool Reload() {
        std::scoped_lock lock{mutex};
        if (file_path.empty()) {
            file_path = ResolveFilePath();
        }
        const bool ok = LoadLocked(file_path.c_str());
        loaded.store(true, std::memory_order_release);
        dirty.store(false, std::memory_order_relaxed);
        return ok;
    }

    bool Save() {
        std::scoped_lock lock{mutex};
        if (file_path.empty()) {
            file_path = ResolveFilePath();
        }
        const bool ok = SaveLocked(file_path.c_str());
        if (ok) {
            dirty.store(false, std::memory_order_relaxed);
        }
        return ok;
    }

    void SaveIfDirty() {
        if (dirty.load(std::memory_order_relaxed)) {
            Save();
        }
    }

    void UpdateCamera(const Affine& inv_view, const std::array<float, 2>& proj_scale, bool valid) {
        if (!valid || !(proj_scale[0] != 0.0f) || !(proj_scale[1] != 0.0f)) {
            return;
        }
        for (float v : inv_view) {
            if (!std::isfinite(v)) {
                return;
            }
        }
        if (!std::isfinite(proj_scale[0]) || !std::isfinite(proj_scale[1])) {
            return;
        }
        std::scoped_lock lock{mutex};
        camera.valid = true;
        camera.inv_view = inv_view;
        camera.view = InverseRigid(inv_view);
        camera.proj_scale = proj_scale;
    }

    LightCameraSnapshot GetCamera() const {
        std::scoped_lock lock{mutex};
        return camera;
    }

    bool HasActiveEdits() const {
        return edit_count.load(std::memory_order_relaxed) > 0;
    }

    bool WantsSnapshot() const {
        return want_snapshot.load(std::memory_order_relaxed);
    }

    void SetWantsSnapshot(bool v) {
        want_snapshot.store(v, std::memory_order_relaxed);
    }

    bool ShowMarkers() const {
        return show_markers.load(std::memory_order_relaxed);
    }
    void SetShowMarkers(bool v) {
        show_markers.store(v, std::memory_order_relaxed);
    }

    bool ShowMarkersClosed() const {
        return show_markers_closed.load(std::memory_order_relaxed);
    }
    void SetShowMarkersClosed(bool v) {
        show_markers_closed.store(v, std::memory_order_relaxed);
    }

    bool ShowGameMarkers() const {
        return show_game_markers.load(std::memory_order_relaxed);
    }
    void SetShowGameMarkers(bool v) {
        show_game_markers.store(v, std::memory_order_relaxed);
    }

    void CopyRules(std::vector<CustomLight>& out_custom,
                   std::vector<GameLightOverride>& out_overrides) const {
        std::scoped_lock lock{mutex};
        out_custom = custom_lights;
        out_overrides = overrides;
    }

    void SetLiveLights(std::vector<LiveLightInfo>&& lights) {
        std::scoped_lock lock{mutex};
        live_lights = std::move(lights);
    }

    void CopyLiveLights(std::vector<LiveLightInfo>& out) const {
        std::scoped_lock lock{mutex};
        out = live_lights;
    }

    std::string StatusText() const {
        std::scoped_lock lock{mutex};
        return status_text;
    }

    std::string FilePath() const {
        std::scoped_lock lock{mutex};
        return file_path.empty() ? ResolveFilePath() : file_path;
    }

    std::string PresetDir() const {
        std::string base = FilePath();
        const size_t sep = base.find_last_of("/\\");
        if (sep != std::string::npos) {
            return base.substr(0, sep + 1) + "rt_light_presets";
        }
        return "rt_light_presets";
    }

    static std::string SanitizePresetName(const char* raw) {
        std::string out;
        if (!raw) {
            return out;
        }
        for (const char* p = raw; *p && out.size() < 48; ++p) {
            const unsigned char c = static_cast<unsigned char>(*p);
            if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                c == '-' || c == '_' || c == ' ') {
                out.push_back(char(c));
            }
        }
        while (!out.empty() && out.front() == ' ') out.erase(out.begin());
        while (!out.empty() && out.back() == ' ') out.pop_back();
        return out;
    }

    std::vector<std::string> ListPresets() const {
        std::vector<std::string> names;
        std::error_code ec;
        const std::filesystem::path dir(PresetDir());
        if (!std::filesystem::is_directory(dir, ec)) {
            return names;
        }
        for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
            if (!entry.is_regular_file(ec)) {
                continue;
            }
            const auto p = entry.path();
            if (p.extension() == ".txt") {
                const std::string stem = p.stem().string();
                if (!stem.empty()) {
                    names.push_back(stem);
                }
            }
        }
        std::sort(names.begin(), names.end());
        return names;
    }

    bool SavePreset(const char* raw_name) {
        const std::string name = SanitizePresetName(raw_name);
        if (name.empty()) {
            std::scoped_lock lock{mutex};
            status_text = "Enter a preset name first";
            return false;
        }
        std::scoped_lock lock{mutex};
        if (file_path.empty()) {
            file_path = ResolveFilePath();
        }
        std::string dir_str;
        const size_t sep = file_path.find_last_of("/\\");
        dir_str = sep != std::string::npos ? file_path.substr(0, sep + 1) + "rt_light_presets"
                                           : "rt_light_presets";
        std::error_code ec;
        std::filesystem::create_directories(dir_str, ec);
        const std::string path = dir_str + "/" + name + ".txt";
        const bool ok = SaveLocked(path.c_str());
        if (ok) {
            status_text = "Saved preset '" + name + "'";
            SaveLocked(file_path.c_str());
            dirty.store(false, std::memory_order_relaxed);
        } else {
            status_text = "Failed to save preset '" + name + "'";
        }
        return ok;
    }

    bool LoadPreset(const char* raw_name) {
        const std::string name = SanitizePresetName(raw_name);
        if (name.empty()) {
            return false;
        }
        std::scoped_lock lock{mutex};
        if (file_path.empty()) {
            file_path = ResolveFilePath();
        }
        const size_t sep = file_path.find_last_of("/\\");
        const std::string dir_str = sep != std::string::npos
                                        ? file_path.substr(0, sep + 1) + "rt_light_presets"
                                        : "rt_light_presets";
        const std::string path = dir_str + "/" + name + ".txt";
        const bool ok = LoadLocked(path.c_str());
        if (ok) {
            status_text = "Loaded preset '" + name + "'";
            SaveLocked(file_path.c_str());
            dirty.store(false, std::memory_order_relaxed);
        } else {
            status_text = "Preset '" + name + "' not found";
        }
        return ok;
    }

    bool DeletePreset(const char* raw_name) {
        const std::string name = SanitizePresetName(raw_name);
        if (name.empty()) {
            return false;
        }
        std::scoped_lock lock{mutex};
        if (file_path.empty()) {
            file_path = ResolveFilePath();
        }
        const size_t sep = file_path.find_last_of("/\\");
        const std::string dir_str = sep != std::string::npos
                                        ? file_path.substr(0, sep + 1) + "rt_light_presets"
                                        : "rt_light_presets";
        std::error_code ec;
        const bool ok = std::filesystem::remove(dir_str + "/" + name + ".txt", ec);
        status_text = ok ? ("Deleted preset '" + name + "'") : ("Could not delete '" + name + "'");
        return ok;
    }

    void ClearAll() {
        std::scoped_lock lock{mutex};
        custom_lights.clear();
        overrides.clear();
        next_id = 1;
        SyncCountLocked();
        dirty.store(true, std::memory_order_relaxed);
        status_text = "Cleared all custom lights & game edits";
    }

    uint32_t AddCustomLight(const std::array<float, 3>& world,
                            const std::array<float, 3>& color = {1.0f, 0.72f, 0.36f},
                            const char* name = nullptr) {
        std::scoped_lock lock{mutex};
        if (custom_lights.size() >= MaxCustomLights) {
            return 0;
        }
        CustomLight c{};
        c.id = next_id++;
        if (name && name[0]) {
            CopySafeLabel(c.name, sizeof(c.name), name, "Custom Light");
        } else {
            std::snprintf(c.name, sizeof(c.name), "Light %u", c.id);
        }
        c.world = LightFinite3(world) ? world : std::array<float, 3>{0.0f, 0.0f, 0.0f};
        c.color = {std::clamp(color[0], 0.0f, 1.0f), std::clamp(color[1], 0.0f, 1.0f),
                   std::clamp(color[2], 0.0f, 1.0f)};
        custom_lights.push_back(c);
        SyncCountLocked();
        dirty.store(true, std::memory_order_relaxed);
        return c.id;
    }

    uint32_t DuplicateCustomLight(uint32_t id) {
        std::scoped_lock lock{mutex};
        if (custom_lights.size() >= MaxCustomLights) {
            return 0;
        }
        for (const CustomLight& src : custom_lights) {
            if (src.id == id) {
                CustomLight copy = src;
                copy.id = next_id++;
                copy.world[0] += 0.5f;
                char buf[40];
                std::snprintf(buf, sizeof(buf), "%.28s #%u", src.name, copy.id);
                CopySafeLabel(copy.name, sizeof(copy.name), buf, "Custom Light");
                custom_lights.push_back(copy);
                SyncCountLocked();
                dirty.store(true, std::memory_order_relaxed);
                return copy.id;
            }
        }
        return 0;
    }

    bool RemoveCustomLight(uint32_t id) {
        std::scoped_lock lock{mutex};
        const size_t before = custom_lights.size();
        std::erase_if(custom_lights, [&](const CustomLight& c) { return c.id == id; });
        if (custom_lights.size() != before) {
            SyncCountLocked();
            dirty.store(true, std::memory_order_relaxed);
            return true;
        }
        return false;
    }

    bool UpdateCustomLight(const CustomLight& updated) {
        std::scoped_lock lock{mutex};
        for (CustomLight& c : custom_lights) {
            if (c.id == updated.id) {
                c = updated;
                SanitizeCustom(c);
                dirty.store(true, std::memory_order_relaxed);
                return true;
            }
        }
        return false;
    }

    int FindOverrideIndex(const std::array<float, 3>& anchor) const {
        std::scoped_lock lock{mutex};
        return FindOverrideLocked(anchor);
    }

    int EnsureOverride(const std::array<float, 3>& anchor, const char* label,
                       const std::array<float, 3>& default_color) {
        std::scoped_lock lock{mutex};
        const int existing = FindOverrideLocked(anchor);
        if (existing >= 0) {
            return existing;
        }
        if (overrides.size() >= MaxGameLightOverrides) {
            return -1;
        }
        GameLightOverride ov{};
        ov.anchor = LightFinite3(anchor) ? anchor : std::array<float, 3>{0.0f, 0.0f, 0.0f};
        ov.color = {std::clamp(default_color[0], 0.0f, 1.0f),
                    std::clamp(default_color[1], 0.0f, 1.0f),
                    std::clamp(default_color[2], 0.0f, 1.0f)};
        CopySafeLabel(ov.label, sizeof(ov.label), label, "GameLight");
        overrides.push_back(ov);
        SyncCountLocked();
        dirty.store(true, std::memory_order_relaxed);
        return int(overrides.size()) - 1;
    }

    bool UpdateOverride(int index, const GameLightOverride& updated) {
        std::scoped_lock lock{mutex};
        if (index < 0 || size_t(index) >= overrides.size()) {
            return false;
        }
        overrides[size_t(index)] = updated;
        SanitizeOverride(overrides[size_t(index)]);
        dirty.store(true, std::memory_order_relaxed);
        return true;
    }

    bool RemoveOverride(int index) {
        std::scoped_lock lock{mutex};
        if (index < 0 || size_t(index) >= overrides.size()) {
            return false;
        }
        overrides.erase(overrides.begin() + index);
        SyncCountLocked();
        dirty.store(true, std::memory_order_relaxed);
        return true;
    }

    static int MatchOverride(const std::vector<GameLightOverride>& list,
                             const std::array<float, 3>& world) {
        float best_d2 = GameLightMatchRadius * GameLightMatchRadius;
        int best = -1;
        for (size_t i = 0; i < list.size(); ++i) {
            const float dx = list[i].anchor[0] - world[0];
            const float dy = list[i].anchor[1] - world[1];
            const float dz = list[i].anchor[2] - world[2];
            const float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 <= best_d2) {
                best_d2 = d2;
                best = int(i);
            }
        }
        return best;
    }

private:
    static void SanitizeCustom(CustomLight& c) {
        if (!LightFinite3(c.world)) {
            c.world = {0.0f, 0.0f, 0.0f};
        }
        for (float& ch : c.color) {
            ch = std::isfinite(ch) ? std::clamp(ch, 0.0f, 1.0f) : 1.0f;
        }
        c.intensity = std::isfinite(c.intensity) ? std::clamp(c.intensity, 0.0f, 200.0f) : 6.0f;
        c.radius = std::isfinite(c.radius) ? std::clamp(c.radius, 0.5f, 120.0f) : 18.0f;
        c.source_size =
            std::isfinite(c.source_size) ? std::clamp(c.source_size, 0.08f, 2.5f) : 0.35f;
        c.shadow_gap =
            std::isfinite(c.shadow_gap) ? std::clamp(c.shadow_gap, 0.04f, 2.5f) : 0.25f;
        c.flicker_amp =
            std::isfinite(c.flicker_amp) ? std::clamp(c.flicker_amp, 0.0f, 0.6f) : 0.14f;
        CopySafeLabel(c.name, sizeof(c.name), c.name, "Custom Light");
    }

    static void SanitizeOverride(GameLightOverride& ov) {
        if (!LightFinite3(ov.anchor)) {
            ov.anchor = {0.0f, 0.0f, 0.0f};
        }
        if (!LightFinite3(ov.offset)) {
            ov.offset = {0.0f, 0.0f, 0.0f};
        }
        for (float& ch : ov.color) {
            ch = std::isfinite(ch) ? std::clamp(ch, 0.0f, 1.0f) : 1.0f;
        }
        ov.intensity_mul =
            std::isfinite(ov.intensity_mul) ? std::clamp(ov.intensity_mul, 0.0f, 10.0f) : 1.0f;
        ov.radius_mul =
            std::isfinite(ov.radius_mul) ? std::clamp(ov.radius_mul, 0.15f, 6.0f) : 1.0f;
        if (!std::isfinite(ov.shadow_gap)) {
            ov.shadow_gap = -1.0f;
        } else if (ov.shadow_gap >= 0.0f) {
            ov.shadow_gap = std::clamp(ov.shadow_gap, 0.04f, 2.5f);
        }
        CopySafeLabel(ov.label, sizeof(ov.label), ov.label, "GameLight");
    }

    int FindOverrideLocked(const std::array<float, 3>& anchor) const {
        return MatchOverride(overrides, anchor);
    }

    void SyncCountLocked() {
        edit_count.store(uint32_t(custom_lights.size() + overrides.size()),
                         std::memory_order_relaxed);
    }

    bool LoadLocked(const char* path) {
        custom_lights.clear();
        overrides.clear();
        next_id = 1;
        FILE* f = std::fopen(path, "rb");
        if (!f) {
            SyncCountLocked();
            status_text = "No saved lights file yet";
            return false;
        }
        char line[512];
        while (std::fgets(line, sizeof(line), f)) {
            char* p = line;
            while (*p == ' ' || *p == '\t') {
                ++p;
            }
            if (*p == '\0' || *p == '#' || *p == '\r' || *p == '\n') {
                continue;
            }
            const char* label_ptr = std::strchr(p, '|');
            if (label_ptr) {
                ++label_ptr;
                while (*label_ptr == ' ' || *label_ptr == '\t') {
                    ++label_ptr;
                }
            }
            if (std::strncmp(p, "custom ", 7) == 0 && custom_lights.size() < MaxCustomLights) {
                CustomLight c{};
                int en = 1, sh = 1, fl = 0;
                const int n = std::sscanf(
                    p + 7, "%d %f %f %f %f %f %f %f %f %f %f %d %d %f", &en, &c.world[0],
                    &c.world[1], &c.world[2], &c.color[0], &c.color[1], &c.color[2], &c.intensity,
                    &c.radius, &c.source_size, &c.shadow_gap, &sh, &fl, &c.flicker_amp);
                if (n >= 11) {
                    c.id = next_id++;
                    c.enabled = en != 0;
                    c.shadowed = n >= 12 ? (sh != 0) : true;
                    c.flicker = n >= 13 ? (fl != 0) : false;
                    if (n < 14) {
                        c.flicker_amp = 0.14f;
                    }
                    char def_name[32];
                    std::snprintf(def_name, sizeof(def_name), "Light %u", c.id);
                    CopySafeLabel(c.name, sizeof(c.name), label_ptr, def_name);
                    SanitizeCustom(c);
                    custom_lights.push_back(c);
                }
            } else if (std::strncmp(p, "override ", 9) == 0 &&
                       overrides.size() < MaxGameLightOverrides) {
                GameLightOverride ov{};
                int en = 1, use_col = 0, unsh = 0;
                const int n = std::sscanf(
                    p + 9, "%d %f %f %f %f %f %f %d %f %f %f %f %f %f %d", &en, &ov.anchor[0],
                    &ov.anchor[1], &ov.anchor[2], &ov.offset[0], &ov.offset[1], &ov.offset[2],
                    &use_col, &ov.color[0], &ov.color[1], &ov.color[2], &ov.intensity_mul,
                    &ov.radius_mul, &ov.shadow_gap, &unsh);
                if (n >= 13) {
                    ov.enabled = en != 0;
                    ov.override_color = use_col != 0;
                    if (n < 14) {
                        ov.shadow_gap = -1.0f;
                    }
                    ov.force_unshadowed = n >= 15 ? (unsh != 0) : false;
                    CopySafeLabel(ov.label, sizeof(ov.label), label_ptr, "GameLight");
                    SanitizeOverride(ov);
                    overrides.push_back(ov);
                }
            }
        }
        std::fclose(f);
        SyncCountLocked();
        char msg[160];
        std::snprintf(msg, sizeof(msg), "Loaded %zu custom, %zu game edits", custom_lights.size(),
                      overrides.size());
        status_text = msg;
        return true;
    }

    bool SaveLocked(const char* path) {
        FILE* f = std::fopen(path, "wb");
        if (!f) {
            status_text = "Failed to save rt_custom_lights.txt";
            return false;
        }
        std::fprintf(f, "# Lantern Engine PT - Light Studio (custom lights & game light overrides)\n");
        std::fprintf(f, "# custom enabled wx wy wz r g b intensity radius source gap shadowed flicker amp | name\n");
        std::fprintf(f, "# override enabled ax ay az ox oy oz use_col r g b int_mul rad_mul gap unshadowed | label\n");
        for (const CustomLight& c : custom_lights) {
            char safe[40];
            CopySafeLabel(safe, sizeof(safe), c.name, "Custom Light");
            std::fprintf(f,
                         "custom %d %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %d %d %.4f | %s\n",
                         c.enabled ? 1 : 0, c.world[0], c.world[1], c.world[2], c.color[0],
                         c.color[1], c.color[2], c.intensity, c.radius, c.source_size, c.shadow_gap,
                         c.shadowed ? 1 : 0, c.flicker ? 1 : 0, c.flicker_amp, safe);
        }
        for (const GameLightOverride& ov : overrides) {
            char safe[32];
            CopySafeLabel(safe, sizeof(safe), ov.label, "GameLight");
            std::fprintf(
                f,
                "override %d %.4f %.4f %.4f %.4f %.4f %.4f %d %.4f %.4f %.4f %.4f %.4f %.4f %d | %s\n",
                ov.enabled ? 1 : 0, ov.anchor[0], ov.anchor[1], ov.anchor[2], ov.offset[0],
                ov.offset[1], ov.offset[2], ov.override_color ? 1 : 0, ov.color[0], ov.color[1],
                ov.color[2], ov.intensity_mul, ov.radius_mul, ov.shadow_gap,
                ov.force_unshadowed ? 1 : 0, safe);
        }
        std::fclose(f);
        char msg[160];
        std::snprintf(msg, sizeof(msg), "Saved %zu custom, %zu game edits", custom_lights.size(),
                      overrides.size());
        status_text = msg;
        return true;
    }

    mutable std::mutex mutex;
    std::atomic<bool> loaded{false};
    std::atomic<bool> dirty{false};
    std::atomic<bool> want_snapshot{false};
    std::atomic<bool> show_markers{true};
    std::atomic<bool> show_markers_closed{false};
    std::atomic<bool> show_game_markers{true};
    std::atomic<uint32_t> edit_count{0};

    std::string file_path;
    std::string status_text;
    LightCameraSnapshot camera{};
    std::vector<CustomLight> custom_lights;
    std::vector<GameLightOverride> overrides;
    std::vector<LiveLightInfo> live_lights;
    uint32_t next_id = 1;
};

inline LightStudio& Studio() {
    static LightStudio instance;
    return instance;
}

} // namespace Vulkan::Rt
