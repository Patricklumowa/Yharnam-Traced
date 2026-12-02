// SPDX-License-Identifier: GPL-3.0-or-later
#include "camera.h"
#include "engine_hooks.h"
#include "widescreen.h"
#include "bbport_platform.h"
#include "bbport_settings.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace BbEngine::Camera {
namespace {
constexpr std::size_t kRepositoryLoad = 0x143acf2;
constexpr std::uint8_t kLeaR14[] = {0x4c, 0x8d, 0x35};
constexpr std::size_t kSlotCount = 0x143ad35;
constexpr std::uint8_t kSlotCountCode[] = {0x83, 0xb8, 0xb8, 0x09, 0x00, 0x00, 0x00};
constexpr std::size_t kSlotFirst = 0x143ad42;
constexpr std::uint8_t kSlotFirstCode[] = {0x48, 0x8b, 0x80, 0xc0, 0x09, 0x00, 0x00};
constexpr std::size_t kCountAt = 0x9b8, kFirstAt = 0x9c0, kHolder = 0x70, kFile = 0x70;

constexpr std::size_t kFovCap = 0x143af4e;
constexpr std::uint8_t kCapped[] = {0x48, 0x0f, 0x46, 0xc6};
constexpr std::uint8_t kUncapped[] = {0x48, 0x89, 0xf0, 0x90};

constexpr char kType[] = "LOCK_CAM_PARAM_ST";
constexpr std::size_t kFields[3] = {0x0, 0xc, 0x14};

// Bloodborne 1.09 CSFieldCamera::Update(CSFieldCamera* this = %rdi, float dt = %xmm0).
// The follow-camera solver (entries updated through 0x17e05d0) rewrites FollowCam (this+0x10)
// every frame, and the finished FollowCam is then copied to the world/render cameras. So a Free
// Camera has to land AFTER the solver and BEFORE those copies:
//   hook A, function entry (0x15715f0): only remembers `this`;
//   hook B, right after the solver loop (0x1571c87): overwrites FollowCam's matrix and FOV.
constexpr std::size_t kFieldCamUpdate = 0x15715f0;
constexpr std::uint8_t kFieldCamEntry[] = {
    0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54,
    0x53, 0x48, 0x81, 0xec, 0x28, 0x02, 0x00, 0x00, 0x49, 0x89, 0xfc};
// mov -0x238(%rbp),%r12 ; cmpb $0x0,0xd8(%r12)   (16 position-independent bytes)
constexpr std::size_t kFieldCamApply = 0x1571c87;
constexpr std::uint8_t kFieldCamApplyCode[] = {
    0x4c, 0x8b, 0xa5, 0xc8, 0xfd, 0xff, 0xff,
    0x41, 0x80, 0xbc, 0x24, 0xd8, 0x00, 0x00, 0x00, 0x00};
constexpr std::size_t kCamFollowPtr = 0x10;

std::uint64_t g_repository = 0;
bool g_active = false;
bool g_controls = false;

std::mutex g_freecam_mutex;
BbEngine::Hook g_freecam_hook{};
BbEngine::Hook g_freecam_apply_hook{};
std::atomic<std::uint64_t> g_freecam_cam{0};
std::atomic<bool> g_freecam_hooked{false};
std::atomic<bool> g_freecam_seen{false};
std::atomic<bool> g_freecam_want{false};
struct FreeCamState {
    bool active = false;
    bool reset = false;
    bool env_checked = false;
    bool env_active = false;
    float fov = 0.75049158f; // ~43 deg fallback
    std::array<float, 3> pos{0.0f, 0.0f, 0.0f};
    std::array<float, 3> yaw_dir{0.0f, 0.0f, 1.0f}; // horizontal +view direction
    float pitch = 0.0f;                             // elevation (+up)
    // Pending input deltas & velocities fed from BbOverlay
    float move_fwd = 0.0f;
    float move_right = 0.0f;
    float move_up = 0.0f;
    float look_yaw = 0.0f;
    float look_pitch = 0.0f;
    float speed = 6.0f;
    float accum_dt = 0.0f;
};
FreeCamState g_fc{};

std::array<float, 3> Cross3(const std::array<float, 3>& a, const std::array<float, 3>& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
float Dot3(const std::array<float, 3>& a, const std::array<float, 3>& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
std::array<float, 3> Norm3(std::array<float, 3> v, const std::array<float, 3>& fallback) {
    const float l = std::sqrt(Dot3(v, v));
    if (!(l > 1e-5f) || !std::isfinite(l)) return fallback;
    return {v[0] / l, v[1] / l, v[2] / l};
}

struct Row {
    std::uint64_t at;
    std::array<float, 3> source, written;
};
std::uint64_t g_file = 0;
std::vector<Row> g_rows;
std::array<float, 4> g_said{1, 1, 1, 1};
unsigned g_ticks = 0;

template <typename T> bool Peek(std::uint64_t at, T* out) {
    return at && BbPlatform::ReadProcessMemory(reinterpret_cast<const void*>(at), out, sizeof(T));
}
std::uint64_t Follow(std::uint64_t at) {
    std::uint64_t v = 0;
    return Peek(at, &v) ? v : 0;
}
bool IsLockCam(std::uint64_t file) {
    char type[sizeof kType]{};
    return file && BbPlatform::ReadProcessMemory(reinterpret_cast<const void*>(file + 0xc), type, sizeof type) &&
           std::memcmp(type, kType, sizeof kType) == 0;
}

std::uint64_t FindFile() {
    const std::uint64_t repository = Follow(g_repository);
    std::int32_t count = 0;
    if (!repository || !Peek(repository + kCountAt, &count) || count <= 0) return 0;
    const std::uint64_t file = Follow(Follow(Follow(repository + kFirstAt) + kHolder) + kFile);
    return IsLockCam(file) ? file : 0;
}

bool ReadRows(std::uint64_t file) {
    std::uint16_t count = 0;
    std::uint8_t format = 0, flags = 0;
    if (!Peek(file + 0xa, &count) || !count || count > 4096 || !Peek(file + 0x2d, &format) || !Peek(file + 0x2e, &flags))
        return false;
    const bool wide = format > 3 && (flags & 2);
    const std::size_t stride = wide ? 0x18 : 12;
    std::vector<Row> rows;
    rows.reserve(count);
    for (unsigned i = 0; i < count; ++i) {
        std::uint64_t offset = 0;
        if (wide) {
            if (!Peek(file + 0x40 + stride * i + 8, &offset)) return false;
        } else {
            std::uint32_t o = 0;
            if (!Peek(file + 0x40 + stride * i + 4, &o)) return false;
            offset = o;
        }
        if (offset < 0x40 + stride * count || offset > 32u << 20) return false;
        Row row{file + offset, {}, {}};
        for (unsigned f = 0; f < 3; ++f)
            if (!Peek(row.at + kFields[f], &row.source[f]) || !std::isfinite(row.source[f])) return false;
        if (!(row.source[2] > 1 && row.source[2] < 179)) return false;
        row.written = row.source;
        rows.push_back(row);
    }
    g_rows = std::move(rows);
    g_file = file;
    std::printf("Engine: camera: LockCamParam, %u rows\n", unsigned(count));
    return true;
}

float Value(float source, unsigned field, const std::array<float, 4>& scale) {
    float v = source * scale[field];
    if (field == 2 && scale[3] > 1.0f) {
        constexpr float kRad = 3.14159265f / 180.0f;
        v = std::min(170.0f, 2.0f * std::atan(std::tan(v * kRad * 0.5f) * scale[3]) / kRad);
    }
    return v;
}
std::int64_t ApplyFreeCam(std::uint64_t cam) {
    if (!cam) return 0;
    const std::uint64_t flw = Follow(cam + kCamFollowPtr);
    if (!flw) return 0;
    g_freecam_seen.store(true, std::memory_order_relaxed);

    // Optional automated test hook:
    //   BB_FREECAM_LOOKAT="x,y,z,tx,ty,tz"
    //   BB_FREECAM_POS="x,y,z[,yaw_deg,pitch_deg]"
    //   BB_FREECAM_FILE="/path/to/file" containing "x,y,z,tx,ty,tz" (live-polled for test shots)
    static const char* env_file = std::getenv("BB_FREECAM_FILE");
    if (!g_fc.env_checked) {
        std::scoped_lock lock{g_freecam_mutex};
        if (!g_fc.env_checked) {
            g_fc.env_checked = true;
            const char* env_la = std::getenv("BB_FREECAM_LOOKAT");
            const char* env_pos = std::getenv("BB_FREECAM_POS");
            if ((env_la && env_la[0] != '\0') || (env_pos && env_pos[0] != '\0') ||
                (env_file && env_file[0] != '\0')) {
                g_fc.env_active = true;
                g_fc.reset = true;
            }
        }
    }
    if (env_file && env_file[0] != '\0') {
        static unsigned poll_tick = 0;
        if ((poll_tick++ & 7u) == 0u) {
            if (FILE* fp = std::fopen(env_file, "r")) {
                char buf[128]{};
                if (std::fgets(buf, sizeof buf, fp)) {
                    float ex = 0, ey = 0, ez = 0, tx = 0, ty = 0, tz = 0;
                    if (std::sscanf(buf, "%f,%f,%f,%f,%f,%f", &ex, &ey, &ez, &tx, &ty, &tz) == 6) {
                        std::scoped_lock lock{g_freecam_mutex};
                        g_fc.pos = {ex, ey, ez};
                        const std::array<float, 3> dir = Norm3({tx - ex, ty - ey, tz - ez}, {0.0f, 0.0f, 1.0f});
                        g_fc.yaw_dir = Norm3({dir[0], 0.0f, dir[2]}, {0.0f, 0.0f, 1.0f});
                        g_fc.pitch = std::asin(std::clamp(dir[1], -0.99f, 0.99f));
                        g_fc.active = true;
                        g_fc.reset = false;
                    }
                }
                std::fclose(fp);
            }
        }
    }

    const bool want = g_freecam_want.load(std::memory_order_relaxed) || g_fc.env_active;
    std::scoped_lock lock{g_freecam_mutex};
    if (!want) {
        if (g_fc.active) {
            g_fc.active = false;
            g_fc.look_yaw = g_fc.look_pitch = 0.0f;
            g_fc.move_fwd = g_fc.move_right = g_fc.move_up = 0.0f;
            g_fc.accum_dt = 0.0f;
        }
        return 0;
    }

    if (!g_fc.active || g_fc.reset) {
        float m[16]{};
        float fov = 0.75049158f;
        if (!BbPlatform::ReadProcessMemory(reinterpret_cast<const void*>(flw + 0x10), m, sizeof m) ||
            !BbPlatform::ReadProcessMemory(reinterpret_cast<const void*>(flw + 0x50), &fov, sizeof fov)) {
            return 0;
        }
        for (float v : m) if (!std::isfinite(v)) return 0;
        if (!std::isfinite(fov) || !(fov > 0.05f && fov < 3.0f)) fov = 0.75049158f;

        // Bloodborne's FollowCam matrix (flw+0x10..0x40) is row-major camera-to-world in a
        // left-handed world (+X right, +Y up, +Z forward into screen):
        //   row 0 = Right = Cross3(Up, Fwd)
        //   row 1 = Up    = Cross3(Fwd, Right)
        //   row 2 = Fwd   (look direction)
        //   row 3 = Position
        const std::array<float, 3> fwd0 = Norm3({m[8], m[9], m[10]}, {0.0f, 0.0f, 1.0f});
        const std::array<float, 3> fh = Norm3({fwd0[0], 0.0f, fwd0[2]}, {0.0f, 0.0f, 1.0f});
        g_fc.fov = fov;
        g_fc.yaw_dir = fh;
        g_fc.pitch = std::asin(std::clamp(fwd0[1], -0.99f, 0.99f));
        g_fc.pos = {m[12], m[13], m[14]};

        if (g_fc.env_active) {
            if (const char* env_la = std::getenv("BB_FREECAM_LOOKAT"); env_la && env_la[0] != '\0') {
                float ex = 0, ey = 0, ez = 0, tx = 0, ty = 0, tz = 0;
                if (std::sscanf(env_la, "%f,%f,%f,%f,%f,%f", &ex, &ey, &ez, &tx, &ty, &tz) == 6) {
                    g_fc.pos = {ex, ey, ez};
                    const std::array<float, 3> dir = Norm3({tx - ex, ty - ey, tz - ez}, {0.0f, 0.0f, 1.0f});
                    g_fc.yaw_dir = Norm3({dir[0], 0.0f, dir[2]}, {0.0f, 0.0f, 1.0f});
                    g_fc.pitch = std::asin(std::clamp(dir[1], -0.99f, 0.99f));
                }
            } else if (const char* env_pos = std::getenv("BB_FREECAM_POS"); env_pos && env_pos[0] != '\0') {
                float ex = 0, ey = 0, ez = 0, eyaw = 0, epitch = 0;
                const int n = std::sscanf(env_pos, "%f,%f,%f,%f,%f", &ex, &ey, &ez, &eyaw, &epitch);
                if (n >= 3) {
                    g_fc.pos = {ex, ey, ez};
                    if (n >= 4) {
                        const float yr = eyaw * 0.0174532925f;
                        g_fc.yaw_dir = Norm3({std::sin(yr), 0.0f, std::cos(yr)}, {0.0f, 0.0f, 1.0f});
                    }
                    if (n >= 5) {
                        g_fc.pitch = std::clamp(epitch * 0.0174532925f, -1.48f, 1.48f);
                    }
                }
            }
        }
        g_fc.look_yaw = g_fc.look_pitch = 0.0f;
        g_fc.accum_dt = 0.0f;
        g_fc.reset = false;
        g_fc.active = true;
        std::printf("Engine: Free Camera on at (%.2f, %.2f, %.2f), yaw dir (%.2f, %.2f), pitch %.2f\n",
                    g_fc.pos[0], g_fc.pos[1], g_fc.pos[2], g_fc.yaw_dir[0], g_fc.yaw_dir[2], g_fc.pitch);
    }

    const std::array<float, 3> world_up{0.0f, 1.0f, 0.0f};
    std::array<float, 3> r_horiz = Norm3(Cross3(world_up, g_fc.yaw_dir), {1.0f, 0.0f, 0.0f});

    if (std::fabs(g_fc.look_yaw) > 1e-6f) {
        const float ca = std::cos(g_fc.look_yaw);
        const float sa = std::sin(g_fc.look_yaw);
        g_fc.yaw_dir = Norm3({g_fc.yaw_dir[0] * ca + r_horiz[0] * sa, 0.0f,
                              g_fc.yaw_dir[2] * ca + r_horiz[2] * sa},
                             g_fc.yaw_dir);
        g_fc.look_yaw = 0.0f;
        r_horiz = Norm3(Cross3(world_up, g_fc.yaw_dir), {1.0f, 0.0f, 0.0f});
    }
    if (std::fabs(g_fc.look_pitch) > 1e-6f) {
        g_fc.pitch = std::clamp(g_fc.pitch + g_fc.look_pitch, -1.48f, 1.48f);
        g_fc.look_pitch = 0.0f;
    }

    const float cp = std::cos(g_fc.pitch), sp = std::sin(g_fc.pitch);
    const std::array<float, 3> fwd{g_fc.yaw_dir[0] * cp, sp, g_fc.yaw_dir[2] * cp};
    const std::array<float, 3> right = r_horiz;
    const std::array<float, 3> up = Norm3(Cross3(fwd, right), world_up);

    const float dt = std::clamp(g_fc.accum_dt, 0.0f, 0.1f);
    g_fc.accum_dt = 0.0f;
    if (dt > 0.0f) {
        const float dist = g_fc.speed * dt;
        for (int a = 0; a < 3; ++a) {
            g_fc.pos[a] += (fwd[a] * g_fc.move_fwd + right[a] * g_fc.move_right) * dist;
        }
        g_fc.pos[1] += g_fc.move_up * dist;
    }

    const float out_m[16] = {
        right[0],    right[1],    right[2],    0.0f,
        up[0],       up[1],       up[2],       0.0f,
        fwd[0],      fwd[1],      fwd[2],      0.0f,
        g_fc.pos[0], g_fc.pos[1], g_fc.pos[2], 1.0f,
    };
    // FollowCam: 4x4 camera-to-world at +0x10, vertical FOV at +0x50.
    std::memcpy(reinterpret_cast<void*>(flw + 0x10), out_m, sizeof out_m);
    std::memcpy(reinterpret_cast<void*>(flw + 0x50), &g_fc.fov, sizeof g_fc.fov);
    return 0;
}

// Hook A (Update entry): remember the CSFieldCamera.
std::int64_t __attribute__((sysv_abi)) OnFieldCamera(std::uint64_t, const std::uint64_t* saved) {
    const std::uint64_t cam = saved ? saved[5] : 0;
    if (cam) g_freecam_cam.store(cam, std::memory_order_relaxed);
    return 0;
}

// Hook B (after the follow-camera solver): drive FollowCam.
std::int64_t __attribute__((sysv_abi)) OnFieldCameraApply(std::uint64_t, const std::uint64_t*) {
    return ApplyFreeCam(g_freecam_cam.load(std::memory_order_relaxed));
}
}

bool Install(std::uint8_t* image, std::size_t size) {
    bool freecam_ok = false;
    if (BbEngine::Prepare(g_freecam_hook, image, size, kFieldCamUpdate, kFieldCamEntry, OnFieldCamera) &&
        BbEngine::Prepare(g_freecam_apply_hook, image, size, kFieldCamApply, kFieldCamApplyCode,
                          OnFieldCameraApply, true)) {
        BbEngine::Hook both[2] = {g_freecam_hook, g_freecam_apply_hook};
        BbEngine::Commit(std::span<BbEngine::Hook>(both, 2));
        g_freecam_hooked.store(true, std::memory_order_relaxed);
        freecam_ok = true;
        std::printf("Engine: live Free Camera hook ready (Light Studio)\n");
    }

    const auto& s = BbSettings::Get();
    const int w = BbSettings::OutputWidth(s.startup_output_res), h = BbSettings::OutputHeight(s.startup_output_res);
    const bool narrow = s.widescreen && w > 0 && h > 0 && std::int64_t(w) * 9 < std::int64_t(h) * 16;
    g_controls = s.camera_controls;
    if (!g_controls && !narrow) return freecam_ok;
    auto matches = [&](std::size_t at, const std::uint8_t* b, std::size_t n) {
        return at <= size && n <= size - at && std::memcmp(image + at, b, n) == 0;
    };
    if (!matches(kRepositoryLoad, kLeaR14, sizeof kLeaR14) || !matches(kSlotCount, kSlotCountCode, sizeof kSlotCountCode) ||
        !matches(kSlotFirst, kSlotFirstCode, sizeof kSlotFirstCode) ||
        (!matches(kFovCap, kCapped, sizeof kCapped) && !matches(kFovCap, kUncapped, sizeof kUncapped))) {
        std::printf("Engine: camera off: the follow camera's code is not 1.09's\n");
        return freecam_ok;
    }
    std::int32_t d = 0;
    std::memcpy(&d, image + kRepositoryLoad + sizeof kLeaR14, 4);
    const std::size_t repository = std::size_t(std::int64_t(kRepositoryLoad + sizeof kLeaR14 + 4) + d);
    if (repository > size - 8) return freecam_ok;
    std::memcpy(image + kFovCap, kUncapped, sizeof kUncapped);
    g_repository = reinterpret_cast<std::uint64_t>(image + repository);
    g_active = true;
    std::printf(g_controls ? "Engine: camera adjustments enabled (distance, height and FOV)\n"
                           : "Engine: camera FOV for a screen narrower than 16:9 (Vert+)\n");
    return true;
}

bool Active() { return g_active || g_freecam_hooked.load(std::memory_order_relaxed); }

bool FreeCamAvailable() {
    return g_freecam_hooked.load(std::memory_order_relaxed) &&
           g_freecam_seen.load(std::memory_order_relaxed);
}

bool FreeCamEnabled() { return g_freecam_want.load(std::memory_order_relaxed); }

void SetFreeCamEnabled(bool enabled) {
    if (!g_freecam_hooked.load(std::memory_order_relaxed)) {
        g_freecam_want.store(false, std::memory_order_relaxed);
        return;
    }
    g_freecam_want.store(enabled, std::memory_order_relaxed);
    if (!enabled) {
        std::scoped_lock lock{g_freecam_mutex};
        g_fc.move_fwd = g_fc.move_right = g_fc.move_up = 0.0f;
        g_fc.look_yaw = g_fc.look_pitch = 0.0f;
        g_fc.accum_dt = 0.0f;
    }
}

void ResetFreeCam() {
    std::scoped_lock lock{g_freecam_mutex};
    g_fc.reset = true;
}

void FeedFreeCam(float move_fwd, float move_right, float move_up, float look_yaw_rad,
                 float look_pitch_rad, float dt_sec, float speed_mps) {
    if (!g_freecam_want.load(std::memory_order_relaxed)) return;
    std::scoped_lock lock{g_freecam_mutex};
    g_fc.move_fwd = std::clamp(move_fwd, -1.0f, 1.0f);
    g_fc.move_right = std::clamp(move_right, -1.0f, 1.0f);
    g_fc.move_up = std::clamp(move_up, -1.0f, 1.0f);
    if (std::isfinite(look_yaw_rad)) g_fc.look_yaw += look_yaw_rad;
    if (std::isfinite(look_pitch_rad)) g_fc.look_pitch += look_pitch_rad;
    if (std::isfinite(dt_sec) && dt_sec > 0.0f) {
        g_fc.accum_dt = std::min(g_fc.accum_dt + dt_sec, 0.1f);
    }
    if (std::isfinite(speed_mps) && speed_mps > 0.0f) {
        g_fc.speed = std::clamp(speed_mps, 0.25f, 80.0f);
    }
}

void Tick() {
    if (!g_active) return;
    const auto& s = BbSettings::Get();
    const std::array<float, 4> scale = {g_controls ? s.camera_distance_scale.load() : 1.0f,
                                        g_controls ? s.camera_height_scale.load() : 1.0f,
                                        g_controls ? s.camera_fov_scale.load() : 1.0f, Widescreen::NarrowFovFactor()};
    for (const float f : scale) if (!std::isfinite(f)) return;
    const bool neutral = scale == std::array<float, 4>{1, 1, 1, 1};
    if (neutral && g_said == scale) return;
    if (!g_file || g_ticks++ % 150 == 0) {
        const std::uint64_t file = FindFile();
        if (!file) return;
        if (file != g_file && !ReadRows(file)) return;
    }
    if (!IsLockCam(g_file)) {
        g_file = 0;
        g_rows.clear();
        return;
    }
    for (Row& row : g_rows) {
        for (unsigned f = 0; f < 3; ++f) {
            float now = 0;
            if (!Peek(row.at + kFields[f], &now) || !std::isfinite(now)) {
                g_file = 0;
                g_rows.clear();
                return;
            }
            if (now != row.written[f]) row.source[f] = now;
            const float want = Value(row.source[f], f, scale);
            if (now != want) std::memcpy(reinterpret_cast<void*>(row.at + kFields[f]), &want, sizeof want);
            row.written[f] = want;
        }
    }
    if (scale != g_said) {
        std::printf("Engine: camera distance x%.2f, height x%.2f, FOV x%.2f, Vert+ x%.4f\n", scale[0], scale[1],
                    scale[2], scale[3]);
        g_said = scale;
    }
}
}
