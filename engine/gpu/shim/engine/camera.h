// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <cstddef>
#include <cstdint>

namespace BbEngine::Camera {
bool Install(std::uint8_t* image, std::size_t size);
void Tick();
bool Active();

// Live Free Camera (hooks Bloodborne 1.09 CSFieldCamera::UpdateDebugCam directly; no restart needed).
bool FreeCamAvailable();
bool FreeCamEnabled();
void SetFreeCamEnabled(bool enabled);
void ResetFreeCam();
void FeedFreeCam(float move_fwd, float move_right, float move_up, float look_yaw_rad,
                 float look_pitch_rad, float dt_sec, float speed_mps);
}
