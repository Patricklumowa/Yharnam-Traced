// SPDX-License-Identifier: GPL-2.0-or-later
#include <cassert>

#include "video_core/renderer_vulkan/rt/rt_direct.h"

int main() {
    namespace Rt = Vulkan::Rt;
    Rt::Light torch{};
    torch.kind = Rt::LightKind::Point;
    torch.has_world = torch.emitter = true;
    torch.radius = 4.0f;
    torch.world = {0, 0, 3};
    torch.position = torch.world;
    torch.color = {2, 1, 0.3f};
    std::array<std::array<float, 3>, 2> flames{{{0, 0, 5}, torch.world}};
    torch.held = Rt::MatchFlameParticles(torch, flames) == Rt::FlameMatch::Held;
    assert(torch.held);
    assert(Rt::MatchFlameParticles(torch, {}) == Rt::FlameMatch::None);

    Rt::Light lamp = torch;
    lamp.held = false;
    lamp.world = {4, 0, -3};
    lamp.position = {0, 0, 12};
    flames[0] = lamp.world;
    assert(Rt::MatchFlameParticles(lamp, flames) == Rt::FlameMatch::Nearby);
    Rt::LightKeepView view{};
    view.view = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
    view.valid = true;
    view.xs = view.ys = 1;
    view.offscreen_frames = 1800;

    Rt::DirectTracks tracks;
    std::vector<Rt::Light> drawn;
    for (uint64_t frame = 0; frame < 80; ++frame) {
        Rt::MergeDirectLights({torch, lamp}, frame, 2, tracks, drawn, nullptr, &view);
        assert(drawn.size() == 2);
        assert(Rt::CarriedFlameAt(tracks.list, frame, torch.world));
        assert(!Rt::CarriedFlameAt(tracks.list, frame, lamp.world));
    }
    assert(!Rt::CarriedFlameAt(tracks.list, 80, torch.world));
    Rt::MergeDirectLights({}, 80, 2, tracks, drawn, nullptr, &view);
    assert(drawn.size() == 1 && drawn.front().world == lamp.world);
    Rt::MergeDirectLights({}, 85, 2, tracks, drawn, nullptr, &view);
    assert(drawn.size() == 1 && drawn.front().world == lamp.world);

    // An enemy lantern that moved behind the camera gets the normal two-frame grace.
    lamp.world[0] += 0.4f;
    Rt::MergeDirectLights({lamp}, 86, 2, tracks, drawn, nullptr, &view);
    lamp.world[0] += 0.4f;
    Rt::MergeDirectLights({lamp}, 87, 2, tracks, drawn, nullptr, &view);
    assert(Rt::CarriedFlameAt(tracks.list, 87, lamp.world));
    Rt::MergeDirectLights({}, 89, 2, tracks, drawn, nullptr, &view);
    assert(drawn.size() == 1);
    Rt::MergeDirectLights({}, 90, 2, tracks, drawn, nullptr, &view);
    assert(drawn.empty());

    Rt::MergeDirectLights({torch}, 100, 2, tracks, drawn, nullptr, &view);
    torch.held = false; // Weapon FX stop before the game stops submitting its point light.
    Rt::MergeDirectLights({torch}, 101, 2, tracks, drawn, nullptr, &view);
    assert(drawn.size() == 1 && drawn.front().held);
    Rt::MergeDirectLights({}, 102, 2, tracks, drawn, nullptr, &view);
    assert(drawn.empty());
    Rt::MergeDirectLights({torch}, 103, 2, tracks, drawn, nullptr, &view);
    assert(drawn.size() == 1 && !drawn.front().held);

    // A long-lived, stationary torch can have more trailing light draws than
    // the particle grace. It still leaves on its first absent draw.
    torch.held = true;
    for (uint64_t frame = 104; frame < 144; ++frame) {
        Rt::MergeDirectLights({torch}, frame, 2, tracks, drawn, nullptr, &view);
    }
    torch.held = false;
    for (uint64_t frame = 144; frame < 154; ++frame) {
        Rt::MergeDirectLights({torch}, frame, 2, tracks, drawn, nullptr, &view);
    }
    assert(!drawn.front().held);
    assert(Rt::UseAuthoredFlash(tracks.list.front(), false));
    drawn.push_back(lamp); // confirmed fixture appended by the renderer
    drawn.push_back(lamp); // provisional glow at the same scene hook
    drawn.back().draw_limited = true;
    Rt::ExpireUndrawnLights(drawn, tracks.list, 154, 2);
    const std::array<float, 3> dark{};
    assert(drawn[0].color == dark && drawn[1].color == lamp.color && drawn[2].color == dark);
    Rt::MergeDirectLights({}, 154, 2, tracks, drawn, nullptr, &view);
    assert(drawn.empty());

    Rt::MergeDirectLights({torch}, 155, 2, tracks, drawn, nullptr, &view);
    assert(Rt::UseAuthoredFlash(tracks.list.front(), false));
    assert(!Rt::UseAuthoredFlash(tracks.list.front(), true));
    tracks.list.front().light.position[2] = 12.0f;
    assert(!Rt::UseAuthoredFlash(tracks.list.front(), false));
    tracks.list.front().light.position = torch.position;
    tracks.list.front().frames = Rt::DirectKeepMinFrames;
    assert(!Rt::UseAuthoredFlash(tracks.list.front(), false));

    torch.held = true;
    Rt::MergeDirectLights({torch}, 156, 2, tracks, drawn, nullptr, &view);
    torch.held = false;
    torch.position[2] = 12.0f; // camera backed away from an anchored fixture
    Rt::MergeDirectLights({torch}, 157, 2, tracks, drawn, nullptr, &view);
    Rt::MergeDirectLights({}, 164, 2, tracks, drawn, nullptr, &view);
    assert(drawn.size() == 1 && !drawn.front().held);

    assert(Rt::ObservedGlowWeight(20, 20, 3, 45) == 0.0f);
    const float early = Rt::ObservedGlowWeight(20, 20, 4, 45);
    assert(early > 0.0f && early < 1.0f);
    assert(Rt::ObservedGlowWeight(21, 20, 4, 45) == early);
    assert(Rt::ObservedGlowWeight(22, 20, 4, 45) == 0.0f);
    assert(Rt::ObservedGlowWeight(20, 20, 12, 45) == 1.0f);
}
