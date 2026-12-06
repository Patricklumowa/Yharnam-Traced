<div align="center">

<img src="launcher/windows/BloodborneLauncher/Assets/yharnam-banner.jpg" alt="Yharnam Traced" width="100%" />

# Yharnam Traced

### The Most Optimized Bloodborne on PC — Up to 185 FPS Raw Raster & 86–108 FPS Native Full Path Tracing

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-d98e2b.svg)](LICENSE)
[![Graphics API: Vulkan 1.3](https://img.shields.io/badge/Vulkan-1.3%20Ray%20Tracing-c41e3a.svg)](#lightweight-full-path-tracing)
[![Frame Gen: DLSS-G & FSR 3.1](https://img.shields.io/badge/Frame%20Gen-DLSS--G%20%26%20FSR%203.1-58a6ff.svg)](#low-overhead-frame-generation)
[![Platform: Windows & Linux](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux-2e2b33.svg)](#building-from-source)

**Yharnam Traced** pushes Bloodborne on PC further than any other build — delivering **172–185 FPS in native 1080p raw raster** (**+13% to +23% faster than Vanilla Lantern Engine** and **+8.5% to +23.5% faster than SuperMedo** with tighter p99 frame pacing and lower GPU power draw), while running **full 2-bounce hardware Path Tracing + 3D Froxel Volumetrics at 86–108 native GPU FPS** (scaling further with **2x FSR 3.1 Frame Generation** and **DLSS-G 2x–6x MFG**) inside **~4.0–4.3 GB VRAM** on an 8 GB laptop GPU.

*An independent, **Performance and Path Tracing Focused** fork of **[Lantern Engine](https://github.com/Awakenchan/LanternEngine)** by **Awakenchan** and **[Joao's Path Tracing](https://github.com/Joaovitor404silva/bloodborne-pc-path-tracing)** by **Joao**.*  
*Full credit and huge thanks to **Awakenchan** (developer of Lantern Engine) and **Joao** (creator of Bloodborne Path Tracing) for making this possible.*

</div>

---

> [!IMPORTANT]
> **Disclaimer & Legal Notice:** **Yharnam Traced** contains **no copyrighted game files, PlayStation firmware, or proprietary assets**. You must supply your own legally dumped copy of **Bloodborne (v1.09)** from your PS4.  
> This is an **unofficial, modified fork** based on [Lantern Engine by Awakenchan](https://github.com/Awakenchan/LanternEngine) and [Joao's Path Tracing](https://github.com/Joaovitor404silva/bloodborne-pc-path-tracing) — it is **not** an official Lantern Engine release. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) for full GNU GPL-3.0-or-later + Section 7 terms.

---

## Testing Device

All benchmarks below were measured on the same machine under identical thermally-controlled conditions (≥45 s cooldown to GPU ≤53 °C between runs, verified unthrottled CPU boost ~4.0–4.4 GHz, warmed shader caches, zero shader compiles during measurement):

- **Laptop:** ASUS TUF Gaming A16 (`FA608PP`)
- **CPU:** AMD Ryzen 9 8940HX (16 Cores / 32 Threads)
- **GPU:** NVIDIA GeForce RTX 5070 Laptop GPU (8 GB GDDR7, Driver `621.01`)
- **RAM:** 16 GB DDR5 (15 GB usable)
- **OS:** Windows 11 (Build 26300)

---

## Performance Report — Engine Comparison (PT OFF)

Apples-to-apples **1920×1080 native raw raster** comparison (**Upscaler OFF**, **Path Tracing OFF**, **Frame Gen OFF**, uncapped FPS, identical in-game effects, out-of-the-box launcher defaults):

| Scene | Vanilla [Lantern Engine](https://github.com/Awakenchan/LanternEngine) (`v0.9.43`) | SuperMedo (`v1.9.8.6`) | **Yharnam Traced (PT OFF)** | Gain vs. Vanilla / SuperMedo |
|---|---:|---:|---:|---|
| **Central Yharnam** | `163.7 FPS` *(`6.04 / 8.37 ms`)* | `150.0 FPS` *(`6.31 / 10.03 ms`)* | **`185.3 FPS`** *(**`5.39 / 7.53 ms`**)* | **`+13.2%`** vs. Vanilla · **`+23.5%`** vs. SuperMedo |
| **Hunter's Workshop** | `140.3 FPS` *(`6.88 / 11.21 ms`)* | `159.1 FPS` *(`6.18 / 8.76 ms`)* | **`172.7 FPS`** *(**`5.77 / 8.09 ms`**)* | **`+23.1%`** vs. Vanilla · **`+8.5%`** vs. SuperMedo |

*Numbers in parentheses show `median / p99` frame times. **Yharnam Traced** leads both scenes in raw FPS and p99 frame pacing while drawing ~12 W less GPU power than SuperMedo (`73–80 W` vs. `85–92 W`).*

---

## Path Tracing & Frame Generation

Measured on **Yharnam Traced** at **1920×1080** (`960×540` internal render, DLSS Preset L `preset=3`, `render_scale=1.30`) with **full hardware Path Tracing enabled** (2-bounce ReSTIR GI `sparse=2` + SHaRC Radiance Cache + Direct Shadows + Reflections + Depth-Culled 3D Froxel Volumetric Fog), clock-normalized interleaved A/B GPU profiling (`BB_GPU_PROFILE=1`, `pt_adaptive_ms=0`):

| Scene | Previous PT Build (FG OFF) | **Latest PT Build (FG OFF)** | RT Pipeline Time | Base GPU Gain | Visual Diff |
|---|---:|---:|---:|---:|---|
| **Central Yharnam** | `83.5 FPS` *(`11.98 ms`)* | **`94.5 FPS`** *(**`10.59 ms`**)* | `6.82 → 5.43 ms` (**`-20.4%`**) | **`-1.39 ms`** (**`+11.0 FPS`**) | Pixel-identical (`MAE ~1.1–1.4`) |
| **Hunter's Workshop** | `80.4 FPS` *(`12.44 ms`)* | **`86.5–91.3 FPS`** *(**`10.95–11.56 ms`**)* | `7.09 → 5.47–5.84 ms` (**`-17.6% to -21.4%`**) | **`-0.88 to -1.58 ms`** (**`+6.1 to +11.4 FPS`**) | Pixel-identical (`MAE 0.81`) |
| **Hunter's Dream** | `86.8 FPS` *(`11.52 ms`)* | **`107.8 FPS`** *(**`9.28 ms`**)* | `5.94 → 3.79 ms` (**`-36.0%`**) | **`-2.24 ms`** (**`+21.0 FPS`**) | Visual parity (`MAE 2.15`) |

*Both **NVIDIA DLSS Frame Generation (2x–6x MFG + Reflex Boost)** and **AMD FSR 3.1 Frame Generation (2x)** are integrated and optimized on top of these base frame rates. Prior to the Tier-3 PT optimizations, FSR 3.1 FG 2x already delivered **`133.9 FPS`** in Central Yharnam and **`136.2 FPS`** in Hunter's Workshop (`0` dropped frames, `~4.0–4.3 GB` VRAM), and now scales cleanly with the higher base GPU throughput, dedicated present-queue pacing, and accurate presented FPS reporting.*

---

## Lightweight Full Path Tracing

- **4-Byte SER GI Fast Pipeline & Pre-Hit SHaRC Radiance Cache (`RT_GI_FAST` + `RT_GI_SHARC`):** Dedicated 3-stage `rgen`/`ahit`/`miss` Shader Execution Reordering pipelines shrink ray payloads **16× (`64 B → 4 B`)**, drop closest-hit overhead, and pair with a `16 MiB` L2-resident SHaRC grid (`524,288` slots, enabled by default, live-toggleable via `BB_RT_SHARC`) queried ahead of `HitSurface` using a single geometric face-normal load — skipping albedo/normal textures, bounce direct lighting, and bounce 2 on cache hits (**-15.7% to -19.3%** GI GPU time in Workshop).
- **Direct Lighting & Shadow Overhaul (`-20.7% to -51.5%` `rt_direct`):** Replaces 2,040× per-tile `VoteWorldSet()` loops with one `rt_world_set.comp` pass, replaces 8-barrier checkerboard moon queues with 1-barrier full-res 1-SPP blue-noise moon + temporal EMA, adds hardware `MaskThin`/`MaskThick` TLAS tagging + workgroup-uniform temporal solid caching for `ThinCard` + far-first `ThinMoonVisibility`, and uses coherent Top-3 point-light shading with FP16-packed radiance and checkerboard-antithetic secondary penumbra rays.
- **Priority-Aware BLAS Refit Budgeting (`-34% to -65%` `rt_build`):** Character, enemy, weapon, and cloak meshes (`≤ 16,384` tris, `BB_RT_REFIT_PRIORITY_TRIS`) refit every frame with zero animation lag, while giant wind-swaying foliage/flower fields stagger smoothly across 5 frames (`BB_RT_REFIT_BUDGET=160000`, `BB_RT_REFIT_MAX=90`), paired with streamlined `PickNormal()` in `rt_gather.comp`.
- **Bit-Exact Water-Sheet & Glass Ray Culling:** `BounceFlagWaterSheets` skips wasted `MaskWater` primary GI queries in scenes without water sheets, and `glass_instances` tracking disables glass probes when no glass panes exist in the TLAS.
- **Zero-Rebuild Skinned OMM Reuse & Crisp Silhouettes:** Reuses baked `VkMicromapEXT` + index slices across skinned BLAS rebuilds (**4.53M** fewer wasted triangle bakes per 600 frames), paired with UV-pool alpha reservation, dynamic `alpha_ref`, and `RT0.a` fallback so weeds, grass, fences, and cobwebs cast sharp silhouettes instead of solid cards.
- **Depth-Culled 3D Froxel Volumetric Fog:** Replaced 2D screen-space fog marching with true depth-culled 3D froxel volumetric lighting and godray shafts (`0.19–0.28 ms`).
- **Redundant Stock Pass Skipping:** Skips **49,000–65,500** stock shadow-map draws per run (eliminating the `4096×4096` raster shadow pass) and skips full texture/buffer binding on 135–310 skipped deferred light draws per frame.
- **Persistent VRAM Refit Cache & Async `rt_probe`:** Keeps updatable BLAS indices in a 16 MiB device-local VRAM buffer (eliminating **4 MB/frame** of PCIe write-combined CPU copies) and overlaps `rt_probe` with final BLAS builds.
- **Cross-Vendor Hardware RT Compatibility (NVIDIA RTX & AMD RDNA 2/3/4):** Binds the KHR TLAS via standard `VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR` descriptors across all ray-query and ray-tracing shaders (avoiding `OpConvertUToAccelerationStructureKHR` compiler rejections on AMD Windows Adrenalin RDNA 2 drivers), keeps all RT compute workgroup shared memory within AMD's `32 KiB` LDS limit (`rt_sky.comp`: `24.8 KiB`), and compiles RT compute pipelines in parallel across up to 8 CPU threads for faster cold startup.
- **Rock-Steady Lighting, Light Studio & Free Camera:** Zero lantern/torch sway jitter (`pt_flame_sway=0.000`), no phantom teleporting lamps, soft contact-hardening point shadows, plus an in-game **Light Studio** and live **Free Camera**.

---

## Low-Overhead Frame Generation

Both **NVIDIA DLSS Frame Generation (Streamline)** and **AMD FSR 3.1 Frame Generation** were rewritten for minimal base-FPS tax, lower latency, and lower VRAM usage:

- **Zero-Copy Direct DLSS-G Slot Capture:** Depth (`R32F`), motion vectors (`RG16F`), and the HUD-less frame write directly into `DlssFrameGen`'s per-frame slots (`dlss_hudless_copy.comp`) — zero duplicate copies and zero unused FSR buffers in VRAM.
- **Dedicated Present Queue & Parallel Overlap (`eBlockNoClientQueues`):** Streamline DLSS-G compute overlaps the next frame's rendering instead of blocking the graphics queue, synced per slot via `inputsProcessingCompletionFence`.
- **Clean Reflex Pacing:** Splits `OnRenderSubmitEnd` / `OnNextFrameStart` around frame-queue waits so Reflex measures true GPU render time with no double-wait stalls.
- **Direct Swapchain UI-Alpha & Fast SDR Copies:** Samples the swapchain backbuffer directly (`eSampled`) to isolate HUD/overlay elements with zero backbuffer copy, and uses `vkCmdCopyImage` instead of a linear blit when SDR size matches the swapchain.
- **Fused FSR 3.1 Compose + Dedicated Present Queue + Accurate FG FPS Counter:** `frame_gen_compose.comp` handles BGRA swapchains natively, caches tiles in shared memory, and fuses `post_process.frag` straight into the generated presentation frame (dropping an RGBA16F intermediate and a full render pass), presents via a dedicated present queue without stalling graphics submits, and reports true presented frame rate (real + generated frames) in the overlay FPS counter for both FSR 3.1 FG and DLSS-G.

---

## CPU & Engine Pipeline Optimizations

- **Async RT Command Recording:** Moved all 9 synchronous RT command-buffer stalls onto async `scheduler.Record()`, cutting recorder syncs by up to **-92%** (`1.0/frame`).
- **Zero Uncached PCIe BAR Reads & Flat RT Tables:** Replaced hash maps in `BlasCache`, `TextureTable`, and `SurfaceHolds` with flat generation-stamped tables, cached BLAS/OMM scratch sizes (eliminating 40–80 driver queries/frame), assembled `SurfaceRecord` in L1/L2 cache for one sequential `memcpy`, and gated non-RT draws early via `WantsDraw()`.
- **HLE Streaming & Copy Batching:** Streams CPU-modified HLE copy sources up to 256 KiB directly through the ring buffer (**-51% to -78%** `VirtualProtect`/frame, **-60%** write faults/sec) and merges non-adjacent `(src, dst)` copy batches (**-20% to -62%** HLE copy GPU time).
- **Lock-Free HLE Semaphores:** Packed 64-bit atomic semaphore slot table + cache-line alignment + adaptive spin (`BB_SEMA_SPIN=256`) cuts main-thread Windows kernel CPU by **-52.6%** and FMOD mixer kernel overhead by **-89.3%**.
- **PGO + ThinLTO (`x86-64-v2` Release Default):** Multi-scene LLVM Profile-Guided Optimization layers additional CPU and frame-pacing gains across both raster and path-traced workloads while staying compatible with every CPU that meets Bloodborne's native PS4 x86-64 ISA requirements (**Intel Haswell 4th-gen Core / Xeon v3+ or AMD Ryzen** with `AVX`, `BMI1`, `MOVBE`, `LZCNT`, `POPCNT`, `SSE4.2`), backed by an upfront CPU ISA check in `bb-start.exe`. *(Source builds can opt into `BB_MARCH=x86-64-v3` for AVX2/FMA/BMI2.)*

---

## Launcher & In-Game Controls

The personalized **Yharnam Traced** launcher features a dark obsidian & warm lantern-light UI with a dedicated **Path Tracing** page (`lantern.ini`) to configure GI, shadows, reflections, 3D froxel fog, DLSS Ray Reconstruction, and atmosphere settings before launching.

Ray Reconstruction uses the normal GI spatial filter by default. To compare how much fine detail and noise reach RR, set `BB_RT_RR_GI_DENOISE=0` in the launch environment. This bypasses the spatial filter after a successful RR evaluation. Removing the override restores the normal filter. Compare the same moving reflection and dark wall at the same render resolution.

| Key / Input | Action |
|---|---|
| `Insert` or `L3 + R3` | Open the in-game **Graphics, Path Tracing, Light Studio & Free Camera** overlay |
| `F9` | **Live Path Tracing ON / OFF** instant toggle in game |
| `H` | Toggle HUD visibility (clean screenshots) |
| `WASD` / `Space` / `Ctrl` + `RMB` | Fly and look in **Free Camera** mode (`F` places a live Light Studio light at camera) |

---

## Building from Source

### 1. Engine (`engine/`)

**Windows (MSYS2 CLANG64):**
Install [MSYS2](https://www.msys2.org/) and open the **CLANG64** shell:
```bash
pacman -S --needed mingw-w64-clang-x86_64-clang mingw-w64-clang-x86_64-lld \
  mingw-w64-clang-x86_64-cmake mingw-w64-clang-x86_64-ninja \
  mingw-w64-clang-x86_64-pkgconf mingw-w64-clang-x86_64-vulkan-headers \
  mingw-w64-clang-x86_64-vulkan-loader mingw-w64-clang-x86_64-sdl3 \
  mingw-w64-clang-x86_64-zlib mingw-w64-clang-x86_64-expat

cd engine
BB_MARCH=x86-64-v2 BB_OPT=-O3 bash build.sh
```
*(Optional PGO: run `BB_PGO=generate bash build.sh`, play briefly to generate `engine/pgo/*.profraw`, then rebuild with `BB_PGO=use BB_MARCH=x86-64-v2 BB_OPT=-O3 bash build.sh`. For AVX2/FMA/BMI2 CPUs only, `BB_MARCH=x86-64-v3` is also supported.)*

**Linux:**
Requires `clang`/`gcc`, `cmake`, `ninja`, `pkg-config`, Vulkan headers/loader, `SDL3`, and `zlib` (or `nix-shell engine/shell.nix`):
```bash
cd engine
BB_MARCH=x86-64-v2 BB_OPT=-O3 bash build.sh
```

### 2. Launcher (`launcher/windows/`)

Requires the [.NET 8+ SDK](https://dotnet.microsoft.com/download):
```powershell
# Windows WPF Launcher (Yharnam Traced.exe)
dotnet build launcher/windows/BloodborneLauncher/BloodborneLauncher.csproj -c Release

# Cross-Platform Avalonia Launcher (Windows / Linux)
dotnet build launcher/windows/LanternLauncher/LanternLauncher.csproj -c Release
```

---

## Credits & Attribution

**Yharnam Traced** would not exist without the work of these developers and projects. Huge thanks and full credit to:

- **[Lantern Engine by Awakenchan](https://github.com/Awakenchan/LanternEngine)** — *Developer of Lantern Engine*, whose fast PC runtime, native shader compiler, upscaler/frame-gen architecture, launcher, and built-in Bloodborne patches form the core of this fork.
- **[Joao's Path Tracing (bloodborne-pc-path-tracing)](https://github.com/Joaovitor404silva/bloodborne-pc-path-tracing)** by **Joao (`Joaovitor404silva`)** — *Creator of Bloodborne Path Tracing*, whose Vulkan hardware ray-tracing pipeline, ReSTIR GI, OMM integration, and lighting architecture brought path tracing to Yharnam.
- **[shadPS4](https://github.com/shadps4-emu/shadPS4)** — Video core, AMD GCN shader recompiler, and PS4 GPU architecture.
- **bbport / bloodborne_pc / DarkIzuku / bbhost / shadNet** — Prior PC port, runtime, and online foundation work (see `engine/licenses/`).
- **[FireBurn / FSR-Vulkan](https://github.com/FireBurn/FSR-Vulkan)**, **NVIDIA DLSS & Streamline**, **Dear ImGui**, and **WPF-UI**.

---

## License

- Portions derived from **Lantern Engine by Awakenchan (`https://github.com/Awakenchan/LanternEngine`)** are licensed under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)** with the **Section 7 additional terms** preserved verbatim in [`NOTICE`](NOTICE).
- Third-party components retain their respective licenses under [`engine/licenses/`](engine/licenses/) and [`LICENSE`](LICENSE).
