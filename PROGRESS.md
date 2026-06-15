# Magpie Linux Progress Report

Date: 2026-06-15

## Current status

The project now has a working CLI-first Wayland/portal implementation path:

- Portal session startup through XDG RemoteDesktop/ScreenCast.
- Capture-only sessions use the ScreenCast portal directly so window selection is handled by the compositor portal UI.
- GStreamer/PipeWire capture through `pipewiresrc`.
- MagpieFX parsing, graph sizing, HLSL-to-SPIR-V compilation through DXC.
- wgpu compute execution for selected effect graphs.
- Live wgpu presenter with windowed and borderless fullscreen modes.
- Dynamic effect graph rebuild when the presenter target size changes.
- Pointer, button, wheel, and keyboard forwarding through RemoteDesktop portal events.
- Input-state cleanup on focus loss or shutdown to avoid stale pressed keys/buttons.
- Software cursor drawing for non-embedded cursor modes.
- Runtime stats output.
- One-shot raw capture export.
- One-shot real capture -> effect graph -> offscreen render export.
- Presenter screenshot export through F12 and `--screenshot-on-start`.

This is a usable MVP for the main CLI path, not yet a complete replacement for every Windows Magpie feature.

## Implemented plan coverage

### Workspace

- `magpie-core`: config, public effect/profile types, presets, MagpieFX metadata, size expressions.
- `magpie-portal`: ScreenCast-only capture sessions, RemoteDesktop+ScreenCast input sessions, source selection, restore token handling, PipeWire stream metadata, input mapper.
- `magpie-capture`: GStreamer `pipewiresrc` pipeline construction, PipeWire target selection, frame extraction, crop and FPS limiting.
- `magpie-render`: wgpu device/surface setup, effect graph, DXC compilation, compute pipelines, presenter, screenshots, render readback.
- `magpie-runtime`: `FrameSource -> EffectGraph -> Presenter -> InputMapper` orchestration.
- `magpie-cli`: CLI entry points for scale, effects, shader-check, render-smoke, config init, capture, rendered capture, fullscreen, and screenshots.

### Effects and presets

- Built-in default presets are present: Lanczos, FSR, FSRCNNX, CuNNy, Anime4K, CRT-Geom, Integer Scale 2x.
- MagpieFX parser handles parameters, textures, samplers, passes, source textures, PS-style passes, multi-output passes, and texture size expressions.
- HLSL effects are compiled to SPIR-V through DXC with Vulkan binding partitioning.
- Runtime graph appends Bicubic when the selected effect output does not match the requested presenter target.
- Render smoke supports all presets and SHA-256 expectation checks.

### Capture and rendering

- The real portal/GStreamer capture path can feed both:
  - the live presenter, and
  - offscreen render export through `--capture-rendered-frame`.
- CPU upload is the currently verified presenter path.
- DMABuf caps negotiation exists, but direct wgpu import is not implemented yet.

### Input

- Pointer motion is mapped from presenter coordinates back into the captured stream coordinates.
- Pointer buttons, wheel events, and keyboard keycodes are forwarded through RemoteDesktop portal methods.
- Resize events update the input mapper destination size.
- Focus loss and shutdown release tracked pressed keys/buttons.

### CLI usability

Important scale options now include:

- `--preset`
- `--effect`
- `--param`
- `--scale`
- `--scaling-type`
- `--target-size`
- `--fullscreen`
- `--crop`
- `--fps-limit`
- `--cursor-mode`
- `--capture-frame`
- `--capture-rendered-frame`
- `--capture-smoke-frames`
- `--screenshot-dir`
- `--screenshot-on-start`
- `--stats-interval-ms`

## Verification evidence

### Unit and doctests

`cargo test --workspace` passes.

Current unit-test count by crate:

- `magpie-capture`: 8
- `magpie-cli`: 21
- `magpie-core`: 10
- `magpie-portal`: 8
- `magpie-render`: 27
- `magpie-runtime`: 19

Total current unit tests: 93.

### Real portal/render validation

Verified command after the ScreenCast-only portal split:

```text
cargo run -p magpie-cli -- scale --preset Lanczos --target-size 1280x720 --require-window-source --no-input --no-dmabuf --ignore-restore-token --screenshot-dir /tmp/magpie-window-scale-shots --screenshot-on-start --stats-interval-ms 1000 --portal-timeout-ms 90000 --capture-timeout-ms 8000
```

Observed result on KDE Wayland:

- The ScreenCast-only path opened the portal selection UI and returned a `Window` stream.
- Portal stream: `node=Some(115)`, `source=Window`.
- GStreamer captured `1435x941 RGBA8`.
- Scaling plan was `1435x941 -> 1098x720` through Lanczos, then auto Bicubic to `1280x720`.
- Presenter screenshot was written to `/tmp/magpie-window-scale-shots/magpie-screenshot-000001.ppm`.
- The screenshot dimensions were `1280x720`.
- The initial black/white grid artifact was traced to the Linux PS-style shader entrypoint writing only one 8x8 quadrant of each 16x16 workgroup. The entrypoint now matches upstream Magpie by writing all four 8x8 quadrants.

Verified command after the PS-style entrypoint fix:

```text
cargo run -p magpie-cli -- scale --preset Lanczos --capture-rendered-frame /tmp/magpie-grid-debug/rendered-lanczos-same-fixed.ppm --target-size 1435x941 --require-window-source --no-input --no-dmabuf --ignore-restore-token --portal-timeout-ms 90000 --capture-timeout-ms 8000
```

Observed result on KDE Wayland:

- The ScreenCast-only path returned a `Window` stream.
- GStreamer captured `1435x941 RGBA8`.
- Lanczos rendered at equal size, `1435x941 -> 1435x941`.
- Output was written to `/tmp/magpie-grid-debug/rendered-lanczos-same-fixed.ppm`.
- Output SHA-256: `623b91793a9750c4882a9b4bbbd0a1226cdbacd92a77a2eecea82cbb32b3979b`.
- Pixel sampling and visual inspection of `/tmp/magpie-grid-debug/rendered-lanczos-same-fixed.png` show the grid artifact is gone.

Verified command:

```text
cargo run -p magpie-cli -- scale --preset Lanczos --no-input --no-dmabuf --ignore-restore-token --screenshot-dir /tmp/magpie-live-shots --screenshot-on-start --stats-interval-ms 1000 --portal-timeout-ms 90000 --capture-timeout-ms 8000
```

Observed result:

- Portal session returned a PipeWire stream. This older validation used the previous RemoteDesktop-backed capture-only path and may return a monitor stream on KDE.
- GStreamer captured `1920x1080 RGBA8`.
- Lanczos graph compiled and ran in the presenter.
- Runtime stats continued at about 46 FPS.
- Presenter screenshot was written to `/tmp/magpie-live-shots/magpie-screenshot-000001.ppm`.
- The screenshot file is a PPM with header `P6 1920 1020 255` and size `5875217` bytes.

Verified command:

```text
cargo run -p magpie-cli -- scale --preset Lanczos --capture-rendered-frame /tmp/magpie-rendered.ppm --target-size 640x360 --no-dmabuf --ignore-restore-token --portal-timeout-ms 70000 --capture-timeout-ms 8000
```

Observed result:

- Portal/GStreamer captured a real `1920x1080 RGBA8` frame.
- Lanczos rendered it offscreen to `640x360`.
- Output was written to `/tmp/magpie-rendered.ppm`.
- Output SHA-256: `c577f7f5b177e86f1d6cce649ec079d3f589e85d67140ee4d20a4c89fd64eb61`.

## Remaining major work

The following are still needed before calling the original full goal complete:

- Direct DMABuf import or an equivalent zero-copy/low-copy path into wgpu.
- Cursor metadata parsing from PipeWire/GStreamer when `CursorMode::Metadata` is selected.
- Reliable live RemoteDesktop input validation on the target compositor; portal input authorization has been intermittent in this environment.
- Automated GNOME/KDE portal integration tests.
- Golden image assets and stable render comparison tests beyond hash-based smoke checks.
- Performance benchmark harness for CPU upload vs DMABuf targets.
- Install/package layout for effects, binary, desktop entry, and default config.
- Optional GUI or tray-style control surface if CLI is no longer sufficient.

## Recommended next block

The next main-feature block should be one of:

1. Direct DMABuf import into wgpu for the presenter path.
2. Cursor metadata extraction and rendering.
3. Packaging/install layout with effects discovery outside the source tree.
4. Automated integration/performance test scripts for the portal and render paths.

## Goal audit

The CLI MVP is running and verified, but the original full objective is not completely satisfied yet. In particular, DMABuf import, cursor metadata, integration/performance testing, and packaging remain open.
