# Miro architecture

Miro is a native offline desktop 3D jewelry showcase, configurator, and rendering studio written in Rust. No web frontend, no browser engine, no cloud calls.

## Workspace crates

```
miro/
  xtask/              build hygiene, cache trimming, deps audit, environment doctor (std only)
  crates/
    miro-core/        scene graph, materials, presets, configs, shared types (no GPU deps)
    miro-geo/         procedural ring/band geometry, engraving, measurements (no GPU deps)
    miro-io/          model loaders (glTF/GLB, OBJ, STL, PLY, optional 3DM), normalization, exporters
    miro-render/      wgpu renderer, IBL/HDRI, PBR + gem shaders, post-processing, headless mode
    miro-batch/       bounded-channel multi-stage batch pipeline, scheduler, resume persistence
    miro-store/       SQLite model library, job queue persistence, LRU runtime caches, TOML settings
    miro-viewer/      reusable standalone viewer library + `miro-viewer` binary for showcase export
    miro-app/         desktop egui application (`miro`), OS-specific code isolated in `platform.rs`
    miro-cli/         headless automation CLI (`miro-cli`)
```

## Dependency direction

- `miro-core` has zero GPU, windowing, or database dependencies.
- `miro-geo` depends only on `miro-core`, `glam`, and `serde`, keeping geometry tests fast.
- `miro-io`, `miro-render`, `miro-batch`, and `miro-store` depend on `miro-core` and stay decoupled from `egui`/`winit`.
- `miro-app` wires UI (`egui`), rendering (`miro-render`), IO, storage, geometry, and batch scheduling together, keeping platform-specific APIs in `crates/miro-app/src/platform.rs`.
- `miro-viewer` depends only on `miro-core`, `miro-io`, `miro-render`, and `winit` (no `egui`/`rusqlite`/`zip`) so exported showcases stay small.

## Feature flags (all OFF by default)

- `threedm`: Rhino `.3dm` import (`miro-io`, `miro-app`).
- `exr`: OpenEXR HDRI and 16-bit/float render output (`miro-render`, `miro-app`).
- `pathtrace`: optional compute-shader path tracer (`miro-render`, `miro-app`).
- `video`: MP4/WebM assembly via bundled `ffmpeg` sidecar (`miro-batch`, `miro-app`).
- `encryption`: AES-256-GCM + Argon2 protection for stored models/showcases (`miro-store`, `miro-viewer`, `miro-app`).
- `lan-share`: optional read-only LAN showcase server (`miro-viewer`, `miro-app`).
- `sdk-c`: optional C ABI `cdylib` wrapper for embedding (`miro-viewer`).
- `tryon`: optional webcam + offline hand-landmark try-on (`miro-app`).

## Runtime caches

All runtime caches (thumbnails, shader/pipeline cache, PMREM environment cache, render hash cache, decoded model cache) live under one app cache directory with per-cache limits and LRU eviction (default total budget: 5 GiB, user-adjustable).
