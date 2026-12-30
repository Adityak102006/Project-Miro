# Engineering decisions

Every crate below was checked against crates.io metadata for maintenance, stable Rust compatibility, and permissive licensing before being added to `Cargo.toml`.

## Toolchain & workspace

| Decision | Choice | Why |
|---|---|---|
| Rust toolchain | `1.101.0` (`rust-toolchain.toml`, `profile = "minimal"`, `rustfmt`, `clippy`) | Latest stable release (Dec 2026); minimal profile keeps disk use small. |
| Edition | `2021` (`rust-version = "1.85"`) | Broad compatibility with ecosystem tooling (`cargo-machete`, `cargo-bloat`, etc.) while keeping workspace clean. |
| Shared target dir | `../miro-target` in `.cargo/config.toml` | Works cross-platform (Linux & Windows) and keeps worktrees/branches from duplicating multi-GB target directories. Override with `CARGO_TARGET_DIR=D:/cargo-targets/miro` on Windows if preferred. |
| Profiles | `dev` (`debug = "line-tables-only"`, `incremental = true`), `dev.package."*` (`opt-level = 2`, `debug = 0`), `release` (`lto = "thin"`, `codegen-units = 1`, `strip = "symbols"`, `panic = "abort"`), `release-fast` (no LTO, 16 CGUs) | Fast runtime for deps while keeping debug symbols small and daily release checks quick. |
| Linker | Linux: `-fuse-ld=lld` active in `.cargo/config.toml`; Windows: `rust-lld.exe` commented out until verified on Windows. | Faster incremental link times on Linux; Windows opt-in after verifying `rust-lld.exe` via `cargo xtask doctor`. |
| `xtask` deps | `std` only | Compiles in under a second with zero extra crates. |

## Core crates (active in Phase 1 Step 1)

| Crate | Version | License | Cost / notes |
|---|---|---|---|
| `anyhow` | `1.0` | MIT OR Apache-2.0 | Tiny; binary-level error context. |
| `bytemuck` | `1.25` | Zlib OR Apache-2.0 OR MIT | Tiny; zero-copy GPU vertex/uniform casting (pulled by `glam`'s `bytemuck` feature now, used directly starting Step 2). |
| `clap` | `4.6` | MIT OR Apache-2.0 | Small/moderate; `miro-cli` only, default features disabled. |
| `glam` | `0.34` | MIT OR Apache-2.0 | Fast to compile; SIMD-friendly linear algebra with `serde` + `bytemuck`. |
| `serde` | `1.0` | MIT OR Apache-2.0 | Standard serialization across configs/presets. |
| `serde_json` | `1.0` | MIT OR Apache-2.0 | Dev-dep in `miro-core` for Step 1; used for JSON configs/sidecars later. |
| `thiserror` | `2.0` | MIT OR Apache-2.0 | Tiny; typed library errors. |
| `tracing` | `0.1` | MIT | Tiny; structured logging. |
| `tracing-subscriber` | `0.3` | MIT | Moderate; `miro-app` only, minimal features (`std`, `fmt`, `env-filter`). |

## Planned crates (pinned in `[workspace.dependencies]`, wired in later steps)

| Crate | Version | License / status | Notes & alternatives |
|---|---|---|---|
| `egui` / `egui-wgpu` / `egui-winit` | `0.38` | MIT OR Apache-2.0 | Light native immediate-mode UI; no browser/game engine. |
| `wgpu` | `30.0` | MIT OR Apache-2.0 | **Pinned to `30.x` (not `31.x`)** because `egui-wgpu 0.38.1` requires `wgpu ^30.0`. |
| `winit` | `0.30` | Apache-2.0 | Matches `egui-winit 0.38`. |
| `crossbeam-channel` | `0.5` | MIT OR Apache-2.0 | Bounded channels for worker/batch pipelines. |
| `rayon` | `1.12` | MIT OR Apache-2.0 | Parallel image encoding / mesh processing. |
| `toml` | `1.2` | MIT OR Apache-2.0 | User settings & preset files. |
| `rusqlite` | `0.44` | MIT | Bundled SQLite for library & batch queue persistence. |
| `image` | `0.25` | MIT OR Apache-2.0 | PNG/JPEG/WebP/HDR (`zune-jpeg` backend, fast decoding). Default features disabled. |
| `gltf` | `1.4` | MIT OR Apache-2.0 | glTF/GLB loader. |
| `tobj` | `4.0` | MIT | OBJ+MTL loader. |
| `stl_io` | `0.11` | MIT | Binary/ASCII STL loader/writer. |
| `ply-rs` | *(replaced)* | — | Replaced by a small pure-Rust ASCII + binary little-endian PLY loader in `miro-io/src/ply.rs` to avoid the unmaintained `ply-rs 0.1` crate. |
| `zip` | `9.9` | MIT | Library backup/restore archive (`deflate` only; `9.x` avoids yanked pre-9 security advisories). |
| `exr` | `1.74` | BSD-3-Clause | Behind optional `exr` feature. |
| `notify` | `9.0` | CC0-1.0 | CAD folder watcher (Phase 4). |
| `aes-gcm` / `argon2` | `0.11` / `0.6` | MIT OR Apache-2.0 | Audited RustCrypto crates behind optional `encryption` feature (Phase 3). |

### Evaluated and deferred (Phase 1 Step 3 / Phase 2+)

- **FBX**: `ufbx` (Rust bindings to the C library, MIT OR Unlicense) is actively maintained and much more reliable than `fbxcel` (older pure-Rust binary-only parser, MIT OR Apache-2.0). Defer adding until Step 3 and verify Windows/Linux build cost.
- **Rhino `.3dm`**: `cadmpeg-codec-rhino` exists on crates.io, otherwise McNeel's openNURBS C++ bindings are heavy to compile. Keep strictly behind the optional `threedm` feature (off by default).
- **Geometry booleans/triangulation** (`miro-geo`): evaluate `csgrs`, `lyon`, `earcutr`, and `parry3d` when Phase 2 starts; pick the lightest crate that handles profiles/engraving.
- **Video**: bundled `ffmpeg` sidecar executable behind the `video` feature instead of linking codec libraries.

## Phase 2 decisions

| Decision | Choice | Why |
|---|---|---|
| Ring/band geometry (`miro-geo`) | Pure Rust parametric profile sweeps, analytic prongs/bezels, and faceted gem builders (`glam` + `serde` only) | Zero heavy boolean/CSG crate bloat (`csgrs`/`parry3d`/`lyon`); keeps `miro-geo` fast to compile and test. Revisit if boolean cutouts become mandatory. |
| Band profile import (`miro-geo`) | Minimal pure-Rust SVG path (`M`/`L`/`H`/`V`/`Q`/`C`/`Z`) and ASCII DXF (`LWPOLYLINE`/`VERTEX`/`LINE`) parser | Covers standard jeweler cross-section curves with zero extra crates. |
| Band engraving (`miro-geo`) | Built-in 5×7 vector block relief mesh (`shortcut:` noted in `engraving.rs`) | Avoids adding `ttf-parser` until arbitrary TrueType font outline extrusion is requested. |
| Batch pipeline (`miro-batch`) | `std::thread` + bounded `std::sync::mpsc::sync_channel(3)` + dedicated headless `MiroRenderer` | Zero extra crates (`rayon`/`crossbeam` not yet in `Cargo.lock`), clean backpressure, per-job retry & isolation, SQLite persistence in `miro-store`. |
| Windows hybrid GPU | `NvOptimusEnablement` & `AmdPowerXpressRequestHighPerformance` exported in `platform.rs` (`#[cfg(target_os = "windows")]`) | Ensures discrete GPU is selected on hybrid-graphics laptops with zero Linux cost. |

## Deferred backlog (implement at the end)

- **Branding & fonts**: supply `assets/brand/` (`miro-logo-v3.svg`, `miro-icon-v3.svg`) and `assets/fonts/` (Inter / icon font), wire window icon/splash.
- **Engraving fonts**: replace built-in 5×7 block glyphs in `miro-geo/src/engraving.rs` with `ttf-parser` TrueType outline extrusion.
- **Optional heavy features** (all OFF by default): `threedm` (Rhino `.3dm` import), `video` (`ffmpeg` sidecar MP4/WebM), `pathtrace` (compute path tracer + denoiser), `exr`, `encryption`, `lan-share`, `sdk-c`, `tryon`.
- **Batch stress & extras**: 50-project sustained memory/VRAM benchmark, `rayon` parallel multi-encoder pool, watch-folder auto-render, PDF catalog/contact sheet, Windows toast + `SetThreadExecutionState`, live thumbnail preview in the Batch queue tab.
- **Polish & cleanup**: remove unused `#[cfg(test)]` `gdbus` URI parsing helpers in `crates/miro-app/src/platform.rs`, decide whether to keep `miro-geo/src/pricing.rs` / `assets/presets/stone_prices.json`, install `cargo-{machete,deny,bloat}` for full `xtask deps-check`, and manually verify Light theme contrast + `miro-viewer` showcase launch.
