# Miro

Native desktop 3D jewelry showcase, configurator, and batch rendering studio written in Rust (`wgpu` + `winit` + `egui`). Offline-first: no browser engine, Electron, Tauri, JavaScript frontend, or cloud calls for core features.

## Status

Phase 1 (core viewer, import/export, materials, library, annotations, standalone `miro-viewer`) and Phase 2 (parametric ring & wedding band configurators, engraving, STL/CSV production export, multi-stage headless batch renderer + `miro-cli`) are implemented and pushed. Phase 3 (branding overlays, C SDK, encryption, asset pack) and Phase 4 (try-on, CAD watcher, installer) are next.

## Features

### Viewer & Rendering (`miro-render`)
- Linear-HDR `Rgba16Float` rendering pipeline with progressive Halton sub-pixel accumulation
- `256 px`, 7-mip procedural studio HDRI cubemaps (`Softbox`, `Jewelry store`, `Outdoor`, `Dark luxury`) with disk caching plus external `.hdr` loading
- Physically motivated PBR metals (3-point studio rig, height-correlated Smith GGX, energy compensation, polished/matte/brushed/hammered finishes)
- Faceted gemstone shader (5-band spectral dispersion, 3 internal TIR bounces, Beer–Lambert absorption, low-quality fallback)
- `2048×2048` directional shadow map with dual-radius 12-tap PCF soft shadows
- Depth-based screen-space ambient occlusion (SSAO) from a non-MSAA depth prepass
- 2-layer 5×5 Gaussian HDR bloom, ACES Filmic tone mapping, and gradient dithering before sRGB output
- Quality tiers (`Low`, `Medium`, `High`, `Ultra`), MSAA (`1×` on Low/Medium, `4×` on High/Ultra), orbit/pan/zoom/turntable, and tiled headless exports up to 8K

### Import, Export & Showcase (`miro-io`, `miro-viewer`)
- Import `.glb`/`.gltf`, `.obj` (+ material role hints), `.stl` (Z-up → Y-up conversion), and `.ply` (ASCII, binary LE/BE) on a cancellable worker thread
- Auto-centering, grounding, non-mm auto-scaling, normal synthesis, safe vertex welding (skipped for faceted gems), tangent computation, and mesh role detection (`Metal`/`Gem`/`Other`)
- Built-in folder/file browser in `Ctrl+O` plus native OS file pickers (XDG Desktop Portal via PyGObject on Linux, PowerShell dialogs on Windows, `zenity`/`kdialog` if installed) — all non-blocking on background threads
- Export PNG/JPEG/WebP stills (up to 8K, transparent PNG), 360° PNG turntable sequences, GLB (preserving UVs + `KHR_materials_ior`/`transmission` for gems), binary STL, and stone-list CSV
- Offline showcase folder export bundling `model.glb`, `config.json`, and standalone `miro-viewer` binary (`winit` + `wgpu`, no `egui`)

### Material Configurator & Annotations (`miro-core`, `miro-app`)
- Data-driven metal & gem presets loaded from `assets/presets/materials.json` with custom color picker, finish, roughness, IOR, and dispersion controls
- Ray-cast click-to-select in the viewport with cyan rim highlight, named variants with animated transitions, versioned JSON config save/load, and undo/redo (including mesh roles)
- 3D pinned comment markers projected over the viewport with click-to-fly camera poses, edit/delete, author/timestamps, per-model SQLite storage, and JSON export/import
- Measurements: bounding dimensions (mm), estimated metal mass (g), gem weight (ct), and ring-size estimator (`US`/`UK`/`EU`/`IN`)

### Local Library & Storage (`miro-store`)
- SQLite model library with 2-column thumbnail grid, search, favorites filter, tags, dates, rename, duplicate, delete, and right-click context menu
- Full `.zip` backup/restore bundling metadata, thumbnails, and referenced model files
- TOML settings persistence (theme, quality, stats overlay, panel visibility, UI scale, author name, bounded LRU runtime cache budget)

### Ring & Wedding Band Configurators (`miro-geo`)
- Parametric **Ring** builder: `Round`, `Flat`, `Comfort fit`, and `Knife edge` shanks; `US`/`UK`/`EU`/`IN` sizes; `Solitaire`, `Halo`, `Three-stone`, and `Bezel` heads; 6 stone cuts (`Round`, `Oval`, `Emerald`, `Princess`, `Pear`, `Cushion`); prong/bezel settings
- Parametric **Wedding band** builder: edge styles (`Square`, `Beveled`, `Rounded`, `Milgrain`), finishes, optional inlay groove + second metal mesh, custom SVG/DXF 2D profile import, and inside/outside engraving relief
- Production export to STL and stone-list CSV

### Batch Renderer (`miro-batch`, `miro-cli`)
- 4-stage bounded-channel pipeline (`load -> headless wgpu render -> encode -> write + JSON sidecar`) running off the UI thread
- Priority + `(env, resolution)` scheduler ordering, FNV-1a hash-based smart skip, per-job error isolation with 1 lower-quality retry, pause/resume/cancel, overnight mode, dry-run estimator, 5 auto-framed camera angles, and naming template tokens
- SQLite queue persistence (`batch_jobs`) for resuming unfinished jobs across restarts
- Headless CLI: `miro-cli render --queue batch.json --out ./renders [--dry-run] [--no-skip]`
- Windows hybrid-graphics discrete GPU export symbols (`NvOptimusEnablement`, `AmdPowerXpressRequestHighPerformance`)

### UI & Keyboard Shortcuts
- Dark and light themes from one token file (`crates/miro-app/src/ui/theme.rs`), neutral grays + warm gold accent (`#E2B15A`), cyan reserved for 3D selection/gizmo
- `Ctrl+O` import · `R` turntable · `F` focus · `S` quick screenshot · `Ctrl+Z`/`Ctrl+Y` undo/redo · `Esc` deselect / close dialogs
- `miro-viewer`: `R` turntable · `F`/`Esc` focus · `E` cycle studio preset · `V` cycle variants

## Supported formats

| Format | Import | Export | Notes |
|---|---|---|---|
| `.glb` / `.gltf` | Yes | Yes (`.glb`) | Preserves node transforms, UVs, and gem IOR/transmission metadata |
| `.obj` (+ `.mtl`) | Yes | — | Uses material names for gem/metal role detection |
| `.stl` | Yes | Yes | Z-up converted to Y-up on import |
| `.ply` | Yes | — | ASCII, binary little-endian, and binary big-endian |
| `.hdr` | Yes (IBL) | — | Equirectangular environment maps |
| `.svg` / `.dxf` | Yes (band profile) | — | 2D cross-section curves for wedding bands |
| `.3dm` / `.fbx` | Planned / optional | — | `.3dm` is behind `threedm` (not enabled yet); `.fbx` deferred |

## Setup

1. Install Rust via `rustup`:
   ```bash
   rustup toolchain install 1.101.0 --profile minimal --component rustfmt clippy
   ```
2. Verify toolchain, linker, target directory, and free disk space:
   ```bash
   cargo xtask doctor
   ```
3. Optional audit/trim tools used by `xtask`:
   ```bash
   cargo install cargo-sweep cargo-machete cargo-deny cargo-bloat
   ```

## Common commands

```bash
cargo check --workspace --no-default-features
cargo test --workspace --no-default-features
cargo clippy --workspace --no-default-features --all-targets
cargo run -p miro-app
cargo run -p miro-app -- --render-check preview.png
cargo run -p miro-cli -- render --queue batch.json --out ./renders --dry-run
cargo build --profile release-fast -p miro-app
cargo build --profile release -p miro-app

# Hygiene and diagnostics
cargo xtask doctor
cargo xtask cache-report
cargo xtask cache-trim --max-gb 12 --days 14
cargo xtask deps-check
```

## Optional Cargo features (all OFF by default)

`threedm`, `tryon`, `video`, `pathtrace`, `exr`, `encryption`, `lan-share`, `sdk-c`

Example:
```bash
cargo build -p miro-app --features "exr,pathtrace"
```

## Known limitations & deferred items

- Optional features listed above are declared as Cargo flags but not yet implemented (including `.3dm` import, `ffmpeg` MP4/WebM assembly, and compute path tracing).
- Band engraving currently uses built-in 5×7 vector block glyphs; `ttf-parser` TrueType outline extrusion is tracked for later.
- Brand SVGs (`assets/brand/`) and custom UI/icon font TTFs (`assets/fonts/`) are not bundled yet.
- See the deferred backlog in [docs/decisions.md](docs/decisions.md) for remaining polish/stress-test items.

## Build hygiene

- `.cargo/config.toml` sets a shared `target-dir = "../miro-target"` outside the repository so branches/worktrees do not duplicate build artifacts. Override with `CARGO_TARGET_DIR` (for example `D:/cargo-targets/miro` on Windows).
- Optional `sccache`: set `RUSTC_WRAPPER=sccache` and `SCCACHE_CACHE_SIZE=10G`.

## Docs

- [Architecture](docs/architecture.md)
- [Engineering decisions & deferred backlog](docs/decisions.md)
- [Asset licenses](assets/LICENSES.md)
