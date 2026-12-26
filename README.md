# Miro

Native desktop 3D jewelry showcase, configurator, and rendering studio written in Rust (`wgpu` + `winit` + `egui`). Fully offline—no browser, Electron, Tauri, JavaScript, or cloud calls for core features.

## Status

Phase 1 Step 1 (workspace layout, Cargo cache hygiene, `deny.toml`, `rust-toolchain.toml`, and `xtask` tooling) is scaffolded. Rendering, loaders, UI, configurators, and batch rendering follow in subsequent steps.

## Setup

1. Install Rust via `rustup`:
   ```bash
   rustup toolchain install 1.101.0 --profile minimal --component rustfmt clippy
   ```
2. Check environment, linker, target directory, and free disk space:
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
cargo build --profile release-fast -p miro-app
cargo build --profile release -p miro-app

# Hygiene and diagnostics
cargo xtask doctor
cargo xtask cache-report
cargo xtask cache-trim --max-gb 12 --days 14
cargo xtask deps-check
```

Optional features (all OFF by default): `threedm`, `tryon`, `video`, `pathtrace`, `exr`, `encryption`, `lan-share`, `sdk-c`.

Example:
```bash
cargo build -p miro-app --features "exr,pathtrace"
```

## Build hygiene

- `.cargo/config.toml` sets a single shared `target-dir = "../miro-target"` outside the repository so branches/worktrees do not duplicate artifacts. Override with `CARGO_TARGET_DIR` (for example `D:/cargo-targets/miro` on Windows).
- Optional `sccache`: set `RUSTC_WRAPPER=sccache` and `SCCACHE_CACHE_SIZE=10G`.

## Docs

- [Architecture](docs/architecture.md)
- [Engineering decisions](docs/decisions.md)
- [Asset licenses](assets/LICENSES.md)
