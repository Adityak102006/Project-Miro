# Shortcuts for Miro development. Run `just <recipe>`.

default:
    @just --list

doctor:
    cargo xtask doctor

cache-report:
    cargo xtask cache-report

cache-trim max_gb="12":
    cargo xtask cache-trim --max-gb {{max_gb}}

deps-check:
    cargo xtask deps-check

check:
    cargo check --workspace --no-default-features

test:
    cargo test --workspace --no-default-features

clippy:
    cargo clippy --workspace --no-default-features --all-targets

run:
    cargo run -p miro-app

release-fast:
    cargo build --profile release-fast -p miro-app

release:
    cargo build --profile release -p miro-app
