//! Build hygiene, dependency auditing, and environment diagnostics for Miro.
//!
//! Zero external dependencies by design so `cargo xtask` builds quickly even
//! on a cold cache.

use std::env;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::{Duration, SystemTime};

const DEFAULT_MAX_GB: f64 = 12.0;
const DEFAULT_STALE_DAYS: u64 = 14;
const BYTES_PER_GB: f64 = 1024.0 * 1024.0 * 1024.0;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("cache-report") => cmd_cache_report(),
        Some("cache-trim") => cmd_cache_trim(&args[1..]),
        Some("deps-check") => cmd_deps_check(),
        Some("doctor") => cmd_doctor(),
        Some("-h") | Some("--help") | Some("help") | None => {
            print_usage();
            Ok(())
        }
        Some(other) => {
            print_usage();
            Err(format!("unknown command: {other}"))
        }
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn print_usage() {
    println!(
        "\
Usage: cargo xtask <command> [options]

Commands:
  cache-report                      Show sizes of target dir, Cargo caches, sccache, and Miro cache
  cache-trim [--max-gb N] [--days D] Trim stale build artifacts until target dir <= N GB (default 12 GB, 14 days)
  deps-check                        Run cargo-machete, cargo tree -d, cargo-deny, and cargo-bloat
  doctor                            Check toolchain pin, linker, target-dir, sccache, and free disk space"
    );
}

fn workspace_root() -> PathBuf {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| manifest_dir.to_path_buf())
}

fn resolve_target_dir(root: &Path) -> PathBuf {
    if let Ok(env_dir) = env::var("CARGO_TARGET_DIR") {
        let p = PathBuf::from(env_dir);
        return if p.is_absolute() { p } else { root.join(p) };
    }
    let config_path = root.join(".cargo/config.toml");
    if let Ok(contents) = fs::read_to_string(&config_path) {
        if let Some(dir) = parse_toml_string_value(&contents, "target-dir") {
            let p = PathBuf::from(dir);
            return if p.is_absolute() { p } else { root.join(p) };
        }
    }
    root.join("target")
}

fn cargo_home() -> Option<PathBuf> {
    if let Ok(home) = env::var("CARGO_HOME") {
        return Some(PathBuf::from(home));
    }
    user_home().map(|h| h.join(".cargo"))
}

fn user_home() -> Option<PathBuf> {
    env::var_os("HOME")
        .or_else(|| env::var_os("USERPROFILE"))
        .map(PathBuf::from)
}

fn sccache_dir() -> Option<PathBuf> {
    if let Ok(dir) = env::var("SCCACHE_DIR") {
        return Some(PathBuf::from(dir));
    }
    if cfg!(windows) {
        env::var_os("LOCALAPPDATA").map(|p| PathBuf::from(p).join("Mozilla/sccache"))
    } else if let Ok(xdg) = env::var("XDG_CACHE_HOME") {
        Some(PathBuf::from(xdg).join("sccache"))
    } else {
        user_home().map(|h| h.join(".cache/sccache"))
    }
}

fn miro_runtime_cache_dir() -> Option<PathBuf> {
    if cfg!(windows) {
        env::var_os("LOCALAPPDATA").map(|p| PathBuf::from(p).join("miro/cache"))
    } else if let Ok(xdg) = env::var("XDG_CACHE_HOME") {
        Some(PathBuf::from(xdg).join("miro"))
    } else {
        user_home().map(|h| h.join(".cache/miro"))
    }
}

fn parse_toml_string_value(contents: &str, key: &str) -> Option<String> {
    for raw in contents.lines() {
        let line = raw.split('#').next().unwrap_or("").trim();
        let Some((lhs, rhs)) = line.split_once('=') else {
            continue;
        };
        if lhs.trim() == key {
            let val = rhs.trim();
            if val.len() >= 2
                && ((val.starts_with('"') && val.ends_with('"'))
                    || (val.starts_with('\'') && val.ends_with('\'')))
            {
                return Some(val[1..val.len() - 1].to_string());
            }
        }
    }
    None
}

fn parse_pinned_channel(root: &Path) -> Option<String> {
    let content = fs::read_to_string(root.join("rust-toolchain.toml")).ok()?;
    parse_toml_string_value(&content, "channel")
}

fn cmd_cache_report() -> Result<(), String> {
    let root = workspace_root();
    let target_dir = resolve_target_dir(&root);

    println!("Miro cache report");
    println!("-----------------");
    print_dir_summary("target-dir", &target_dir);

    if target_dir.is_dir() {
        let mut entries = child_sizes(&target_dir);
        entries.sort_by_key(|a| std::cmp::Reverse(a.1));
        for (name, bytes) in entries.iter().take(10) {
            println!("  {:<28} {:>10}", name, format_bytes(*bytes));
        }
    }

    if let Some(cargo) = cargo_home() {
        print_dir_summary("cargo registry", &cargo.join("registry"));
        print_dir_summary("cargo git", &cargo.join("git"));
    } else {
        println!("{:<30} not found", "cargo home");
    }

    if let Some(dir) = sccache_dir() {
        print_dir_summary("sccache", &dir);
    }

    if let Some(dir) = miro_runtime_cache_dir() {
        print_dir_summary("miro runtime cache", &dir);
    }

    Ok(())
}

fn print_dir_summary(label: &str, path: &Path) {
    if !path.exists() {
        println!("{:<30} {:>10}  (absent)", label, "0 B");
        return;
    }
    let size = dir_size(path);
    println!("{:<30} {:>10}  ({})", label, format_bytes(size), path.display());
}

fn child_sizes(dir: &Path) -> Vec<(String, u64)> {
    let Ok(read_dir) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in read_dir.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        let bytes = if path.is_dir() {
            dir_size(&path)
        } else {
            fs::metadata(&path).map(|m| m.len()).unwrap_or(0)
        };
        out.push((name, bytes));
    }
    out
}

fn dir_size(path: &Path) -> u64 {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return 0;
    };
    if meta.file_type().is_symlink() {
        return 0;
    }
    if meta.is_file() {
        return meta.len();
    }
    let Ok(entries) = fs::read_dir(path) else {
        return 0;
    };
    let mut total = 0u64;
    for entry in entries.flatten() {
        total = total.saturating_add(dir_size(&entry.path()));
    }
    total
}

fn format_bytes(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = KB * 1024.0;
    let b = bytes as f64;
    if b >= BYTES_PER_GB {
        format!("{:.2} GiB", b / BYTES_PER_GB)
    } else if b >= MB {
        format!("{:.1} MiB", b / MB)
    } else if b >= KB {
        format!("{:.1} KiB", b / KB)
    } else {
        format!("{bytes} B")
    }
}

fn parse_trim_args(args: &[String]) -> Result<(f64, u64), String> {
    let mut max_gb = DEFAULT_MAX_GB;
    let mut days = DEFAULT_STALE_DAYS;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--max-gb" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value for --max-gb".to_string())?;
                max_gb = val
                    .parse::<f64>()
                    .ok()
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .ok_or_else(|| format!("invalid --max-gb value: {val}"))?;
                i += 2;
            }
            "--days" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value for --days".to_string())?;
                days = val
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --days value: {val}"))?;
                i += 2;
            }
            other => return Err(format!("unknown option for cache-trim: {other}")),
        }
    }
    Ok((max_gb, days))
}

fn cmd_cache_trim(args: &[String]) -> Result<(), String> {
    let (max_gb, days) = parse_trim_args(args)?;
    let max_bytes = (max_gb * BYTES_PER_GB) as u64;
    let root = workspace_root();
    let target_dir = resolve_target_dir(&root);

    if !target_dir.is_dir() {
        println!(
            "target-dir {} does not exist; nothing to trim.",
            target_dir.display()
        );
        return Ok(());
    }

    let before = dir_size(&target_dir);
    println!(
        "target-dir {} is {} (limit: {:.2} GiB, stale after {} days)",
        target_dir.display(),
        format_bytes(before),
        max_gb,
        days
    );

    if has_cargo_subcommand("sweep") {
        println!("Running cargo-sweep...");
        let _ = run_passthrough("cargo", &["sweep", "--time", &days.to_string()]);
        if let Some(channel) = parse_pinned_channel(&root) {
            let _ = run_passthrough("cargo", &["sweep", "--toolchains", &channel]);
        }
    } else {
        println!(
            "note: cargo-sweep not installed (install with `cargo install cargo-sweep`); using built-in trimmer."
        );
    }

    let cutoff = SystemTime::now()
        .checked_sub(Duration::from_secs(days.saturating_mul(86_400)))
        .unwrap_or(SystemTime::UNIX_EPOCH);

    let mut current = dir_size(&target_dir);
    let mut removed_count = 0usize;

    // Step 1: prune stale incremental session directories across profiles.
    for (path, mtime, bytes) in collect_incremental_sessions(&target_dir) {
        if (mtime < cutoff || current > max_bytes) && remove_dir_quiet(&path) {
            current = current.saturating_sub(bytes);
            removed_count += 1;
        }
    }

    // Step 2: if still over the cap, remove oldest artifact subdirs inside deps/build/.fingerprint.
    if current > max_bytes {
        let mut candidates = collect_profile_artifact_dirs(&target_dir);
        candidates.sort_by_key(|(_, mtime, _)| *mtime);
        for (path, _, bytes) in candidates {
            if current <= max_bytes {
                break;
            }
            if remove_dir_quiet(&path) {
                current = current.saturating_sub(bytes);
                removed_count += 1;
            }
        }
    }

    let after = dir_size(&target_dir);
    println!(
        "Trimmed {removed_count} directories: {} -> {} (freed {}).",
        format_bytes(before),
        format_bytes(after),
        format_bytes(before.saturating_sub(after))
    );
    if after > max_bytes {
        println!(
            "warning: target-dir is still above {:.2} GiB; inspect largest entries with `cargo xtask cache-report`.",
            max_gb
        );
    }
    Ok(())
}

fn collect_incremental_sessions(target_dir: &Path) -> Vec<(PathBuf, SystemTime, u64)> {
    let mut out = Vec::new();
    let Ok(profiles) = fs::read_dir(target_dir) else {
        return out;
    };
    for profile in profiles.flatten() {
        let inc = profile.path().join("incremental");
        let Ok(crates) = fs::read_dir(inc) else {
            continue;
        };
        for crate_dir in crates.flatten() {
            let Ok(sessions) = fs::read_dir(crate_dir.path()) else {
                continue;
            };
            for session in sessions.flatten() {
                let p = session.path();
                if p.is_dir() {
                    let mtime = modified_time(&p);
                    out.push((p.clone(), mtime, dir_size(&p)));
                }
            }
        }
    }
    out.sort_by_key(|(_, mtime, _)| *mtime);
    out
}

fn collect_profile_artifact_dirs(target_dir: &Path) -> Vec<(PathBuf, SystemTime, u64)> {
    let mut out = Vec::new();
    let Ok(profiles) = fs::read_dir(target_dir) else {
        return out;
    };
    for profile in profiles.flatten() {
        let profile_path = profile.path();
        if !profile_path.is_dir() {
            continue;
        }
        for sub in ["build", ".fingerprint"] {
            let sub_path = profile_path.join(sub);
            let Ok(entries) = fs::read_dir(sub_path) else {
                continue;
            };
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    out.push((p.clone(), modified_time(&p), dir_size(&p)));
                }
            }
        }
    }
    out
}

fn modified_time(path: &Path) -> SystemTime {
    fs::metadata(path)
        .and_then(|m| m.modified())
        .unwrap_or(SystemTime::UNIX_EPOCH)
}

fn remove_dir_quiet(path: &Path) -> bool {
    fs::remove_dir_all(path).is_ok()
}

fn cmd_deps_check() -> Result<(), String> {
    let mut missing = Vec::new();

    println!("== cargo tree -d ==");
    let _ = run_passthrough("cargo", &["tree", "-d", "--workspace"]);

    println!("\n== cargo machete ==");
    if has_cargo_subcommand("machete") {
        let _ = run_passthrough("cargo", &["machete"]);
    } else if has_cargo_subcommand("udeps") {
        let _ = run_passthrough("cargo", &["udeps", "--workspace", "--all-targets"]);
    } else {
        println!("missing: install with `cargo install cargo-machete` (or `cargo-udeps`).");
        missing.push("cargo-machete");
    }

    println!("\n== cargo deny check ==");
    if has_cargo_subcommand("deny") {
        let _ = run_passthrough("cargo", &["deny", "check"]);
    } else {
        println!("missing: install with `cargo install cargo-deny`.");
        missing.push("cargo-deny");
    }

    println!("\n== cargo bloat ==");
    if has_cargo_subcommand("bloat") {
        let _ = run_passthrough("cargo", &["bloat", "--release", "-p", "miro-app", "-n", "20"]);
    } else {
        println!("missing: install with `cargo install cargo-bloat`.");
        missing.push("cargo-bloat");
    }

    if !missing.is_empty() {
        println!(
            "\nnote: {} optional check(s) skipped ({}).",
            missing.len(),
            missing.join(", ")
        );
    }
    Ok(())
}

fn cmd_doctor() -> Result<(), String> {
    let root = workspace_root();
    let mut issues = 0usize;

    println!("Miro environment doctor");
    println!("-----------------------");

    // 1. Toolchain pin
    let pinned = parse_pinned_channel(&root);
    match (&pinned, command_stdout("rustc", &["--version"])) {
        (Some(pin), Some(ver)) => {
            let ok = ver.contains(pin.as_str());
            println!(
                "toolchain  : {} (pinned: {}, active: {})",
                if ok { "ok" } else { "mismatch" },
                pin,
                ver.trim()
            );
            if !ok {
                println!("  fix: run `rustup toolchain install {pin}`");
                issues += 1;
            }
        }
        (Some(pin), None) => {
            println!("toolchain  : missing rustc (pinned: {pin})");
            println!("  fix: install rustup and run `rustup toolchain install {pin}`");
            issues += 1;
        }
        (None, Some(ver)) => {
            println!("toolchain  : warning (no rust-toolchain.toml channel; active: {})", ver.trim());
        }
        (None, None) => {
            println!("toolchain  : missing rustc and rust-toolchain.toml");
            issues += 1;
        }
    }

    // 2. Linker
    let linkers = if cfg!(windows) {
        ["rust-lld.exe", "lld-link.exe", "link.exe"].as_slice()
    } else {
        ["rust-lld", "ld.lld", "mold", "cc"].as_slice()
    };
    let found_linker = linkers.iter().copied().find(|bin| command_in_path(bin));
    match found_linker {
        Some(bin) => println!("linker     : ok ({bin})"),
        None => {
            println!("linker     : none found from {linkers:?}");
            println!("  fix: install lld (Windows: VS Build Tools + LLVM; Linux: lld package)");
            issues += 1;
        }
    }

    // 3. Target dir
    let target_dir = resolve_target_dir(&root);
    let root_canon = fs::canonicalize(&root).unwrap_or_else(|_| root.clone());
    let target_canon = fs::canonicalize(&target_dir).unwrap_or_else(|_| normalize_lexical(&target_dir));
    let inside_repo = target_canon.starts_with(&root_canon);
    println!(
        "target-dir : {} ({})",
        target_canon.display(),
        if inside_repo {
            "warning: inside repo"
        } else {
            "ok: outside repo"
        }
    );
    if inside_repo {
        println!("  fix: set `target-dir` in .cargo/config.toml or CARGO_TARGET_DIR outside the repo.");
        issues += 1;
    }

    // 4. Optional sccache
    match command_stdout("sccache", &["--version"]) {
        Some(ver) => println!("sccache    : optional, installed ({})", ver.trim()),
        None => println!("sccache    : optional, not installed"),
    }

    // 5. Free disk space (best-effort via `df -Pk` on Unix or `wmic`/PowerShell on Windows)
    let probe = if target_dir.exists() {
        target_dir.as_path()
    } else {
        root.as_path()
    };
    if let Some(free) = free_disk_bytes(probe) {
        let min_free = (15.0 * BYTES_PER_GB) as u64;
        println!(
            "disk free  : {} at {} ({})",
            format_bytes(free),
            probe.display(),
            if free >= min_free { "ok" } else { "low" }
        );
        if free < min_free {
            println!("  fix: run `cargo xtask cache-trim` or move target-dir to a larger drive.");
            issues += 1;
        }
    } else {
        println!("disk free  : unavailable");
    }

    println!(
        "\nSummary: {}",
        if issues == 0 {
            "environment ready.".to_string()
        } else {
            format!("{issues} issue(s) reported above.")
        }
    );
    Ok(())
}

fn normalize_lexical(path: &Path) -> PathBuf {
    use std::path::Component;
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    out.push(comp.as_os_str());
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn free_disk_bytes(path: &Path) -> Option<u64> {
    if cfg!(unix) {
        let out = Command::new("df")
            .args(["-Pk"])
            .arg(path)
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let text = String::from_utf8_lossy(&out.stdout);
        let line = text.lines().nth(1)?;
        let avail_kb: u64 = line.split_whitespace().nth(3)?.parse().ok()?;
        Some(avail_kb.saturating_mul(1024))
    } else {
        let s = path.to_string_lossy();
        let drive = s.chars().next()?;
        let script = format!("(Get-PSDrive -Name '{drive}').Free");
        let out = Command::new("powershell")
            .args(["-NoProfile", "-Command", &script])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        String::from_utf8_lossy(&out.stdout).trim().parse().ok()
    }
}

fn has_cargo_subcommand(sub: &str) -> bool {
    Command::new("cargo")
        .args([sub, "--version"])
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn command_in_path(bin: &str) -> bool {
    let Some(paths) = env::var_os("PATH") else {
        return false;
    };
    env::split_paths(&paths).any(|dir| dir.join(bin).is_file())
}

fn command_stdout(bin: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(bin).args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn run_passthrough(bin: &str, args: &[&str]) -> io::Result<()> {
    let status = Command::new(bin).args(args).status()?;
    if !status.success() {
        println!("({bin} exited with {status})");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_toml_strings_and_ignores_comments() {
        let sample = "# target-dir = \"bad\"\ntarget-dir = \"../miro-target\" # comment\n";
        assert_eq!(
            parse_toml_string_value(sample, "target-dir").as_deref(),
            Some("../miro-target")
        );
        assert_eq!(parse_toml_string_value(sample, "missing"), None);
    }

    #[test]
    fn parses_trim_flags() {
        let args = vec!["--max-gb".into(), "8.5".into(), "--days".into(), "7".into()];
        assert_eq!(parse_trim_args(&args).unwrap(), (8.5, 7));
        assert!(parse_trim_args(&["--max-gb".into(), "0".into()]).is_err());
        assert!(parse_trim_args(&["--unknown".into()]).is_err());
    }

    #[test]
    fn formats_bytes_human_readable() {
        assert_eq!(format_bytes(512), "512 B");
        assert_eq!(format_bytes(2048), "2.0 KiB");
        assert_eq!(format_bytes(5 * 1024 * 1024), "5.0 MiB");
        assert_eq!(format_bytes(2 * 1024 * 1024 * 1024), "2.00 GiB");
    }
}
