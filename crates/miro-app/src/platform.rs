//! Platform-specific integration isolated behind `cfg` gates.

#[cfg(target_os = "windows")]
pub mod os {
    #[allow(dead_code)]
    pub const PLATFORM_NAME: &str = "windows";
}

#[cfg(target_os = "linux")]
pub mod os {
    #[allow(dead_code)]
    pub const PLATFORM_NAME: &str = "linux";
}

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
pub mod os {
    #[allow(dead_code)]
    pub const PLATFORM_NAME: &str = "other";
}

/// Best-effort lookup of the OS reduced-motion preference.
/// Returns `false` until wired to the native OS APIs in Phase 1 Step 2.
pub fn prefers_reduced_motion() -> bool {
    false
}
