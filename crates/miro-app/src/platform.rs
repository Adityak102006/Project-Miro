//! Platform-specific integration isolated behind `cfg` gates.

use std::path::PathBuf;
use std::process::Command;

#[cfg(target_os = "windows")]
pub mod os {
    #[allow(dead_code)]
    pub const PLATFORM_NAME: &str = "windows";

    // Ask hybrid-graphics Windows laptops (NVIDIA Optimus / AMD PowerXpress)
    // to launch Miro on the discrete GPU by default.
    #[unsafe(no_mangle)]
    #[allow(non_upper_case_globals)]
    pub static NvOptimusEnablement: u32 = 1;

    #[unsafe(no_mangle)]
    #[allow(non_upper_case_globals)]
    pub static AmdPowerXpressRequestHighPerformance: u32 = 1;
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

/// Best-effort lookup of the OS reduced-motion preference without extra crates.
pub fn prefers_reduced_motion() -> bool {
    #[cfg(target_os = "linux")]
    {
        let cfg = std::env::var_os("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")));
        if let Some(base) = cfg {
            for rel in ["gtk-3.0/settings.ini", "gtk-4.0/settings.ini"] {
                if let Ok(text) = std::fs::read_to_string(base.join(rel)) {
                    for line in text.lines() {
                        let clean = line.trim().to_ascii_lowercase().replace(' ', "");
                        if clean == "gtk-enable-animations=0"
                            || clean == "gtk-enable-animations=false"
                        {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

/// Open a native file-selection dialog if a system tool or XDG portal is available.
pub fn pick_open_file(title: &str) -> Option<PathBuf> {
    #[cfg(target_os = "linux")]
    {
        if let Some(p) = run_picker("zenity", &["--file-selection", "--title", title]) {
            return Some(p);
        }
        if let Some(p) = run_picker("kdialog", &["--getopenfilename", ".", "--title", title]) {
            return Some(p);
        }
        pick_via_xdg_portal(title, false, None)
    }
    #[cfg(target_os = "windows")]
    {
        let script = format!(
            "Add-Type -AssemblyName System.Windows.Forms; $d = New-Object System.Windows.Forms.OpenFileDialog; $d.Title = '{title}'; if ($d.ShowDialog() -eq 'OK') {{ $d.FileName }}"
        );
        run_picker("powershell", &["-NoProfile", "-Command", &script])
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        let _ = title;
        None
    }
}

/// Open a native save-file dialog if a system tool or XDG portal is available.
pub fn pick_save_file(title: &str, default_name: &str) -> Option<PathBuf> {
    #[cfg(target_os = "linux")]
    {
        if let Some(p) = run_picker(
            "zenity",
            &[
                "--file-selection",
                "--save",
                "--confirm-overwrite",
                "--filename",
                default_name,
                "--title",
                title,
            ],
        ) {
            return Some(p);
        }
        if let Some(p) =
            run_picker("kdialog", &["--getsavefilename", default_name, "--title", title])
        {
            return Some(p);
        }
        pick_via_xdg_portal(title, true, Some(default_name))
    }
    #[cfg(target_os = "windows")]
    {
        let script = format!(
            "Add-Type -AssemblyName System.Windows.Forms; $d = New-Object System.Windows.Forms.SaveFileDialog; $d.Title = '{title}'; $d.FileName = '{default_name}'; if ($d.ShowDialog() -eq 'OK') {{ $d.FileName }}"
        );
        run_picker("powershell", &["-NoProfile", "-Command", &script])
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        let _ = (title, default_name);
        None
    }
}

/// Spawn `pick_open_file` on a background thread so the UI/Wayland event loop never blocks.
pub fn spawn_open_file_picker(
    title: impl Into<String>,
) -> std::sync::mpsc::Receiver<Option<PathBuf>> {
    let title = title.into();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(pick_open_file(&title));
    });
    rx
}

/// Spawn `pick_save_file` on a background thread so the UI/Wayland event loop never blocks.
pub fn spawn_save_file_picker(
    title: impl Into<String>,
    default_name: impl Into<String>,
) -> std::sync::mpsc::Receiver<Option<PathBuf>> {
    let title = title.into();
    let default_name = default_name.into();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(pick_save_file(&title, &default_name));
    });
    rx
}

/// Call `org.freedesktop.portal.FileChooser` over a single persistent D-Bus connection
/// via `python3` + PyGObject (`Gio`). Subscribing and calling on the same connection is
/// required because the portal emits `Request.Response` only to the caller's unique name.
#[cfg(target_os = "linux")]
fn pick_via_xdg_portal(title: &str, save: bool, default_name: Option<&str>) -> Option<PathBuf> {
    let mode = if save { "save" } else { "open" };
    let default_val = default_name.unwrap_or("");
    const SCRIPT: &str = r#"
import sys
from urllib.parse import unquote, urlparse
from gi.repository import Gio, GLib

mode, title, default_name = sys.argv[1], sys.argv[2], sys.argv[3]
bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
sender = bus.get_unique_name()[1:].replace(".", "_")
token = "miro_" + str(GLib.get_monotonic_time() & 0xFFFFFFFF)
expected = f"/org/freedesktop/portal/desktop/request/{sender}/{token}"
loop = GLib.MainLoop()
result = [None]

def on_response(_conn, _sender, _path, _iface, _signal, params, _user):
    code, details = params.unpack()
    if code == 0:
        uris = details.get("uris") or []
        if uris:
            u = urlparse(uris[0])
            if u.scheme == "file":
                result[0] = unquote(u.path)
    loop.quit()

sub_id = bus.signal_subscribe(
    "org.freedesktop.portal.Desktop",
    "org.freedesktop.portal.Request",
    "Response",
    expected,
    None,
    Gio.DBusSignalFlags.NONE,
    on_response,
    None,
)
opts = {"handle_token": GLib.Variant("s", token)}
if mode == "save" and default_name:
    opts["current_name"] = GLib.Variant("s", default_name)
method = "SaveFile" if mode == "save" else "OpenFile"
ret = bus.call_sync(
    "org.freedesktop.portal.Desktop",
    "/org/freedesktop/portal/desktop",
    "org.freedesktop.portal.FileChooser",
    method,
    GLib.Variant("(ssa{sv})", ("", title, opts)),
    None,
    Gio.DBusCallFlags.NONE,
    -1,
    None,
)
handle = ret.unpack()[0]
if handle != expected:
    bus.signal_unsubscribe(sub_id)
    sub_id = bus.signal_subscribe(
        "org.freedesktop.portal.Desktop",
        "org.freedesktop.portal.Request",
        "Response",
        handle,
        None,
        Gio.DBusSignalFlags.NONE,
        on_response,
        None,
    )
loop.run()
bus.signal_unsubscribe(sub_id)
if result[0]:
    print(result[0])
"#;
    let out = Command::new("python3")
        .args(["-c", SCRIPT, mode, title, default_val])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
    (!text.is_empty()).then(|| PathBuf::from(text))
}

#[cfg(test)]
fn parse_portal_response_uri(line: &str) -> Option<PathBuf> {
    if line.contains("(uint32 1,") || line.contains("(uint32 2,") {
        return None;
    }
    let start = line.find("file://")?;
    let rest = &line[start + "file://".len()..];
    let end = rest.find(['\'', '"', ']', ')', ',']).unwrap_or(rest.len());
    let decoded = percent_decode(&rest[..end]);
    (!decoded.is_empty()).then(|| PathBuf::from(decoded))
}

#[cfg(test)]
fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                out.push((hi << 4) | lo);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[cfg(test)]
fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn run_picker(bin: &str, args: &[&str]) -> Option<PathBuf> {
    let out = Command::new(bin).args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
    (!text.is_empty()).then(|| PathBuf::from(text))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_xdg_portal_file_uri_and_cancel() {
        let ok = "/org/freedesktop/portal/desktop/request/1_2/miro_1: org.freedesktop.portal.Request.Response (uint32 0, {'uris': <['file:///home/user/My%20Ring.glb']>})";
        assert_eq!(
            parse_portal_response_uri(ok),
            Some(PathBuf::from("/home/user/My Ring.glb"))
        );
        let cancel = "/org/freedesktop/portal/desktop/request/1_2/miro_1: org.freedesktop.portal.Request.Response (uint32 1, @a{sv} {})";
        assert_eq!(parse_portal_response_uri(cancel), None);
    }
}
