//! Multi-stage bounded-channel batch rendering pipeline, scheduler, hash-skip,
//! dry-run estimator, and per-job JSON sidecars.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::sync_channel;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use miro_core::{
    CameraState, MeshRole, QualityLevel, Scene, StudioPreset, find_default_preset,
};
use miro_geo::build_sample_solitaire_ring;
use miro_io::load_model_sync;
use miro_render::{EnvironmentSettings, MiroRenderer};
use serde::{Deserialize, Serialize};
use thiserror::Error;

const DEFAULT_IN_FLIGHT_CAP: usize = 3;

#[derive(Debug, Error)]
pub enum BatchError {
    #[error("renderer initialization failed: {0}")]
    Renderer(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("batch error: {0}")]
    Message(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Priority {
    Low = 0,
    #[default]
    Normal = 1,
    High = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum CameraAngle {
    Front,
    #[default]
    ThreeQuarter,
    Top,
    Side,
    Macro,
}

impl CameraAngle {
    pub const ALL: [Self; 5] = [
        Self::Front,
        Self::ThreeQuarter,
        Self::Top,
        Self::Side,
        Self::Macro,
    ];

    pub fn slug(self) -> &'static str {
        match self {
            Self::Front => "front",
            Self::ThreeQuarter => "3quarter",
            Self::Top => "top",
            Self::Side => "side",
            Self::Macro => "macro",
        }
    }

    pub fn apply(self, cam: &mut CameraState, scene: &Scene) {
        cam.focus_bounds(scene.bounds_mm, true);
        match self {
            Self::Front => {
                cam.goal_yaw = 0.0;
                cam.goal_pitch = 0.14;
            }
            Self::ThreeQuarter => {
                cam.goal_yaw = 0.62;
                cam.goal_pitch = 0.36;
            }
            Self::Top => {
                cam.goal_yaw = 0.0;
                cam.goal_pitch = 1.38;
            }
            Self::Side => {
                cam.goal_yaw = std::f32::consts::FRAC_PI_2;
                cam.goal_pitch = 0.12;
            }
            Self::Macro => {
                cam.goal_yaw = 0.50;
                cam.goal_pitch = 0.30;
                cam.goal_distance = (cam.goal_distance * 0.58).max(12.0);
            }
        }
        cam.snap_to_goal();
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum BatchFormat {
    #[default]
    Png,
    Jpeg,
    Webp,
}

impl BatchFormat {
    pub fn ext(self) -> &'static str {
        match self {
            Self::Png => "png",
            Self::Jpeg => "jpg",
            Self::Webp => "webp",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BatchJob {
    pub id: String,
    pub project_name: String,
    /// Optional source file path. `None` uses the built-in sample solitaire ring.
    pub model_path: Option<PathBuf>,
    pub variant_name: String,
    pub metal_preset_id: String,
    pub gem_preset_id: String,
    pub angle: CameraAngle,
    pub width: u32,
    pub height: u32,
    pub format: BatchFormat,
    pub transparent_bg: bool,
    pub env_preset: StudioPreset,
    pub quality: QualityLevel,
    pub samples: u32,
    pub priority: Priority,
    pub naming_template: String,
}

impl Default for BatchJob {
    fn default() -> Self {
        Self {
            id: "job_0".into(),
            project_name: "sample_ring".into(),
            model_path: None,
            variant_name: "yellow_gold_diamond".into(),
            metal_preset_id: "yellow_gold_18k".into(),
            gem_preset_id: "diamond".into(),
            angle: CameraAngle::ThreeQuarter,
            width: 1280,
            height: 720,
            format: BatchFormat::Png,
            transparent_bg: false,
            env_preset: StudioPreset::Softbox,
            quality: QualityLevel::High,
            samples: 8,
            priority: Priority::Normal,
            naming_template: "{project}/{variant}_{angle}_{resolution}".into(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JobState {
    Waiting,
    Loading,
    Rendering,
    Encoding,
    Done,
    Skipped,
    Failed(String),
    Cancelled,
}

impl JobState {
    pub fn as_db_str(&self) -> &'static str {
        match self {
            Self::Waiting => "waiting",
            Self::Loading => "loading",
            Self::Rendering => "rendering",
            Self::Encoding => "encoding",
            Self::Done => "done",
            Self::Skipped => "skipped",
            Self::Failed(_) => "failed",
            Self::Cancelled => "cancelled",
        }
    }

    pub fn display_text(&self) -> String {
        match self {
            Self::Failed(reason) => format!("failed: {reason}"),
            other => other.as_db_str().to_string(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct BatchEvent {
    pub job_id: String,
    pub state: JobState,
    pub progress: f32,
    pub output_path: Option<PathBuf>,
    pub render_ms: u64,
}

#[derive(Debug, Clone, Default)]
pub struct BatchSummary {
    pub completed: usize,
    pub skipped: usize,
    pub failed: usize,
    pub cancelled: usize,
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone)]
pub struct BatchEstimate {
    pub job_count: usize,
    pub estimated_seconds: f32,
    pub estimated_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RenderSidecar {
    pub job_id: String,
    pub hash: String,
    pub project_name: String,
    pub variant_name: String,
    pub angle: String,
    pub width: u32,
    pub height: u32,
    pub samples: u32,
    pub render_ms: u64,
}

#[derive(Default)]
pub struct BatchControl {
    pub paused: AtomicBool,
    pub cancel: AtomicBool,
    /// When false, yields briefly between GPU jobs to keep the UI responsive.
    pub overnight_mode: AtomicBool,
}

/// Sort jobs by descending priority, then group by environment & resolution
/// to minimize GPU target reallocations.
pub fn sort_jobs(jobs: &mut [BatchJob]) {
    jobs.sort_by(|a, b| {
        b.priority
            .cmp(&a.priority)
            .then_with(|| a.env_preset.id().cmp(b.env_preset.id()))
            .then_with(|| a.width.cmp(&b.width))
            .then_with(|| a.height.cmp(&b.height))
            .then_with(|| a.id.cmp(&b.id))
    });
}

/// Compute a stable 64-bit FNV-1a hash of job settings plus optional file metadata.
pub fn job_hash(job: &BatchJob) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut feed = |bytes: &[u8]| {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    };
    feed(job.project_name.as_bytes());
    feed(job.metal_preset_id.as_bytes());
    feed(job.gem_preset_id.as_bytes());
    feed(job.angle.slug().as_bytes());
    feed(job.env_preset.id().as_bytes());
    feed(job.quality.label().as_bytes());
    feed(&job.width.to_le_bytes());
    feed(&job.height.to_le_bytes());
    feed(&job.samples.to_le_bytes());
    feed(&[u8::from(job.transparent_bg), job.format as u8]);
    if let Some(p) = &job.model_path {
        feed(p.to_string_lossy().as_bytes());
        if let Ok(meta) = fs::metadata(p) {
            feed(&meta.len().to_le_bytes());
            if let Ok(mtime) = meta.modified() {
                if let Ok(d) = mtime.duration_since(UNIX_EPOCH) {
                    feed(&d.as_secs().to_le_bytes());
                }
            }
        }
    }
    format!("{h:016x}")
}

/// Expand naming template tokens `{project}`, `{variant}`, `{angle}`, `{resolution}`, `{date}`, `{index}`.
pub fn resolve_output_path(out_root: &Path, job: &BatchJob, index: usize) -> PathBuf {
    let date = utc_date_str();
    let res = format!("{}x{}", job.width, job.height);
    let sanitize = |s: &str| -> String {
        s.chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect()
    };
    let rel = job
        .naming_template
        .replace("{project}", &sanitize(&job.project_name))
        .replace("{variant}", &sanitize(&job.variant_name))
        .replace("{angle}", job.angle.slug())
        .replace("{resolution}", &res)
        .replace("{date}", &date)
        .replace("{index}", &format!("{index:03}"));
    let path = out_root.join(format!("{rel}.{}", job.format.ext()));
    path
}

/// Rough dry-run estimate of batch runtime and disk usage.
pub fn estimate_batch(jobs: &[BatchJob]) -> BatchEstimate {
    let mut secs = 0.0f32;
    let mut bytes = 0u64;
    for j in jobs {
        let px = (j.width as u64) * (j.height as u64);
        let mp = (px as f32) / 1_000_000.0;
        let sample_factor = (j.samples.max(1) as f32) * 0.12;
        secs += (0.35 + mp * 0.25 * sample_factor).max(0.2);
        let bpp = match j.format {
            BatchFormat::Png => 1.6,
            BatchFormat::Jpeg => 0.35,
            BatchFormat::Webp => 0.25,
        };
        bytes += (px as f32 * bpp) as u64 + 1024;
    }
    BatchEstimate {
        job_count: jobs.len(),
        estimated_seconds: secs,
        estimated_bytes: bytes,
    }
}

fn should_skip_existing(out_path: &Path, expected_hash: &str) -> bool {
    if !out_path.is_file() {
        return false;
    }
    let sidecar_path = out_path.with_extension("json");
    fs::read_to_string(sidecar_path)
        .ok()
        .and_then(|s| serde_json::from_str::<RenderSidecar>(&s).ok())
        .is_some_and(|sc| sc.hash == expected_hash)
}

struct LoadedItem {
    index: usize,
    job: BatchJob,
    hash: String,
    out_path: PathBuf,
    scene: Scene,
}

struct RenderedItem {
    job: BatchJob,
    hash: String,
    out_path: PathBuf,
    rgba: Vec<u8>,
    render_ms: u64,
}

struct EncodedItem {
    job: BatchJob,
    hash: String,
    out_path: PathBuf,
    bytes: Vec<u8>,
    render_ms: u64,
}

/// Run the 4-stage bounded-channel batch pipeline:
/// `[load] -> [render on headless wgpu] -> [encode] -> [write + sidecar]`.
pub fn run_batch_pipeline(
    mut jobs: Vec<BatchJob>,
    out_root: PathBuf,
    skip_existing: bool,
    control: Arc<BatchControl>,
    on_event: impl Fn(BatchEvent) + Send + Sync + 'static,
) -> Result<BatchSummary, BatchError> {
    let started = Instant::now();
    sort_jobs(&mut jobs);
    fs::create_dir_all(&out_root)?;

    let emit = Arc::new(on_event);
    let summary = Arc::new(std::sync::Mutex::new(BatchSummary::default()));

    let (tx_loaded, rx_loaded) = sync_channel::<LoadedItem>(DEFAULT_IN_FLIGHT_CAP);
    let (tx_rendered, rx_rendered) = sync_channel::<RenderedItem>(DEFAULT_IN_FLIGHT_CAP);
    let (tx_encoded, rx_encoded) = sync_channel::<EncodedItem>(DEFAULT_IN_FLIGHT_CAP);

    // Stage 4: Disk writer
    let emit_w = emit.clone();
    let sum_w = summary.clone();
    let writer = thread::spawn(move || {
        while let Ok(item) = rx_encoded.recv() {
            let res = (|| -> Result<(), String> {
                if let Some(parent) = item.out_path.parent() {
                    fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                }
                fs::write(&item.out_path, &item.bytes).map_err(|e| e.to_string())?;
                let sidecar = RenderSidecar {
                    job_id: item.job.id.clone(),
                    hash: item.hash.clone(),
                    project_name: item.job.project_name.clone(),
                    variant_name: item.job.variant_name.clone(),
                    angle: item.job.angle.slug().into(),
                    width: item.job.width,
                    height: item.job.height,
                    samples: item.job.samples,
                    render_ms: item.render_ms,
                };
                let sc_path = item.out_path.with_extension("json");
                let json = serde_json::to_string_pretty(&sidecar).map_err(|e| e.to_string())?;
                fs::write(sc_path, json).map_err(|e| e.to_string())?;
                Ok(())
            })();
            match res {
                Ok(()) => {
                    sum_w.lock().unwrap().completed += 1;
                    emit_w(BatchEvent {
                        job_id: item.job.id,
                        state: JobState::Done,
                        progress: 1.0,
                        output_path: Some(item.out_path),
                        render_ms: item.render_ms,
                    });
                }
                Err(err) => {
                    sum_w.lock().unwrap().failed += 1;
                    emit_w(BatchEvent {
                        job_id: item.job.id,
                        state: JobState::Failed(err),
                        progress: 1.0,
                        output_path: None,
                        render_ms: item.render_ms,
                    });
                }
            }
        }
    });

    // Stage 3: Image encoder
    let emit_e = emit.clone();
    let sum_e = summary.clone();
    let encoder = thread::spawn(move || {
        while let Ok(item) = rx_rendered.recv() {
            emit_e(BatchEvent {
                job_id: item.job.id.clone(),
                state: JobState::Encoding,
                progress: 0.85,
                output_path: None,
                render_ms: item.render_ms,
            });
            let encoded = encode_image(item.job.width, item.job.height, item.job.format, item.rgba);
            match encoded {
                Ok(bytes) => {
                    if tx_encoded
                        .send(EncodedItem {
                            job: item.job,
                            hash: item.hash,
                            out_path: item.out_path,
                            bytes,
                            render_ms: item.render_ms,
                        })
                        .is_err()
                    {
                        break;
                    }
                }
                Err(err) => {
                    sum_e.lock().unwrap().failed += 1;
                    emit_e(BatchEvent {
                        job_id: item.job.id,
                        state: JobState::Failed(err),
                        progress: 1.0,
                        output_path: None,
                        render_ms: item.render_ms,
                    });
                }
            }
        }
    });

    // Stage 2: Dedicated headless GPU renderer
    let emit_r = emit.clone();
    let sum_r = summary.clone();
    let ctrl_r = control.clone();
    let renderer_thread = thread::spawn(move || -> Result<(), BatchError> {
        let mut renderer =
            MiroRenderer::new_headless().map_err(|e| BatchError::Renderer(e.to_string()))?;
        while let Ok(item) = rx_loaded.recv() {
            while ctrl_r.paused.load(Ordering::Relaxed) && !ctrl_r.cancel.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_millis(60));
            }
            if ctrl_r.cancel.load(Ordering::Relaxed) {
                sum_r.lock().unwrap().cancelled += 1;
                emit_r(BatchEvent {
                    job_id: item.job.id,
                    state: JobState::Cancelled,
                    progress: 0.0,
                    output_path: None,
                    render_ms: 0,
                });
                continue;
            }

            emit_r(BatchEvent {
                job_id: item.job.id.clone(),
                state: JobState::Rendering,
                progress: 0.35,
                output_path: None,
                render_ms: 0,
            });

            let t0 = Instant::now();
            renderer.set_scene(&item.scene);
            let metal = find_default_preset(&item.job.metal_preset_id)
                .or_else(|| find_default_preset("yellow_gold_18k"))
                .expect("metal preset");
            let gem = find_default_preset(&item.job.gem_preset_id)
                .or_else(|| find_default_preset("diamond"))
                .expect("gem preset");
            for mesh in &item.scene.meshes {
                let p = match mesh.role {
                    MeshRole::Gem => &gem,
                    _ => &metal,
                };
                renderer.set_mesh_material(&mesh.id, p, false);
            }
            let mut cam = CameraState::default();
            item.job.angle.apply(&mut cam, &item.scene);
            let env = EnvironmentSettings {
                preset: item.job.env_preset,
                ..EnvironmentSettings::default()
            };

            let first = renderer.render_to_rgba_ext(
                item.job.width,
                item.job.height,
                &cam,
                &env,
                item.job.quality,
                item.job.samples.max(1),
                item.job.transparent_bg && item.job.format == BatchFormat::Png,
            );
            // Retry once at lower quality/samples on failure for per-job resilience.
            let rendered = match first {
                Ok(rgba) => Ok(rgba),
                Err(_) => renderer.render_to_rgba_ext(
                    item.job.width,
                    item.job.height,
                    &cam,
                    &env,
                    QualityLevel::Medium,
                    (item.job.samples / 2).max(1),
                    item.job.transparent_bg && item.job.format == BatchFormat::Png,
                ),
            };
            let render_ms = t0.elapsed().as_millis() as u64;
            match rendered {
                Ok(rgba) => {
                    if tx_rendered
                        .send(RenderedItem {
                            job: item.job,
                            hash: item.hash,
                            out_path: item.out_path,
                            rgba,
                            render_ms,
                        })
                        .is_err()
                    {
                        break;
                    }
                }
                Err(err) => {
                    sum_r.lock().unwrap().failed += 1;
                    emit_r(BatchEvent {
                        job_id: item.job.id,
                        state: JobState::Failed(err.to_string()),
                        progress: 1.0,
                        output_path: None,
                        render_ms,
                    });
                }
            }
            if !ctrl_r.overnight_mode.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_millis(8));
            }
            let _ = item.index;
        }
        Ok(())
    });

    // Stage 1: Loader runs on current thread feeding bounded channel
    for (idx, job) in jobs.into_iter().enumerate() {
        while control.paused.load(Ordering::Relaxed) && !control.cancel.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(60));
        }
        if control.cancel.load(Ordering::Relaxed) {
            summary.lock().unwrap().cancelled += 1;
            emit(BatchEvent {
                job_id: job.id,
                state: JobState::Cancelled,
                progress: 0.0,
                output_path: None,
                render_ms: 0,
            });
            continue;
        }

        let hash = job_hash(&job);
        let out_path = resolve_output_path(&out_root, &job, idx);
        if skip_existing && should_skip_existing(&out_path, &hash) {
            summary.lock().unwrap().skipped += 1;
            emit(BatchEvent {
                job_id: job.id,
                state: JobState::Skipped,
                progress: 1.0,
                output_path: Some(out_path),
                render_ms: 0,
            });
            continue;
        }

        emit(BatchEvent {
            job_id: job.id.clone(),
            state: JobState::Loading,
            progress: 0.1,
            output_path: None,
            render_ms: 0,
        });

        let scene_res = match &job.model_path {
            Some(p) => load_model_sync(p).map_err(|e| e.to_string()),
            None => Ok(build_sample_solitaire_ring()),
        };
        match scene_res {
            Ok(scene) => {
                if tx_loaded
                    .send(LoadedItem {
                        index: idx,
                        job,
                        hash,
                        out_path,
                        scene,
                    })
                    .is_err()
                {
                    break;
                }
            }
            Err(err) => {
                summary.lock().unwrap().failed += 1;
                emit(BatchEvent {
                    job_id: job.id,
                    state: JobState::Failed(err),
                    progress: 1.0,
                    output_path: None,
                    render_ms: 0,
                });
            }
        }
    }

    drop(tx_loaded);
    let render_res = renderer_thread
        .join()
        .map_err(|_| BatchError::Message("renderer thread panicked".into()))?;
    let _ = encoder.join();
    let _ = writer.join();
    render_res?;

    let mut out = summary.lock().unwrap().clone();
    out.elapsed_ms = started.elapsed().as_millis() as u64;
    Ok(out)
}

fn encode_image(w: u32, h: u32, fmt: BatchFormat, rgba: Vec<u8>) -> Result<Vec<u8>, String> {
    let img = image::RgbaImage::from_raw(w, h, rgba).ok_or("invalid image buffer size")?;
    let mut cursor = std::io::Cursor::new(Vec::new());
    match fmt {
        BatchFormat::Png => img
            .write_to(&mut cursor, image::ImageFormat::Png)
            .map_err(|e| e.to_string())?,
        BatchFormat::Jpeg => image::DynamicImage::ImageRgba8(img)
            .to_rgb8()
            .write_to(&mut cursor, image::ImageFormat::Jpeg)
            .map_err(|e| e.to_string())?,
        BatchFormat::Webp => img
            .write_to(&mut cursor, image::ImageFormat::WebP)
            .map_err(|e| e.to_string())?,
    }
    Ok(cursor.into_inner())
}

fn utc_date_str() -> String {
    let days = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() / 86_400)
        .unwrap_or(0) as i64;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}-{m:02}-{d:02}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scheduler_orders_by_priority_then_env_and_resolution() {
        let mut jobs = vec![
            BatchJob {
                id: "low_4k".into(),
                priority: Priority::Low,
                width: 3840,
                height: 2160,
                ..BatchJob::default()
            },
            BatchJob {
                id: "hi_soft_1k".into(),
                priority: Priority::High,
                env_preset: StudioPreset::Softbox,
                width: 1024,
                height: 1024,
                ..BatchJob::default()
            },
            BatchJob {
                id: "hi_dark_1k".into(),
                priority: Priority::High,
                env_preset: StudioPreset::DarkLuxury,
                width: 1024,
                height: 1024,
                ..BatchJob::default()
            },
        ];
        sort_jobs(&mut jobs);
        assert_eq!(jobs[0].id, "hi_dark_1k");
        assert_eq!(jobs[1].id, "hi_soft_1k");
        assert_eq!(jobs[2].id, "low_4k");
    }

    #[test]
    fn hash_skip_and_naming_template_work() {
        let job = BatchJob {
            project_name: "Solitaire 01".into(),
            variant_name: "Rose + Emerald".into(),
            angle: CameraAngle::Top,
            width: 2048,
            height: 2048,
            naming_template: "{project}/{variant}/{angle}_{resolution}_{index}".into(),
            ..BatchJob::default()
        };
        let p = resolve_output_path(Path::new("out"), &job, 3);
        assert_eq!(
            p.to_string_lossy(),
            "out/Solitaire_01/Rose___Emerald/top_2048x2048_003.png"
        );
        let h1 = job_hash(&job);
        let mut changed = job.clone();
        changed.samples += 4;
        assert_ne!(h1, job_hash(&changed));

        let est = estimate_batch(&[job]);
        assert_eq!(est.job_count, 1);
        assert!(est.estimated_bytes > 100_000);
        assert!(est.estimated_seconds > 0.1);
    }

    #[test]
    fn sidecar_skip_check_matches_hash() {
        let dir = std::env::temp_dir().join("miro_skip_test");
        let _ = fs::create_dir_all(&dir);
        let img = dir.join("shot.png");
        let sc = dir.join("shot.json");
        fs::write(&img, b"fake").unwrap();
        let meta = RenderSidecar {
            job_id: "j1".into(),
            hash: "abcd1234".into(),
            project_name: "P".into(),
            variant_name: "V".into(),
            angle: "top".into(),
            width: 64,
            height: 64,
            samples: 1,
            render_ms: 10,
        };
        fs::write(&sc, serde_json::to_string(&meta).unwrap()).unwrap();
        assert!(should_skip_existing(&img, "abcd1234"));
        assert!(!should_skip_existing(&img, "different"));
        let _ = fs::remove_dir_all(&dir);
    }
}
