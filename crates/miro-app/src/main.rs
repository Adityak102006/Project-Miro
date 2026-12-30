mod platform;
mod ui;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Receiver;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use miro_batch::{
    BatchControl, BatchEvent, BatchFormat, BatchJob, CameraAngle, JobState, Priority,
    estimate_batch, run_batch_pipeline,
};
use miro_core::{
    Annotation, CameraState, MaterialKind, MaterialPreset, MeshAssignment, MeshRole, MetalFinish,
    ProjectConfig, QualityLevel, Scene, StudioPreset, ThemeMode, UndoStack, Variant,
    find_preset, pick_scene, ray_from_viewport,
};
use miro_geo::{
    BandParams, RingParams, StoneRecord, build_band, build_ring,
    build_sample_solitaire_ring, estimate_mass_g, estimate_ring_inner_diameter_mm,
    inner_diameter_mm_to_eu_size, inner_diameter_mm_to_in_size, inner_diameter_mm_to_uk_size,
    inner_diameter_mm_to_us_size, parse_dxf_profile, parse_svg_profile,
};
use miro_io::{
    LoadEvent, export_glb, export_showcase_folder, export_stl, export_stone_csv,
    load_material_presets, spawn_load_worker,
};
use miro_render::{AdapterInfoSummary, EnvironmentSettings, MiroRenderer, block_on};
use miro_store::{AppSettings, LibraryEntry, LibraryStore, default_cache_dir, default_data_dir};
use ui::configurator::{ConfigMode, draw_configurator_panel};
use ui::theme::{Palette, SPACE_SM, SPACE_XS, apply_theme};
use ui::widgets::{color_swatch, draw_orientation_gizmo, labeled_slider, property_row, section_header};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

#[derive(Debug, Clone, PartialEq)]
struct EditableState {
    materials: HashMap<String, MaterialPreset>,
    roles: HashMap<String, MeshRole>,
    env: EnvironmentSettings,
}

struct VariantTransition {
    from: HashMap<String, MaterialPreset>,
    to: HashMap<String, MaterialPreset>,
    start: Instant,
    duration_sec: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LeftTab {
    Scene,
    Config,
    Library,
    Notes,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BottomTab {
    Console,
    Queue,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExportFormat {
    Png,
    Jpeg,
    Webp,
}

impl ExportFormat {
    fn ext(self) -> &'static str {
        match self {
            Self::Png => "png",
            Self::Jpeg => "jpg",
            Self::Webp => "webp",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Png => "PNG",
            Self::Jpeg => "JPEG",
            Self::Webp => "WebP",
        }
    }
}

struct PendingLoad {
    path: PathBuf,
    rx: Receiver<LoadEvent>,
    cancel: Arc<AtomicBool>,
    progress: f32,
    stage: String,
}

#[derive(Debug, Clone, Copy)]
enum PickerAction {
    ImportModel,
    LoadHdri,
    ImportProfile,
    ExportStl,
    ExportCsv,
    ExportGlb,
    SaveConfig,
    LoadConfig,
    SaveNotes,
    LoadNotes,
    BackupLibrary,
    RestoreLibrary,
}

struct MiroApp {
    egui_state: egui_winit::State,
    egui_ctx: egui::Context,
    egui_renderer: egui_wgpu::Renderer,
    renderer: MiroRenderer,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    // Drop window last so Wayland/wgpu/clipboard handles tear down before the display closes.
    window: Arc<Window>,
    viewport_tex_ids: Option<[egui::TextureId; 2]>,
    viewport_active_idx: usize,

    scene: Scene,
    selected_mesh_id: Option<String>,
    state: EditableState,
    undo: UndoStack<EditableState>,
    variants: Vec<Variant>,
    new_variant_name: String,
    variant_transition: Option<VariantTransition>,
    metal_presets: Vec<MaterialPreset>,
    gem_presets: Vec<MaterialPreset>,

    annotations: Vec<Annotation>,
    pin_comment_mode: bool,
    new_note_text: String,
    editing_note_id: Option<u64>,
    editing_note_text: String,

    store: Option<LibraryStore>,
    data_dir: PathBuf,
    cache_dir: PathBuf,
    settings_path: PathBuf,
    settings: AppSettings,
    library_entries: Vec<LibraryEntry>,
    library_thumbs: HashMap<i64, egui::TextureHandle>,
    active_library_id: Option<i64>,
    pending_open_config: Option<(i64, String)>,
    library_search: String,
    library_favorites_only: bool,
    library_rename_id: Option<i64>,
    library_rename_text: String,
    library_tags_id: Option<i64>,
    library_tags_text: String,
    library_dirty: bool,
    custom_hdri_label: Option<String>,
    quit_requested: bool,

    // Phase 2 configurator state
    config_mode: ConfigMode,
    ring_params: RingParams,
    band_params: BandParams,
    active_stones: Vec<StoneRecord>,

    // Phase 2 batch renderer state
    batch_jobs: Vec<BatchJob>,
    batch_states: HashMap<String, (JobState, f32)>,
    batch_control: Arc<BatchControl>,
    batch_rx: Option<Receiver<BatchEvent>>,
    batch_skip_existing: bool,
    batch_overnight: bool,
    batch_running: bool,
    batch_seq: usize,

    pending_load: Option<PendingLoad>,
    pending_picker: Option<(PickerAction, Receiver<Option<PathBuf>>)>,
    show_import_dialog: bool,
    import_path_input: String,
    import_browse_dir: PathBuf,
    show_export_dialog: bool,
    export_width: u32,
    export_height: u32,
    export_format: ExportFormat,
    export_transparent: bool,
    export_turntable_frames: u32,
    show_settings_dialog: bool,

    camera: CameraState,
    viewport_aspect: f32,
    show_left: bool,
    show_right: bool,
    show_bottom: bool,
    left_tab: LeftTab,
    bottom_tab: BottomTab,
    console_lines: Vec<String>,

    last_frame: Instant,
    frame_ms_avg: f32,
    needs_material_sync: bool,
    settings_dirty: bool,
}

impl MiroApp {
    fn new(window: Arc<Window>) -> Result<Self> {
        let size = window.inner_size();
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let surface = instance
            .create_surface(window.clone())
            .context("create wgpu surface")?;

        let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .context("find compatible GPU adapter")?;

        let info = adapter.get_info();
        let adapter_info = AdapterInfoSummary {
            name: info.name,
            backend: format!("{:?}", info.backend),
            device_type: format!("{:?}", info.device_type),
        };

        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("miro_device"),
            ..Default::default()
        }))
        .context("request GPU device")?;
        let device = Arc::new(device);
        let queue = Arc::new(queue);

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| !f.is_srgb())
            .unwrap_or(caps.formats[0]);
        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            color_space: wgpu::SurfaceColorSpace::Srgb,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &surface_config);

        let data_dir = default_data_dir();
        let cache_dir = default_cache_dir();
        let settings_path = data_dir.join("settings.toml");
        let settings = AppSettings::load_or_default(&settings_path);
        let mut console_lines = vec![format!(
            "Adapter: {} ({})",
            adapter_info.name, adapter_info.backend
        )];

        let store = match LibraryStore::open(&data_dir.join("library.db")) {
            Ok(s) => Some(s),
            Err(err) => {
                console_lines.push(format!("Library unavailable: {err}"));
                None
            }
        };

        let egui_ctx = egui::Context::default();
        load_optional_bundled_font(&egui_ctx);
        apply_theme(&egui_ctx, settings.theme);
        egui_ctx.set_zoom_factor(settings.ui_scale.clamp(0.75, 1.75));
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            window.as_ref(),
            Some(window.scale_factor() as f32),
            None,
            None,
        );
        let egui_renderer = egui_wgpu::Renderer::new(
            &device,
            format,
            egui_wgpu::RendererOptions {
                msaa_samples: 1,
                depth_stencil_format: None,
                dithering: true,
                ..Default::default()
            },
        );

        let (metal_presets, gem_presets) =
            load_material_presets(Path::new("assets/presets/materials.json"));
        let scene = build_sample_solitaire_ring();
        let mut renderer = MiroRenderer::new(device.clone(), queue.clone(), adapter_info.clone());
        renderer.set_env_cache_dir(cache_dir.join("env"));
        renderer.set_scene(&scene);
        let materials = default_materials_for_scene(&scene, &metal_presets, &gem_presets);
        let roles = roles_for_scene(&scene);

        let mut camera = CameraState::default();
        camera.focus_bounds(scene.bounds_mm, true);
        console_lines.push(format!(
            "Loaded sample: {} ({} triangles)",
            scene.name,
            scene.triangle_count()
        ));

        let show_left = settings.show_left;
        let show_right = settings.show_right;
        let show_bottom = settings.show_bottom;

        Ok(Self {
            egui_renderer,
            renderer,
            surface,
            surface_config,
            device,
            queue,
            window,
            egui_ctx,
            egui_state,
            viewport_tex_ids: None,
            viewport_active_idx: 0,
            selected_mesh_id: scene.meshes.first().map(|m| m.id.clone()),
            scene,
            state: EditableState {
                materials,
                roles,
                env: EnvironmentSettings::default(),
            },
            undo: UndoStack::new(64),
            variants: Vec::new(),
            new_variant_name: String::new(),
            variant_transition: None,
            metal_presets,
            gem_presets,
            annotations: Vec::new(),
            pin_comment_mode: false,
            new_note_text: String::new(),
            editing_note_id: None,
            editing_note_text: String::new(),
            store,
            data_dir,
            cache_dir,
            settings_path,
            settings,
            library_entries: Vec::new(),
            library_thumbs: HashMap::new(),
            active_library_id: None,
            pending_open_config: None,
            library_search: String::new(),
            library_favorites_only: false,
            library_rename_id: None,
            library_rename_text: String::new(),
            library_tags_id: None,
            library_tags_text: String::new(),
            library_dirty: true,
            custom_hdri_label: None,
            quit_requested: false,
            config_mode: ConfigMode::Ring,
            ring_params: RingParams::default(),
            band_params: BandParams::default(),
            active_stones: Vec::new(),
            batch_jobs: Vec::new(),
            batch_states: HashMap::new(),
            batch_control: Arc::new(BatchControl::default()),
            batch_rx: None,
            batch_skip_existing: true,
            batch_overnight: false,
            batch_running: false,
            batch_seq: 1,
            pending_load: None,
            pending_picker: None,
            show_import_dialog: false,
            import_path_input: String::new(),
            import_browse_dir: std::env::var_os("HOME")
                .map(|h| PathBuf::from(h).join("Documents"))
                .filter(|p| p.is_dir())
                .or_else(|| std::env::current_dir().ok())
                .unwrap_or_else(|| PathBuf::from(".")),
            show_export_dialog: false,
            export_width: 1920,
            export_height: 1080,
            export_format: ExportFormat::Png,
            export_transparent: false,
            export_turntable_frames: 36,
            show_settings_dialog: false,
            camera,
            viewport_aspect: 16.0 / 9.0,
            show_left,
            show_right,
            show_bottom,
            left_tab: LeftTab::Scene,
            bottom_tab: BottomTab::Console,
            console_lines,
            last_frame: Instant::now(),
            frame_ms_avg: 16.6,
            needs_material_sync: true,
            settings_dirty: false,
        })
    }

    fn log(&mut self, msg: impl Into<String>) {
        self.console_lines.push(msg.into());
        if self.console_lines.len() > 200 {
            self.console_lines.remove(0);
        }
    }

    fn start_import(&mut self, path: PathBuf) {
        if let Some(prev) = self.pending_load.take() {
            prev.cancel.store(true, Ordering::Relaxed);
        }
        let (rx, cancel) = spawn_load_worker(path.clone());
        self.log(format!("Importing {}...", path.display()));
        self.pending_load = Some(PendingLoad {
            path,
            rx,
            cancel,
            progress: 0.05,
            stage: "Starting import".into(),
        });
    }

    fn poll_import(&mut self) {
        let mut finished = None;
        let mut failed = None;
        let mut cancelled = false;
        if let Some(pending) = self.pending_load.as_mut() {
            while let Ok(ev) = pending.rx.try_recv() {
                match ev {
                    LoadEvent::Progress { fraction, stage } => {
                        pending.progress = fraction;
                        pending.stage = stage;
                    }
                    LoadEvent::Done(scene) => {
                        finished = Some((pending.path.clone(), scene));
                        break;
                    }
                    LoadEvent::Cancelled => {
                        cancelled = true;
                        break;
                    }
                    LoadEvent::Error(err) => {
                        failed = Some(err);
                        break;
                    }
                }
            }
        }

        if let Some((path, scene)) = finished {
            self.pending_load = None;
            self.apply_loaded_scene(scene, Some(&path));
        } else if let Some(err) = failed {
            self.pending_load = None;
            self.log(format!("Import failed: {err}"));
        } else if cancelled {
            self.pending_load = None;
            self.log("Import cancelled.");
        }
    }

    fn apply_loaded_scene(&mut self, scene: Scene, source_path: Option<&Path>) {
        let open_existing = self.pending_open_config.take();
        self.renderer.set_scene(&scene);
        self.state.materials =
            default_materials_for_scene(&scene, &self.metal_presets, &self.gem_presets);
        self.state.roles = roles_for_scene(&scene);
        self.selected_mesh_id = scene.meshes.first().map(|m| m.id.clone());
        self.variants.clear();
        self.annotations.clear();
        self.variant_transition = None;
        self.undo = UndoStack::new(64);
        self.camera
            .focus_bounds(scene.bounds_mm, platform::prefers_reduced_motion());
        self.scene = scene;
        self.needs_material_sync = true;
        self.log(format!(
            "Loaded {} ({} meshes, {} tris)",
            self.scene.name,
            self.scene.meshes.len(),
            self.scene.triangle_count()
        ));

        if let Some((lib_id, cfg_json)) = open_existing {
            self.active_library_id = Some(lib_id);
            if let Ok(cfg) = serde_json::from_str::<ProjectConfig>(&cfg_json) {
                self.apply_project_config(cfg);
            }
            if let Some(store) = self.store.as_ref() {
                if let Ok(Some(notes_json)) = store.load_annotations(lib_id) {
                    if let Ok(notes) = serde_json::from_str::<Vec<Annotation>>(&notes_json) {
                        self.annotations = notes;
                    }
                }
            }
            self.undo = UndoStack::new(64);
            return;
        }

        // Generate thumbnail & persist into local SQLite library without duplicating existing paths.
        if let Some(path) = source_path {
            let src_str = path.display().to_string();
            let thumb_png = self.render_thumbnail_png();
            let cfg_json = serde_json::to_string(&self.build_project_config()).unwrap_or_default();
            if let Some(store) = self.store.as_ref() {
                let existing = store.find_model_by_source(&src_str).ok().flatten();
                let res = if let Some(id) = existing {
                    store
                        .update_model_config(id, &cfg_json, Some(&thumb_png))
                        .map(|()| id)
                } else {
                    store.add_model(&self.scene.name, &src_str, "", &cfg_json, &thumb_png)
                };
                match res {
                    Ok(id) => {
                        self.active_library_id = Some(id);
                        self.library_thumbs.remove(&id);
                        self.library_dirty = true;
                        if !thumb_png.is_empty() {
                            let rel = format!("thumbs/{id}.png");
                            let full = self.cache_dir.join(&rel);
                            if let Some(parent) = full.parent() {
                                let _ = std::fs::create_dir_all(parent);
                            }
                            if std::fs::write(&full, &thumb_png).is_ok() {
                                let _ = store.record_cache_entry(
                                    &rel,
                                    "thumbnails",
                                    thumb_png.len() as u64,
                                    self.settings.cache_budget_bytes,
                                    &self.cache_dir,
                                );
                            }
                        }
                    }
                    Err(err) => self.log(format!("Library save failed: {err}")),
                }
            }
        } else {
            self.active_library_id = None;
        }
    }

    fn persist_active_annotations(&self) {
        if let (Some(id), Some(store)) = (self.active_library_id, self.store.as_ref()) {
            if let Ok(json) = serde_json::to_string(&self.annotations) {
                let _ = store.save_annotations(id, &json);
            }
        }
    }

    fn ensure_library_thumb(&mut self, entry: &LibraryEntry) {
        if self.library_thumbs.contains_key(&entry.id) || entry.thumbnail_png.is_empty() {
            return;
        }
        if let Ok(img) = image::load_from_memory(&entry.thumbnail_png) {
            let rgba = img.to_rgba8();
            let size = [rgba.width() as usize, rgba.height() as usize];
            let color_img = egui::ColorImage::from_rgba_unmultiplied(size, rgba.as_raw());
            let tex = self.egui_ctx.load_texture(
                format!("lib_thumb_{}", entry.id),
                color_img,
                egui::TextureOptions::LINEAR,
            );
            self.library_thumbs.insert(entry.id, tex);
        }
    }

    fn render_thumbnail_png(&mut self) -> Vec<u8> {
        let Ok(rgba) = self.renderer.render_to_rgba(
            256,
            256,
            &self.camera,
            &self.state.env,
            QualityLevel::Medium,
            4,
        ) else {
            return Vec::new();
        };
        let Some(img) = image::RgbaImage::from_raw(256, 256, rgba) else {
            return Vec::new();
        };
        let mut cursor = std::io::Cursor::new(Vec::new());
        if img.write_to(&mut cursor, image::ImageFormat::Png).is_ok() {
            cursor.into_inner()
        } else {
            Vec::new()
        }
    }

    fn refresh_library(&mut self) {
        if !self.library_dirty {
            return;
        }
        if let Some(store) = self.store.as_ref() {
            match store.list_models(&self.library_search, self.library_favorites_only) {
                Ok(rows) => self.library_entries = rows,
                Err(err) => self.log(format!("Library query failed: {err}")),
            }
        }
        self.library_dirty = false;
    }

    fn build_project_config(&self) -> ProjectConfig {
        let meshes = self
            .scene
            .meshes
            .iter()
            .map(|m| MeshAssignment {
                mesh_id: m.id.clone(),
                role: m.role,
                material_preset_id: self
                    .state
                    .materials
                    .get(&m.id)
                    .map(|p| p.id.clone())
                    .unwrap_or_else(|| "yellow_gold_18k".into()),
            })
            .collect();
        ProjectConfig {
            model_name: self.scene.name.clone(),
            active_variant: None,
            environment_preset: self.state.env.preset.id().to_string(),
            environment_rotation_deg: self.state.env.rotation_deg,
            environment_intensity: self.state.env.intensity,
            show_environment_background: self.state.env.show_background,
            meshes,
            variants: self.variants.clone(),
            ..ProjectConfig::default()
        }
    }

    fn apply_project_config(&mut self, cfg: ProjectConfig) {
        if let Err(err) = cfg.validate() {
            self.log(format!("Config rejected: {err}"));
            return;
        }
        let prev = self.state.clone();
        self.state.env.preset = StudioPreset::ALL
            .into_iter()
            .find(|p| p.id() == cfg.environment_preset)
            .unwrap_or(StudioPreset::Softbox);
        self.state.env.rotation_deg = cfg.environment_rotation_deg;
        self.state.env.intensity = cfg.environment_intensity;
        self.state.env.show_background = cfg.show_environment_background;
        for assignment in cfg.meshes {
            if let Some(m) = self.scene.meshes.iter_mut().find(|m| m.id == assignment.mesh_id) {
                m.role = assignment.role;
            }
            self.state
                .roles
                .insert(assignment.mesh_id.clone(), assignment.role);
            if let Some(preset) =
                find_preset(&assignment.material_preset_id, &self.metal_presets, &self.gem_presets)
            {
                self.state
                    .materials
                    .insert(assignment.mesh_id, preset);
            }
        }
        self.variants = cfg.variants;
        self.commit_edit(prev);
        self.log(format!("Loaded configuration for {}", cfg.model_name));
    }

    fn sync_roles_to_scene(&mut self) {
        for mesh in &mut self.scene.meshes {
            if let Some(&role) = self.state.roles.get(&mesh.id) {
                mesh.role = role;
            }
        }
    }

    fn sync_materials(&mut self) {
        self.sync_roles_to_scene();
        for mesh in &self.scene.meshes {
            if let Some(mat) = self.state.materials.get(&mesh.id) {
                let selected = self.selected_mesh_id.as_deref() == Some(mesh.id.as_str());
                self.renderer.set_mesh_material(&mesh.id, mat, selected);
            }
        }
        self.renderer.reset_accumulation();
        self.needs_material_sync = false;
    }

    fn commit_edit(&mut self, prev: EditableState) {
        if prev != self.state {
            self.undo.push(prev);
            self.needs_material_sync = true;
            if let (Some(id), Some(store)) = (self.active_library_id, self.store.as_ref()) {
                if let Ok(cfg_json) = serde_json::to_string(&self.build_project_config()) {
                    let _ = store.update_model_config(id, &cfg_json, None);
                }
            }
        }
    }

    fn do_undo(&mut self) {
        if let Some(prev) = self.undo.undo(self.state.clone()) {
            self.state = prev;
            self.variant_transition = None;
            self.needs_material_sync = true;
        }
    }

    fn do_redo(&mut self) {
        if let Some(next) = self.undo.redo(self.state.clone()) {
            self.state = next;
            self.variant_transition = None;
            self.needs_material_sync = true;
        }
    }

    fn reset_layout(&mut self) {
        self.show_left = true;
        self.show_right = true;
        self.show_bottom = true;
        self.settings.show_left = true;
        self.settings.show_right = true;
        self.settings.show_bottom = true;
        self.settings.ui_scale = 1.0;
        self.egui_ctx.set_zoom_factor(1.0);
        self.settings_dirty = true;
        self.left_tab = LeftTab::Scene;
        self.bottom_tab = BottomTab::Console;
    }

    fn capture_screenshot(&mut self, width: u32, height: u32, fmt: ExportFormat, transparent: bool) {
        let out_dir = PathBuf::from("exports");
        let _ = std::fs::create_dir_all(&out_dir);
        let out_path = out_dir.join(format!("miro-render-{width}x{height}.{}", fmt.ext()));
        let samples = self.settings.quality.max_accumulation_samples().min(16);
        match self.renderer.render_to_rgba_ext(
            width,
            height,
            &self.camera,
            &self.state.env,
            self.settings.quality,
            samples,
            transparent && fmt == ExportFormat::Png,
        ) {
            Ok(bytes) => {
                let save_res = if fmt == ExportFormat::Jpeg {
                    let img = image::RgbaImage::from_raw(width, height, bytes);
                    img.map(|rgba| image::DynamicImage::ImageRgba8(rgba).to_rgb8().save(&out_path))
                } else {
                    image::RgbaImage::from_raw(width, height, bytes).map(|rgba| rgba.save(&out_path))
                };
                match save_res {
                    Some(Ok(())) => self.log(format!("Saved {}", out_path.display())),
                    Some(Err(err)) => self.log(format!("Save failed {}: {err}", out_path.display())),
                    None => self.log("Failed to allocate image buffer."),
                }
            }
            Err(err) => self.log(format!("Render failed: {err}")),
        }
    }

    fn export_turntable(&mut self) {
        let frames = self.export_turntable_frames.clamp(6, 180);
        let out_dir = PathBuf::from("exports/turntable");
        let _ = std::fs::create_dir_all(&out_dir);
        let mut cam = self.camera.clone();
        let base_yaw = cam.goal_yaw;
        for i in 0..frames {
            cam.goal_yaw = base_yaw + (i as f32 / frames as f32) * std::f32::consts::TAU;
            cam.snap_to_goal();
            if let Ok(bytes) = self.renderer.render_to_rgba_ext(
                1024,
                1024,
                &cam,
                &self.state.env,
                QualityLevel::Medium,
                4,
                self.export_transparent,
            ) {
                if let Some(img) = image::RgbaImage::from_raw(1024, 1024, bytes) {
                    let _ = img.save(out_dir.join(format!("frame_{i:03}.png")));
                }
            }
        }
        self.log(format!("Exported {frames} turntable frames to {}", out_dir.display()));
    }

    fn handle_shortcut(&mut self, key: KeyCode, ctrl: bool) {
        match (ctrl, key) {
            (true, KeyCode::KeyZ) => self.do_undo(),
            (true, KeyCode::KeyY) => self.do_redo(),
            (true, KeyCode::KeyO) => self.show_import_dialog = true,
            (false, KeyCode::KeyR) => self.camera.auto_rotate = !self.camera.auto_rotate,
            (false, KeyCode::KeyF) => {
                self.camera
                    .focus_bounds(self.scene.bounds_mm, platform::prefers_reduced_motion());
                self.renderer.reset_accumulation();
            }
            (false, KeyCode::KeyS) => {
                self.capture_screenshot(1280, 720, ExportFormat::Png, false);
            }
            (false, KeyCode::Escape) => {
                self.selected_mesh_id = None;
                self.pin_comment_mode = false;
                self.show_import_dialog = false;
                self.show_export_dialog = false;
                self.show_settings_dialog = false;
                self.needs_material_sync = true;
            }
            _ => {}
        }
    }

    fn save_settings_if_dirty(&mut self) {
        if self.settings_dirty {
            if let Err(err) = self.settings.save(&self.settings_path) {
                self.log(format!("Failed to save settings: {err}"));
            }
            self.settings_dirty = false;
        }
    }

    fn rebuild_configured_piece(&mut self) {
        let (piece, metal_id, gem_id, inlay_metal_id, finish) = match self.config_mode {
            ConfigMode::Ring => (
                build_ring(&self.ring_params),
                self.ring_params.metal_preset_id.clone(),
                self.ring_params.gem_preset_id.clone(),
                None,
                MetalFinish::Polished,
            ),
            ConfigMode::Band => (
                build_band(&self.band_params),
                self.band_params.metal_preset_id.clone(),
                "diamond".into(),
                Some(self.band_params.inlay_metal_preset_id.clone()),
                self.band_params.finish,
            ),
        };
        self.active_stones = piece.stones;
        self.renderer.set_scene(&piece.scene);
        self.state.materials.clear();
        self.state.roles = roles_for_scene(&piece.scene);
        for mesh in &piece.scene.meshes {
            let mut preset = if mesh.role == MeshRole::Gem {
                find_preset(&gem_id, &self.metal_presets, &self.gem_presets)
            } else if mesh.id == "inlay" {
                inlay_metal_id
                    .as_deref()
                    .and_then(|id| find_preset(id, &self.metal_presets, &self.gem_presets))
            } else {
                find_preset(&metal_id, &self.metal_presets, &self.gem_presets)
            }
            .unwrap_or_else(|| self.metal_presets[0].clone());
            if mesh.role == MeshRole::Metal && mesh.id != "inlay" {
                preset.finish = finish;
            }
            self.state.materials.insert(mesh.id.clone(), preset);
        }
        self.selected_mesh_id = piece.scene.meshes.first().map(|m| m.id.clone());
        self.active_library_id = None;
        self.scene = piece.scene;
        self.needs_material_sync = true;
    }

    fn enqueue_multi_angle_batch(&mut self) {
        let model_path = self
            .active_library_id
            .and_then(|id| self.library_entries.iter().find(|e| e.id == id))
            .map(|e| PathBuf::from(&e.source_path));
        let metal_id = match self.config_mode {
            ConfigMode::Ring => self.ring_params.metal_preset_id.clone(),
            ConfigMode::Band => self.band_params.metal_preset_id.clone(),
        };
        let gem_id = match self.config_mode {
            ConfigMode::Ring => self.ring_params.gem_preset_id.clone(),
            ConfigMode::Band => "diamond".into(),
        };
        let proj = self.scene.name.clone();
        for angle in CameraAngle::ALL {
            let id = format!("job_{:03}", self.batch_seq);
            self.batch_seq += 1;
            let job = BatchJob {
                id: id.clone(),
                project_name: proj.clone(),
                model_path: model_path.clone(),
                variant_name: format!("{metal_id}_{gem_id}"),
                metal_preset_id: metal_id.clone(),
                gem_preset_id: gem_id.clone(),
                angle,
                width: 1280,
                height: 720,
                format: BatchFormat::Png,
                transparent_bg: false,
                env_preset: self.state.env.preset,
                quality: self.settings.quality,
                samples: 8,
                priority: Priority::Normal,
                naming_template: "{project}/{variant}_{angle}_{resolution}".into(),
            };
            if let (Some(store), Ok(json)) = (self.store.as_ref(), serde_json::to_string(&job)) {
                let _ = store.upsert_batch_job(&id, &json, "waiting", "");
            }
            self.batch_states.insert(id, (JobState::Waiting, 0.0));
            self.batch_jobs.push(job);
        }
        self.bottom_tab = BottomTab::Queue;
        self.log(format!("Queued 5 angle renders for {proj}."));
    }

    fn start_batch(&mut self) {
        if self.batch_running || self.batch_jobs.is_empty() {
            return;
        }
        let pending: Vec<BatchJob> = self
            .batch_jobs
            .iter()
            .filter(|j| {
                !matches!(
                    self.batch_states.get(&j.id).map(|(s, _)| s),
                    Some(JobState::Done | JobState::Skipped)
                )
            })
            .cloned()
            .collect();
        if pending.is_empty() {
            self.log("No pending batch jobs to run.");
            return;
        }
        let control = Arc::new(BatchControl::default());
        control
            .overnight_mode
            .store(self.batch_overnight, Ordering::Relaxed);
        let (tx, rx) = std::sync::mpsc::channel();
        let ctrl_worker = control.clone();
        let skip = self.batch_skip_existing;
        let out_dir = PathBuf::from("exports/batch");
        std::thread::spawn(move || {
            let res = run_batch_pipeline(pending, out_dir, skip, ctrl_worker, move |ev| {
                let _ = tx.send(ev);
            });
            if let Err(err) = res {
                eprintln!("miro batch error: {err}");
            }
        });
        self.batch_control = control;
        self.batch_rx = Some(rx);
        self.batch_running = true;
        self.log("Batch render started -> exports/batch");
    }

    fn poll_batch(&mut self) {
        let mut disconnected = false;
        let mut events = Vec::new();
        if let Some(rx) = self.batch_rx.as_ref() {
            loop {
                match rx.try_recv() {
                    Ok(ev) => events.push(ev),
                    Err(std::sync::mpsc::TryRecvError::Empty) => break,
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                }
            }
        }
        for ev in events {
            if let Some(store) = self.store.as_ref() {
                if let Some(job) = self.batch_jobs.iter().find(|j| j.id == ev.job_id) {
                    if let Ok(json) = serde_json::to_string(job) {
                        let err = match &ev.state {
                            JobState::Failed(r) => r.as_str(),
                            _ => "",
                        };
                        let _ = store.upsert_batch_job(&ev.job_id, &json, ev.state.as_db_str(), err);
                    }
                }
            }
            if matches!(ev.state, JobState::Done | JobState::Failed(_)) {
                self.log(format!(
                    "Batch [{}] {} ({} ms)",
                    ev.job_id,
                    ev.state.display_text(),
                    ev.render_ms
                ));
            }
            self.batch_states
                .insert(ev.job_id, (ev.state, ev.progress));
        }
        if disconnected {
            self.batch_rx = None;
            self.batch_running = false;
            self.log("Batch run finished.");
        }
    }

    fn resume_persisted_batch(&mut self) {
        let Some(store) = self.store.as_ref() else {
            return;
        };
        let Ok(rows) = store.list_batch_jobs() else {
            return;
        };
        let mut loaded = 0usize;
        for (id, payload, state, err) in rows {
            if self.batch_jobs.iter().any(|j| j.id == id) {
                continue;
            }
            if let Ok(job) = serde_json::from_str::<BatchJob>(&payload) {
                let st = match state.as_str() {
                    "done" => JobState::Done,
                    "skipped" => JobState::Skipped,
                    "failed" => JobState::Failed(err),
                    "cancelled" => JobState::Cancelled,
                    _ => JobState::Waiting,
                };
                let prog = if matches!(st, JobState::Done | JobState::Skipped | JobState::Failed(_)) {
                    1.0
                } else {
                    0.0
                };
                self.batch_states.insert(id, (st, prog));
                self.batch_jobs.push(job);
                loaded += 1;
            }
        }
        self.log(format!("Loaded {loaded} persisted batch job(s)."));
    }

    fn begin_open_picker(&mut self, action: PickerAction, title: &str) {
        if self.pending_picker.is_some() {
            self.log("A file dialog is already open.");
            return;
        }
        let rx = platform::spawn_open_file_picker(title);
        self.pending_picker = Some((action, rx));
    }

    fn begin_save_picker(&mut self, action: PickerAction, title: &str, default_name: &str) {
        if self.pending_picker.is_some() {
            self.log("A file dialog is already open.");
            return;
        }
        let rx = platform::spawn_save_file_picker(title, default_name);
        self.pending_picker = Some((action, rx));
    }

    fn poll_picker(&mut self) {
        let result = if let Some((action, rx)) = self.pending_picker.as_ref() {
            match rx.try_recv() {
                Ok(path_opt) => Some((*action, path_opt)),
                Err(std::sync::mpsc::TryRecvError::Empty) => return,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => Some((*action, None)),
            }
        } else {
            return;
        };
        self.pending_picker = None;
        let Some((action, Some(path))) = result else {
            return;
        };
        match action {
            PickerAction::ImportModel => {
                self.pending_open_config = None;
                self.show_import_dialog = false;
                self.start_import(path);
            }
            PickerAction::LoadHdri => match self.renderer.load_hdri(&path) {
                Ok(()) => {
                    self.custom_hdri_label = path
                        .file_name()
                        .map(|s| s.to_string_lossy().into_owned());
                    self.log(format!("Loaded HDRI {}", path.display()));
                }
                Err(err) => self.log(format!("HDRI load failed: {err}")),
            },
            PickerAction::ImportProfile => match std::fs::read_to_string(&path) {
                Ok(text) => {
                    let is_dxf = path
                        .extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|s| s.eq_ignore_ascii_case("dxf"));
                    let parsed = if is_dxf {
                        parse_dxf_profile(&text)
                    } else {
                        parse_svg_profile(&text)
                    };
                    match parsed {
                        Ok(pts) => {
                            self.band_params.custom_profile_pts =
                                Some(pts.into_iter().map(|p| [p.x, p.y]).collect());
                            self.rebuild_configured_piece();
                            self.log(format!("Imported profile {}", path.display()));
                        }
                        Err(err) => self.log(format!("Profile parse failed: {err}")),
                    }
                }
                Err(err) => self.log(format!("Failed to read profile: {err}")),
            },
            PickerAction::ExportStl => match export_stl(&path, &self.scene) {
                Ok(()) => self.log(format!("Exported STL {}", path.display())),
                Err(err) => self.log(format!("STL export failed: {err}")),
            },
            PickerAction::ExportCsv => {
                let rows: Vec<_> = self
                    .active_stones
                    .iter()
                    .map(|s| {
                        (
                            s.index,
                            s.shape.clone(),
                            s.length_mm,
                            s.width_mm,
                            s.carat,
                            s.position_mm,
                            s.setting.clone(),
                        )
                    })
                    .collect();
                match export_stone_csv(&path, &rows) {
                    Ok(()) => self.log(format!("Exported stone CSV {}", path.display())),
                    Err(err) => self.log(format!("CSV export failed: {err}")),
                }
            }
            PickerAction::ExportGlb => match export_glb(&path, &self.scene, &self.state.materials) {
                Ok(()) => self.log(format!("Exported {}", path.display())),
                Err(err) => self.log(format!("GLB export failed: {err}")),
            },
            PickerAction::SaveConfig => {
                if let Some(parent) = path.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                match serde_json::to_string_pretty(&self.build_project_config())
                    .map_err(|e| e.to_string())
                    .and_then(|j| std::fs::write(&path, j).map_err(|e| e.to_string()))
                {
                    Ok(()) => self.log(format!("Saved {}", path.display())),
                    Err(err) => self.log(format!("Save config failed: {err}")),
                }
            }
            PickerAction::LoadConfig => {
                match std::fs::read_to_string(&path)
                    .map_err(|e| e.to_string())
                    .and_then(|s| serde_json::from_str::<ProjectConfig>(&s).map_err(|e| e.to_string()))
                {
                    Ok(cfg) => self.apply_project_config(cfg),
                    Err(err) => self.log(format!("Load config failed ({}): {err}", path.display())),
                }
            }
            PickerAction::SaveNotes => {
                if let Some(parent) = path.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                match serde_json::to_string_pretty(&self.annotations)
                    .map_err(|e| e.to_string())
                    .and_then(|j| std::fs::write(&path, j).map_err(|e| e.to_string()))
                {
                    Ok(()) => self.log(format!("Saved {}", path.display())),
                    Err(err) => self.log(format!("Save notes failed: {err}")),
                }
            }
            PickerAction::LoadNotes => {
                match std::fs::read_to_string(&path)
                    .map_err(|e| e.to_string())
                    .and_then(|s| serde_json::from_str::<Vec<Annotation>>(&s).map_err(|e| e.to_string()))
                {
                    Ok(notes) => {
                        self.annotations = notes;
                        self.persist_active_annotations();
                        self.log(format!("Loaded {} annotations.", self.annotations.len()));
                    }
                    Err(err) => self.log(format!("Load notes failed ({}): {err}", path.display())),
                }
            }
            PickerAction::BackupLibrary => {
                let msg = self.store.as_ref().map(|store| match store.export_backup_zip(&path) {
                    Ok(()) => format!("Backed up library to {}", path.display()),
                    Err(err) => format!("Backup failed: {err}"),
                });
                if let Some(m) = msg {
                    self.log(m);
                }
            }
            PickerAction::RestoreLibrary => {
                let restore_dir = self.data_dir.join("restored_models");
                let msg = self.store.as_ref().map(|store| {
                    match store.import_backup_zip_to(&path, &restore_dir) {
                        Ok(n) => {
                            self.library_dirty = true;
                            format!("Restored {n} entries from {}", path.display())
                        }
                        Err(err) => format!("Restore failed: {err}"),
                    }
                });
                if let Some(m) = msg {
                    self.log(m);
                }
            }
        }
    }

    fn render_frame(&mut self) {
        self.poll_import();
        self.poll_picker();
        self.poll_batch();
        self.refresh_library();
        // Pre-decode any new library thumbnails before borrowing `self.library_entries` inside UI.
        if self.left_tab == LeftTab::Library {
            let to_decode: Vec<LibraryEntry> = self
                .library_entries
                .iter()
                .filter(|e| !self.library_thumbs.contains_key(&e.id) && !e.thumbnail_png.is_empty())
                .cloned()
                .collect();
            for entry in to_decode {
                self.ensure_library_thumb(&entry);
            }
        }
        self.save_settings_if_dirty();

        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32().clamp(0.0001, 0.25);
        self.last_frame = now;
        self.frame_ms_avg = self.frame_ms_avg * 0.9 + (dt * 1000.0) * 0.1;

        if let Some(tr) = self.variant_transition.as_ref() {
            let t = ((now - tr.start).as_secs_f32() / tr.duration_sec.max(0.01)).clamp(0.0, 1.0);
            for (mesh_id, target) in &tr.to {
                let blended = tr
                    .from
                    .get(mesh_id)
                    .map(|f| f.lerp_visual(target, t))
                    .unwrap_or_else(|| target.clone());
                let selected = self.selected_mesh_id.as_deref() == Some(mesh_id.as_str());
                self.renderer.set_mesh_material(mesh_id, &blended, selected);
            }
            self.renderer.reset_accumulation();
            if t >= 1.0 {
                self.variant_transition = None;
                self.needs_material_sync = true;
            }
        } else if self.needs_material_sync {
            self.sync_materials();
        }
        if self.camera.tick(dt, platform::prefers_reduced_motion()) {
            self.renderer.reset_accumulation();
        }

        let palette = Palette::for_mode(self.settings.theme);
        let raw_input = self.egui_state.take_egui_input(self.window.as_ref());
        let mut viewport_px = (960u32, 600u32);
        let mut actions = DeferredActions::default();

        let full_output = self.egui_ctx.run_ui(raw_input, |ui| {
            // Top menu bar
            egui::Panel::top("miro_menu_bar").show(ui, |ui| {
                egui::MenuBar::new().ui(ui, |ui| {
                    ui.menu_button("File", |ui| {
                        if ui.button("Import model (Ctrl+O)").clicked() {
                            self.show_import_dialog = true;
                            ui.close();
                        }
                        ui.separator();
                        if ui.button("Save config JSON").clicked() {
                            actions.save_config = true;
                            ui.close();
                        }
                        if ui.button("Load config JSON").clicked() {
                            actions.load_config = true;
                            ui.close();
                        }
                        ui.separator();
                        if ui.button("Save screenshot (S)").clicked() {
                            actions.quick_screenshot = true;
                            ui.close();
                        }
                        if ui.button("Export...").clicked() {
                            self.show_export_dialog = true;
                            ui.close();
                        }
                        if ui.button("Export GLB").clicked() {
                            actions.export_glb = true;
                            ui.close();
                        }
                        if ui.button("Export showcase folder").clicked() {
                            actions.export_showcase = true;
                            ui.close();
                        }
                        ui.separator();
                        if ui.button("Quit").clicked() {
                            self.quit_requested = true;
                            ui.close();
                        }
                    });
                    ui.menu_button("Edit", |ui| {
                        if ui
                            .add_enabled(self.undo.can_undo(), egui::Button::new("Undo (Ctrl+Z)"))
                            .clicked()
                        {
                            actions.undo = true;
                            ui.close();
                        }
                        if ui
                            .add_enabled(self.undo.can_redo(), egui::Button::new("Redo (Ctrl+Y)"))
                            .clicked()
                        {
                            actions.redo = true;
                            ui.close();
                        }
                    });
                    ui.menu_button("View", |ui| {
                        if ui.checkbox(&mut self.show_left, "Left panel").changed() {
                            self.settings.show_left = self.show_left;
                            self.settings_dirty = true;
                        }
                        if ui.checkbox(&mut self.show_right, "Right panel").changed() {
                            self.settings.show_right = self.show_right;
                            self.settings_dirty = true;
                        }
                        if ui.checkbox(&mut self.show_bottom, "Bottom panel").changed() {
                            self.settings.show_bottom = self.show_bottom;
                            self.settings_dirty = true;
                        }
                        if ui.checkbox(&mut self.settings.show_stats, "Viewport stats").changed() {
                            self.settings_dirty = true;
                        }
                        ui.separator();
                        if ui.button("Focus model (F)").clicked() {
                            actions.focus = true;
                            ui.close();
                        }
                        if ui.button("Toggle turntable (R)").clicked() {
                            self.camera.auto_rotate = !self.camera.auto_rotate;
                            ui.close();
                        }
                        ui.separator();
                        if ui
                            .button(match self.settings.theme {
                                ThemeMode::Dark => "Switch to light theme",
                                ThemeMode::Light => "Switch to dark theme",
                            })
                            .clicked()
                        {
                            actions.toggle_theme = true;
                            ui.close();
                        }
                        if ui.button("Settings and cache").clicked() {
                            self.show_settings_dialog = true;
                            ui.close();
                        }
                        if ui.button("Reset layout").clicked() {
                            actions.reset_layout = true;
                            ui.close();
                        }
                    });
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            egui::RichText::new(&self.scene.name)
                                .color(palette.text_muted)
                                .small(),
                        );
                    });
                });
            });

            // Left dock: Scene, Library, Annotations
            if self.show_left {
                egui::Panel::left("miro_left_panel")
                    .resizable(true)
                    .default_size(248.0)
                    .min_size(190.0)
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.selectable_value(&mut self.left_tab, LeftTab::Scene, "Scene");
                            ui.selectable_value(&mut self.left_tab, LeftTab::Config, "Build");
                            ui.selectable_value(&mut self.left_tab, LeftTab::Library, "Library");
                            ui.selectable_value(&mut self.left_tab, LeftTab::Notes, "Notes");
                        });
                        ui.separator();

                        egui::ScrollArea::vertical().show(ui, |ui| match self.left_tab {
                            LeftTab::Scene => {
                                section_header(ui, palette, "Meshes");
                                for mesh_idx in 0..self.scene.meshes.len() {
                                    let mesh_id = self.scene.meshes[mesh_idx].id.clone();
                                    let mesh_name = self.scene.meshes[mesh_idx].name.clone();
                                    let mut role = self.scene.meshes[mesh_idx].role;
                                    let is_selected =
                                        self.selected_mesh_id.as_deref() == Some(mesh_id.as_str());
                                    ui.horizontal(|ui| {
                                        if ui
                                            .selectable_label(is_selected, &mesh_name)
                                            .clicked()
                                        {
                                            self.selected_mesh_id = Some(mesh_id.clone());
                                            self.needs_material_sync = true;
                                        }
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                egui::ComboBox::from_id_salt(("role", &mesh_id))
                                                    .width(64.0)
                                                    .selected_text(role.label())
                                                    .show_ui(ui, |ui| {
                                                        for r in [
                                                            MeshRole::Metal,
                                                            MeshRole::Gem,
                                                            MeshRole::Other,
                                                        ] {
                                                            if ui
                                                                .selectable_value(
                                                                    &mut role,
                                                                    r,
                                                                    r.label(),
                                                                )
                                                                .changed()
                                                            {
                                                                actions.role_change =
                                                                    Some((mesh_id.clone(), r));
                                                            }
                                                        }
                                                    });
                                            },
                                        );
                                    });
                                }

                                section_header(ui, palette, "Measurements");
                                let sz = self.scene.bounds_mm.size();
                                property_row(ui, palette, "Size", |ui| {
                                    ui.monospace(format!(
                                        "{:.1} × {:.1} × {:.1} mm",
                                        sz.x, sz.y, sz.z
                                    ));
                                });
                                let metal_mass: f32 = self
                                    .scene
                                    .meshes
                                    .iter()
                                    .filter(|m| m.role == MeshRole::Metal)
                                    .map(|m| {
                                        let d = self
                                            .state
                                            .materials
                                            .get(&m.id)
                                            .and_then(|p| p.density_g_cm3)
                                            .unwrap_or(15.5);
                                        estimate_mass_g(m.volume_mm3, d)
                                    })
                                    .sum();
                                let gem_ct: f32 = self
                                    .scene
                                    .meshes
                                    .iter()
                                    .filter(|m| m.role == MeshRole::Gem)
                                    .map(|m| {
                                        let d = self
                                            .state
                                            .materials
                                            .get(&m.id)
                                            .and_then(|p| p.density_g_cm3)
                                            .unwrap_or(3.52);
                                        estimate_mass_g(m.volume_mm3, d) / 0.2
                                    })
                                    .sum();
                                property_row(ui, palette, "Est. metal", |ui| {
                                    ui.monospace(format!("{metal_mass:.2} g"));
                                });
                                if gem_ct > 0.01 {
                                    property_row(ui, palette, "Est. gems", |ui| {
                                        ui.monospace(format!("{gem_ct:.2} ct"));
                                    });
                                }
                                if let Some(inner_d) = estimate_ring_inner_diameter_mm(&self.scene) {
                                    let us = inner_diameter_mm_to_us_size(inner_d);
                                    let uk = inner_diameter_mm_to_uk_size(inner_d);
                                    let eu = inner_diameter_mm_to_eu_size(inner_d);
                                    let in_sz = inner_diameter_mm_to_in_size(inner_d);
                                    property_row(ui, palette, "Inner dia.", |ui| {
                                        ui.monospace(format!("{inner_d:.2} mm"));
                                    });
                                    property_row(ui, palette, "Est. size", |ui| {
                                        ui.monospace(format!("US {us:.1} · UK {uk}"));
                                    });
                                    property_row(ui, palette, "", |ui| {
                                        ui.monospace(format!("EU {eu:.1} · IN {in_sz}"));
                                    });
                                }
                            }
                            LeftTab::Config => {
                                let cfg_act = draw_configurator_panel(
                                    ui,
                                    palette,
                                    &mut self.config_mode,
                                    &mut self.ring_params,
                                    &mut self.band_params,
                                    &self.metal_presets,
                                    &self.gem_presets,
                                );
                                if cfg_act.rebuild {
                                    actions.rebuild_piece = true;
                                }
                                if cfg_act.export_stl {
                                    actions.export_stl = true;
                                }
                                if cfg_act.export_csv {
                                    actions.export_csv = true;
                                }
                                if cfg_act.import_profile {
                                    actions.import_profile = true;
                                }
                                if cfg_act.clear_profile {
                                    self.band_params.custom_profile_pts = None;
                                    actions.rebuild_piece = true;
                                }
                            }
                            LeftTab::Library => {
                                ui.horizontal(|ui| {
                                    let resp = ui.add(
                                        egui::TextEdit::singleline(&mut self.library_search)
                                            .hint_text("Search models or tags")
                                            .desired_width(140.0),
                                    );
                                    if resp.changed() {
                                        self.library_dirty = true;
                                    }
                                    if ui
                                        .checkbox(&mut self.library_favorites_only, "Fav")
                                        .changed()
                                    {
                                        self.library_dirty = true;
                                    }
                                });
                                ui.horizontal(|ui| {
                                    if ui.button("Backup zip").clicked() {
                                        actions.backup_library = true;
                                    }
                                    if ui.button("Restore zip").clicked() {
                                        actions.restore_library = true;
                                    }
                                });
                                ui.separator();
                                if self.library_entries.is_empty() {
                                    ui.label(
                                        egui::RichText::new(
                                            "No models yet. Drop a file or press Ctrl+O to import.",
                                        )
                                        .color(palette.text_muted),
                                    );
                                } else {
                                    let cell_w = ((ui.available_width() - SPACE_SM) * 0.5).max(80.0);
                                    egui::Grid::new("miro_library_grid")
                                        .num_columns(2)
                                        .spacing([SPACE_SM, SPACE_SM])
                                        .show(ui, |ui| {
                                            for (idx, entry) in self.library_entries.iter().enumerate() {
                                                let is_active = self.active_library_id == Some(entry.id);
                                                let bg = if is_active {
                                                    palette.selection_bg
                                                } else {
                                                    palette.surface
                                                };
                                                let border = if is_active {
                                                    palette.accent
                                                } else {
                                                    palette.border
                                                };
                                                let resp = egui::Frame::NONE
                                                    .fill(bg)
                                                    .stroke(egui::Stroke::new(1.0, border))
                                                    .corner_radius(egui::CornerRadius::same(ui::theme::RADIUS))
                                                    .inner_margin(egui::Margin::same(SPACE_XS as i8))
                                                    .show(ui, |ui| {
                                                        ui.set_width(cell_w - SPACE_SM);
                                                        let img_size = egui::vec2(cell_w - SPACE_SM, (cell_w - SPACE_SM) * 0.78);
                                                        if let Some(tex) = self.library_thumbs.get(&entry.id) {
                                                            ui.image((tex.id(), img_size));
                                                        } else {
                                                            let (r, _) = ui.allocate_exact_size(img_size, egui::Sense::hover());
                                                            ui.painter().rect_filled(r, egui::CornerRadius::same(ui::theme::RADIUS), palette.canvas);
                                                        }
                                                        let label = if entry.favorite {
                                                            format!("{} (fav)", entry.title)
                                                        } else {
                                                            entry.title.clone()
                                                        };
                                                        if ui.selectable_label(is_active, label).clicked() {
                                                            actions.open_library = Some((
                                                                entry.id,
                                                                PathBuf::from(&entry.source_path),
                                                                entry.config_json.clone(),
                                                            ));
                                                        }
                                                        if !entry.tags.is_empty() {
                                                            ui.label(
                                                                egui::RichText::new(&entry.tags)
                                                                    .small()
                                                                    .color(palette.text_muted),
                                                            );
                                                        }
                                                        ui.label(
                                                            egui::RichText::new(format_date(entry.created_at))
                                                                .small()
                                                                .color(palette.text_muted),
                                                        );
                                                    })
                                                    .response;
                                                resp.context_menu(|ui| {
                                                    if ui.button("Open").clicked() {
                                                        actions.open_library = Some((
                                                            entry.id,
                                                            PathBuf::from(&entry.source_path),
                                                            entry.config_json.clone(),
                                                        ));
                                                        ui.close();
                                                    }
                                                    if ui
                                                        .button(if entry.favorite { "Unfavorite" } else { "Favorite" })
                                                        .clicked()
                                                    {
                                                        actions.lib_fav = Some((entry.id, !entry.favorite));
                                                        ui.close();
                                                    }
                                                    if ui.button("Duplicate").clicked() {
                                                        actions.lib_dup = Some(entry.id);
                                                        ui.close();
                                                    }
                                                    if ui.button("Rename").clicked() {
                                                        self.library_rename_id = Some(entry.id);
                                                        self.library_rename_text = entry.title.clone();
                                                        ui.close();
                                                    }
                                                    if ui.button("Edit tags").clicked() {
                                                        self.library_tags_id = Some(entry.id);
                                                        self.library_tags_text = entry.tags.clone();
                                                        ui.close();
                                                    }
                                                    ui.separator();
                                                    if ui.button("Delete").clicked() {
                                                        actions.lib_delete = Some(entry.id);
                                                        ui.close();
                                                    }
                                                });
                                                if idx % 2 == 1 {
                                                    ui.end_row();
                                                }
                                            }
                                        });

                                    if let Some(rid) = self.library_rename_id {
                                        ui.separator();
                                        ui.horizontal(|ui| {
                                            ui.text_edit_singleline(&mut self.library_rename_text);
                                            if ui.small_button("Save name").clicked() {
                                                actions.lib_rename =
                                                    Some((rid, self.library_rename_text.clone()));
                                                self.library_rename_id = None;
                                            }
                                        });
                                    }
                                    if let Some(tid) = self.library_tags_id {
                                        ui.separator();
                                        ui.horizontal(|ui| {
                                            ui.text_edit_singleline(&mut self.library_tags_text);
                                            if ui.small_button("Save tags").clicked() {
                                                actions.lib_tags =
                                                    Some((tid, self.library_tags_text.clone()));
                                                self.library_tags_id = None;
                                            }
                                        });
                                    }
                                }
                            }
                            LeftTab::Notes => {
                                ui.horizontal(|ui| {
                                    ui.toggle_value(&mut self.pin_comment_mode, "Pin on click");
                                    if ui.small_button("Save JSON").clicked() {
                                        actions.save_notes = true;
                                    }
                                    if ui.small_button("Load JSON").clicked() {
                                        actions.load_notes = true;
                                    }
                                });
                                ui.add(
                                    egui::TextEdit::singleline(&mut self.new_note_text)
                                        .hint_text("Comment text"),
                                );
                                ui.separator();
                                if self.annotations.is_empty() {
                                    ui.label(
                                        egui::RichText::new(
                                            "No annotations yet. Toggle Pin on click and click the model.",
                                        )
                                        .color(palette.text_muted),
                                    );
                                } else {
                                    for ann in &self.annotations {
                                        ui.horizontal(|ui| {
                                            if ui
                                                .selectable_label(
                                                    false,
                                                    format!("#{} · {}", ann.id, ann.text),
                                                )
                                                .on_hover_text(format!(
                                                    "{} · {} · mesh {}",
                                                    ann.author,
                                                    format_date(ann.timestamp),
                                                    ann.mesh_id
                                                ))
                                                .clicked()
                                            {
                                                actions.fly_to = Some(ann.clone());
                                            }
                                            if ui.small_button("Edit").clicked() {
                                                self.editing_note_id = Some(ann.id);
                                                self.editing_note_text = ann.text.clone();
                                            }
                                            if ui.small_button("Del").clicked() {
                                                actions.delete_note = Some(ann.id);
                                            }
                                        });
                                    }
                                    if let Some(eid) = self.editing_note_id {
                                        ui.separator();
                                        ui.horizontal(|ui| {
                                            ui.text_edit_singleline(&mut self.editing_note_text);
                                            if ui.small_button("Save").clicked() {
                                                actions.edit_note =
                                                    Some((eid, self.editing_note_text.clone()));
                                                self.editing_note_id = None;
                                            }
                                        });
                                    }
                                }
                            }
                        });
                    });
            }

            // Right dock: Material, Variants, Environment, Viewport
            if self.show_right {
                egui::Panel::right("miro_right_panel")
                    .resizable(true)
                    .default_size(274.0)
                    .min_size(224.0)
                    .show(ui, |ui| {
                        egui::ScrollArea::vertical().show(ui, |ui| {
                            if let Some(mesh_id) = self.selected_mesh_id.clone() {
                                if let Some(mat) = self.state.materials.get(&mesh_id).cloned() {
                                    let mesh_name = self
                                        .scene
                                        .meshes
                                        .iter()
                                        .find(|m| m.id == mesh_id)
                                        .map(|m| m.name.clone())
                                        .unwrap_or_else(|| mesh_id.clone());
                                    section_header(ui, palette, &format!("Material · {mesh_name}"));

                                    let presets = if mat.kind == MaterialKind::Gem {
                                        &self.gem_presets
                                    } else {
                                        &self.metal_presets
                                    };
                                    ui.horizontal_wrapped(|ui| {
                                        for p in presets {
                                            let selected = p.id == mat.id;
                                            if color_swatch(ui, palette, p.color, selected, &p.name)
                                                .clicked()
                                            {
                                                actions
                                                    .prev_state
                                                    .get_or_insert_with(|| self.state.clone());
                                                self.state
                                                    .materials
                                                    .insert(mesh_id.clone(), p.clone());
                                            }
                                        }
                                    });
                                    ui.add_space(SPACE_XS);
                                    property_row(ui, palette, "Preset", |ui| {
                                        ui.label(&mat.name);
                                    });

                                    let mut edited = mat.clone();
                                    let mut changed = false;
                                    property_row(ui, palette, "Color", |ui| {
                                        let mut srgb = [
                                            linear_to_srgb_f32(edited.color[0]),
                                            linear_to_srgb_f32(edited.color[1]),
                                            linear_to_srgb_f32(edited.color[2]),
                                        ];
                                        if ui.color_edit_button_rgb(&mut srgb).changed() {
                                            edited.color = [
                                                srgb_to_linear_f32(srgb[0]),
                                                srgb_to_linear_f32(srgb[1]),
                                                srgb_to_linear_f32(srgb[2]),
                                            ];
                                            edited.name = "Custom".into();
                                            changed = true;
                                        }
                                    });
                                    if edited.kind == MaterialKind::Metal {
                                        property_row(ui, palette, "Finish", |ui| {
                                            egui::ComboBox::from_id_salt("miro_finish_combo")
                                                .selected_text(edited.finish.label())
                                                .show_ui(ui, |ui| {
                                                    for f in MetalFinish::ALL {
                                                        if ui
                                                            .selectable_value(
                                                                &mut edited.finish,
                                                                f,
                                                                f.label(),
                                                            )
                                                            .changed()
                                                        {
                                                            changed = true;
                                                        }
                                                    }
                                                });
                                        });
                                        if labeled_slider(
                                            ui,
                                            palette,
                                            "Roughness",
                                            &mut edited.roughness,
                                            0.02..=0.80,
                                            "",
                                        )
                                        .changed()
                                        {
                                            changed = true;
                                        }
                                    } else {
                                        if labeled_slider(
                                            ui,
                                            palette,
                                            "IOR",
                                            &mut edited.ior,
                                            1.30..=2.60,
                                            "",
                                        )
                                        .changed()
                                        {
                                            changed = true;
                                        }
                                        if labeled_slider(
                                            ui,
                                            palette,
                                            "Dispersion",
                                            &mut edited.dispersion,
                                            0.0..=0.08,
                                            "",
                                        )
                                        .changed()
                                        {
                                            changed = true;
                                        }
                                    }
                                    if changed {
                                        actions
                                            .prev_state
                                            .get_or_insert_with(|| self.state.clone());
                                        self.state.materials.insert(mesh_id, edited);
                                    }
                                }
                            } else {
                                section_header(ui, palette, "Material");
                                ui.label(
                                    egui::RichText::new(
                                        "Select a mesh in the viewport or scene tree to edit it.",
                                    )
                                    .color(palette.text_muted),
                                );
                            }

                            section_header(ui, palette, "Variants");
                            ui.horizontal(|ui| {
                                ui.add(
                                    egui::TextEdit::singleline(&mut self.new_variant_name)
                                        .hint_text("Variant name")
                                        .desired_width(150.0),
                                );
                                if ui.button("Save").clicked() && !self.new_variant_name.trim().is_empty() {
                                    actions.save_variant = Some(self.new_variant_name.trim().to_string());
                                    self.new_variant_name.clear();
                                }
                            });
                            for (vi, var) in self.variants.iter().enumerate() {
                                ui.horizontal(|ui| {
                                    if ui.selectable_label(false, &var.name).clicked() {
                                        actions.apply_variant = Some(vi);
                                    }
                                    if ui.small_button("Delete").clicked() {
                                        actions.delete_variant = Some(vi);
                                    }
                                });
                            }

                            section_header(ui, palette, "Environment");
                            let mut env_changed = false;
                            let mut next_env = self.state.env.clone();
                            property_row(ui, palette, "Studio", |ui| {
                                egui::ComboBox::from_id_salt("miro_env_combo")
                                    .selected_text(next_env.preset.label())
                                    .show_ui(ui, |ui| {
                                        for preset in StudioPreset::ALL {
                                            if ui
                                                .selectable_value(
                                                    &mut next_env.preset,
                                                    preset,
                                                    preset.label(),
                                                )
                                                .changed()
                                            {
                                                env_changed = true;
                                            }
                                        }
                                    });
                            });
                            if labeled_slider(
                                ui,
                                palette,
                                "Rotation",
                                &mut next_env.rotation_deg,
                                0.0..=360.0,
                                "deg",
                            )
                            .changed()
                            {
                                env_changed = true;
                            }
                            if labeled_slider(
                                ui,
                                palette,
                                "Intensity",
                                &mut next_env.intensity,
                                0.2..=2.5,
                                "",
                            )
                            .changed()
                            {
                                env_changed = true;
                            }
                            if ui
                                .checkbox(&mut next_env.show_background, "Show background")
                                .changed()
                            {
                                env_changed = true;
                            }
                            ui.horizontal(|ui| {
                                if ui.button("Load HDRI...").clicked() {
                                    actions.load_hdri = true;
                                }
                                if self.custom_hdri_label.is_some() && ui.button("Clear HDRI").clicked() {
                                    actions.clear_hdri = true;
                                }
                            });
                            if let Some(name) = &self.custom_hdri_label {
                                ui.label(
                                    egui::RichText::new(format!("HDRI: {name}"))
                                        .small()
                                        .color(palette.text_muted),
                                );
                            }
                            if env_changed {
                                actions
                                    .prev_state
                                    .get_or_insert_with(|| self.state.clone());
                                self.state.env = next_env;
                            }

                            section_header(ui, palette, "Viewport");
                            property_row(ui, palette, "Quality", |ui| {
                                egui::ComboBox::from_id_salt("miro_quality_combo")
                                    .selected_text(self.settings.quality.label())
                                    .show_ui(ui, |ui| {
                                        for q in QualityLevel::ALL {
                                            if ui
                                                .selectable_value(
                                                    &mut self.settings.quality,
                                                    q,
                                                    q.label(),
                                                )
                                                .changed()
                                            {
                                                self.settings_dirty = true;
                                                self.renderer.reset_accumulation();
                                            }
                                        }
                                    });
                            });
                            ui.checkbox(&mut self.camera.auto_rotate, "Turntable (R)");
                            labeled_slider(
                                ui,
                                palette,
                                "Speed",
                                &mut self.camera.auto_rotate_speed_deg_s,
                                -60.0..=60.0,
                                "deg/s",
                            );
                        });
                    });
            }

            // Bottom dock: Console & Batch queue
            if self.show_bottom {
                egui::Panel::bottom("miro_bottom_panel")
                    .resizable(true)
                    .default_size(110.0)
                    .min_size(72.0)
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.selectable_value(&mut self.bottom_tab, BottomTab::Console, "Console");
                            ui.selectable_value(
                                &mut self.bottom_tab,
                                BottomTab::Queue,
                                "Batch queue",
                            );
                            if let Some(pending) = &self.pending_load {
                                ui.separator();
                                ui.add(
                                    egui::ProgressBar::new(pending.progress)
                                        .desired_width(140.0)
                                        .text(&pending.stage),
                                );
                                if ui.small_button("Cancel").clicked() {
                                    pending.cancel.store(true, Ordering::Relaxed);
                                }
                            }
                        });
                        ui.separator();
                        match self.bottom_tab {
                            BottomTab::Console => {
                                egui::ScrollArea::vertical()
                                    .stick_to_bottom(true)
                                    .show(ui, |ui| {
                                        for line in &self.console_lines {
                                            ui.monospace(line);
                                        }
                                    });
                            }
                            BottomTab::Queue => {
                                ui.horizontal(|ui| {
                                    if ui.small_button("Add 5 angles").clicked() {
                                        actions.batch_add_angles = true;
                                    }
                                    if !self.batch_running {
                                        if ui.small_button("Start").clicked() {
                                            actions.batch_start = true;
                                        }
                                    } else {
                                        let paused = self.batch_control.paused.load(Ordering::Relaxed);
                                        if ui
                                            .small_button(if paused { "Resume" } else { "Pause" })
                                            .clicked()
                                        {
                                            self.batch_control
                                                .paused
                                                .store(!paused, Ordering::Relaxed);
                                        }
                                        if ui.small_button("Cancel").clicked() {
                                            self.batch_control
                                                .cancel
                                                .store(true, Ordering::Relaxed);
                                        }
                                    }
                                    if ui.small_button("Dry run").clicked() {
                                        actions.batch_dry_run = true;
                                    }
                                    if ui.small_button("Load saved").clicked() {
                                        actions.batch_resume = true;
                                    }
                                    if ui.small_button("Clear done").clicked() {
                                        actions.batch_clear_done = true;
                                    }
                                    ui.checkbox(&mut self.batch_skip_existing, "Skip existing");
                                    ui.checkbox(&mut self.batch_overnight, "Overnight");
                                });
                                ui.separator();
                                if self.batch_jobs.is_empty() {
                                    ui.label(
                                        egui::RichText::new("No batch jobs queued. Click Add 5 angles to queue the current model.")
                                            .color(palette.text_muted),
                                    );
                                } else {
                                    egui::ScrollArea::vertical().show(ui, |ui| {
                                        for job in &self.batch_jobs {
                                            let (st, prog) = self
                                                .batch_states
                                                .get(&job.id)
                                                .cloned()
                                                .unwrap_or((JobState::Waiting, 0.0));
                                            ui.horizontal(|ui| {
                                                ui.monospace(&job.id);
                                                ui.label(format!(
                                                    "{} · {} · {}x{}",
                                                    job.project_name,
                                                    job.angle.slug(),
                                                    job.width,
                                                    job.height
                                                ));
                                                ui.add(
                                                    egui::ProgressBar::new(prog)
                                                        .desired_width(120.0),
                                                );
                                                ui.label(
                                                    egui::RichText::new(st.display_text())
                                                        .color(palette.text_muted),
                                                );
                                            });
                                        }
                                    });
                                }
                            }
                        }
                    });
            }

            // Central 3D viewport
            egui::CentralPanel::default()
                .frame(egui::Frame::NONE.fill(palette.canvas))
                .show(ui, |ui| {
                    let avail = ui.available_size();
                    let ppp = ui.ctx().pixels_per_point();
                    let scale = self.settings.quality.resolution_scale();
                    viewport_px = (
                        ((avail.x * ppp * scale).round() as u32).clamp(64, 4096),
                        ((avail.y * ppp * scale).round() as u32).clamp(64, 4096),
                    );
                    self.viewport_aspect = (avail.x / avail.y.max(1.0)).max(0.05);

                    let (rect, resp) =
                        ui.allocate_exact_size(avail, egui::Sense::click_and_drag());

                    if resp.dragged_by(egui::PointerButton::Primary) {
                        let d = resp.drag_delta();
                        self.camera.orbit(d.x, d.y);
                        self.renderer.reset_accumulation();
                    } else if resp.dragged_by(egui::PointerButton::Secondary)
                        || resp.dragged_by(egui::PointerButton::Middle)
                    {
                        let d = resp.drag_delta();
                        self.camera.pan(d.x, d.y);
                        self.renderer.reset_accumulation();
                    }
                    if resp.double_clicked() {
                        self.camera.focus_bounds(
                            self.scene.bounds_mm,
                            platform::prefers_reduced_motion(),
                        );
                        self.renderer.reset_accumulation();
                    } else if resp.clicked() {
                        if let Some(pos) = resp.interact_pointer_pos() {
                            let u = (pos.x - rect.left()) / rect.width().max(1.0);
                            let v = (pos.y - rect.top()) / rect.height().max(1.0);
                            actions.viewport_click = Some((u, v));
                        }
                    }
                    if resp.hovered() {
                        let scroll = ui.input(|i| i.smooth_scroll_delta.y);
                        if scroll.abs() > 0.01 {
                            self.camera.zoom(scroll * 0.06);
                            self.renderer.reset_accumulation();
                        }
                    }

                    if let Some(tex_ids) = self.viewport_tex_ids {
                        ui.painter().image(
                            tex_ids[self.viewport_active_idx],
                            rect,
                            egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                            egui::Color32::WHITE,
                        );
                    }

                    draw_orientation_gizmo(ui, rect, self.camera.yaw, self.camera.pitch);

                    // Project 3D annotation pin markers over the viewport.
                    for ann in &self.annotations {
                        if let Some([u, v]) = self
                            .camera
                            .world_to_viewport(self.viewport_aspect, glam::Vec3::from_array(ann.position))
                        {
                            if (0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v) {
                                let p = egui::pos2(
                                    rect.left() + u * rect.width(),
                                    rect.top() + v * rect.height(),
                                );
                                let pin_rect = egui::Rect::from_center_size(p, egui::vec2(18.0, 18.0));
                                let resp = ui.allocate_rect(pin_rect, egui::Sense::click());
                                ui.painter().circle_filled(p, 8.5, palette.accent);
                                ui.painter().circle_stroke(p, 8.5, egui::Stroke::new(1.0, palette.canvas));
                                ui.painter().text(
                                    p,
                                    egui::Align2::CENTER_CENTER,
                                    format!("{}", ann.id),
                                    egui::FontId::monospace(10.0),
                                    palette.canvas,
                                );
                                if resp.on_hover_text(format!("{} ({})", ann.text, ann.author)).clicked() {
                                    actions.fly_to = Some(ann.clone());
                                }
                            }
                        }
                    }

                    if self.settings.show_stats {
                        let fps = if self.frame_ms_avg > 0.0 {
                            1000.0 / self.frame_ms_avg
                        } else {
                            0.0
                        };
                        let text = format!(
                            "{:.0} fps · {:.1} ms · {} tris · {} draws · sample {}/{}",
                            fps,
                            self.frame_ms_avg,
                            self.scene.triangle_count(),
                            self.renderer.last_draw_calls(),
                            self.renderer.accum_samples(),
                            self.settings.quality.max_accumulation_samples()
                        );
                        ui.painter().text(
                            egui::pos2(rect.left() + SPACE_SM, rect.top() + SPACE_SM),
                            egui::Align2::LEFT_TOP,
                            text,
                            egui::FontId::monospace(11.0),
                            palette.text_muted,
                        );
                    }
                });

            // Import modal (native dialog button + built-in fallback file browser)
            if self.show_import_dialog {
                egui::Window::new("Import model")
                    .collapsible(false)
                    .resizable(true)
                    .default_width(420.0)
                    .show(ui.ctx(), |ui| {
                        ui.label("Supported formats: .glb, .gltf, .obj, .stl, .ply (or drag onto window).");
                        ui.add_space(SPACE_XS);
                        ui.horizontal(|ui| {
                            if ui.small_button("Up").clicked() {
                                if let Some(parent) = self.import_browse_dir.parent() {
                                    self.import_browse_dir = parent.to_path_buf();
                                }
                            }
                            if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
                                if ui.small_button("Home").clicked() {
                                    self.import_browse_dir = home.clone();
                                }
                                let docs = home.join("Documents");
                                if docs.is_dir() && ui.small_button("Documents").clicked() {
                                    self.import_browse_dir = docs;
                                }
                                let dl = home.join("Downloads");
                                if dl.is_dir() && ui.small_button("Downloads").clicked() {
                                    self.import_browse_dir = dl;
                                }
                            }
                        });
                        ui.label(
                            egui::RichText::new(self.import_browse_dir.display().to_string())
                                .small()
                                .color(palette.text_muted),
                        );
                        egui::ScrollArea::vertical()
                            .max_height(180.0)
                            .show(ui, |ui| {
                                if let Ok(rd) = std::fs::read_dir(&self.import_browse_dir) {
                                    let mut dirs = Vec::new();
                                    let mut files = Vec::new();
                                    for entry in rd.flatten() {
                                        let p = entry.path();
                                        let name = entry.file_name().to_string_lossy().into_owned();
                                        if name.starts_with('.') {
                                            continue;
                                        }
                                        if p.is_dir() {
                                            dirs.push((name, p));
                                        } else {
                                            let ext = p
                                                .extension()
                                                .and_then(|e| e.to_str())
                                                .map(|s| s.to_ascii_lowercase());
                                            if matches!(
                                                ext.as_deref(),
                                                Some("glb" | "gltf" | "obj" | "stl" | "ply")
                                            ) {
                                                files.push((name, p));
                                            }
                                        }
                                    }
                                    dirs.sort_by_key(|a| a.0.to_lowercase());
                                    files.sort_by_key(|a| a.0.to_lowercase());
                                    for (name, p) in dirs {
                                        if ui.selectable_label(false, format!("[dir] {name}")).clicked() {
                                            self.import_browse_dir = p;
                                        }
                                    }
                                    for (name, p) in files {
                                        if ui.selectable_label(false, name).clicked() {
                                            actions.import_path = Some(p);
                                            self.show_import_dialog = false;
                                        }
                                    }
                                }
                            });
                        ui.add_space(SPACE_XS);
                        ui.text_edit_singleline(&mut self.import_path_input);
                        ui.horizontal(|ui| {
                            if ui
                                .add_enabled(
                                    self.pending_picker.is_none(),
                                    egui::Button::new("System browse..."),
                                )
                                .clicked()
                            {
                                actions.browse_import = true;
                            }
                            if ui.button("Import").clicked() && !self.import_path_input.trim().is_empty() {
                                actions.import_path =
                                    Some(PathBuf::from(self.import_path_input.trim()));
                                self.show_import_dialog = false;
                            }
                            if ui.button("Close").clicked() {
                                self.show_import_dialog = false;
                            }
                        });
                    });
            }

            // Export modal
            if self.show_export_dialog {
                egui::Window::new("Export render")
                    .collapsible(false)
                    .resizable(false)
                    .show(ui.ctx(), |ui| {
                        property_row(ui, palette, "Format", |ui| {
                            egui::ComboBox::from_id_salt("exp_fmt")
                                .selected_text(self.export_format.label())
                                .show_ui(ui, |ui| {
                                    for f in [ExportFormat::Png, ExportFormat::Jpeg, ExportFormat::Webp] {
                                        ui.selectable_value(&mut self.export_format, f, f.label());
                                    }
                                });
                        });
                        property_row(ui, palette, "Width", |ui| {
                            ui.add(egui::DragValue::new(&mut self.export_width).range(256..=8192).suffix(" px"));
                        });
                        property_row(ui, palette, "Height", |ui| {
                            ui.add(egui::DragValue::new(&mut self.export_height).range(256..=8192).suffix(" px"));
                        });
                        ui.checkbox(&mut self.export_transparent, "Transparent background (PNG)");
                        property_row(ui, palette, "Turntable", |ui| {
                            ui.add(egui::DragValue::new(&mut self.export_turntable_frames).range(6..=180).suffix(" frames"));
                        });
                        ui.horizontal(|ui| {
                            if ui.button("Render still").clicked() {
                                actions.custom_screenshot = true;
                            }
                            if ui.button("Render 360").clicked() {
                                actions.turntable = true;
                            }
                            if ui.button("Close").clicked() {
                                self.show_export_dialog = false;
                            }
                        });
                    });
            }

            // Settings & cache modal
            if self.show_settings_dialog {
                let adapter = self.renderer.adapter_info();
                egui::Window::new("Settings and cache")
                    .collapsible(false)
                    .resizable(false)
                    .show(ui.ctx(), |ui| {
                        section_header(ui, palette, "GPU");
                        property_row(ui, palette, "Adapter", |ui| {
                            ui.label(&adapter.name);
                        });
                        property_row(ui, palette, "Backend", |ui| {
                            ui.label(&adapter.backend);
                        });
                        property_row(ui, palette, "Type", |ui| {
                            ui.label(&adapter.device_type);
                        });
                        section_header(ui, palette, "Interface");
                        if labeled_slider(ui, palette, "UI scale", &mut self.settings.ui_scale, 0.75..=1.75, "x").changed() {
                            self.egui_ctx.set_zoom_factor(self.settings.ui_scale);
                            self.settings_dirty = true;
                        }
                        property_row(ui, palette, "Author", |ui| {
                            if ui.text_edit_singleline(&mut self.settings.author_name).changed() {
                                self.settings_dirty = true;
                            }
                        });
                        section_header(ui, palette, "Cache");
                        if let Some(store) = self.store.as_ref() {
                            if let Ok(stats) = store.cache_stats(self.settings.cache_budget_bytes) {
                                property_row(ui, palette, "Used", |ui| {
                                    ui.monospace(format!(
                                        "{:.1} MiB ({} entries)",
                                        stats.total_bytes as f64 / (1024.0 * 1024.0),
                                        stats.entry_count
                                    ));
                                });
                                for (cat, bytes) in stats.by_category {
                                    property_row(ui, palette, &cat, |ui| {
                                        ui.monospace(format!("{:.1} MiB", bytes as f64 / (1024.0 * 1024.0)));
                                    });
                                }
                            }
                        }
                        let mut budget_gb = self.settings.cache_budget_bytes as f32 / (1024.0 * 1024.0 * 1024.0);
                        if labeled_slider(ui, palette, "Budget", &mut budget_gb, 0.5..=20.0, "GiB").changed() {
                            self.settings.cache_budget_bytes = (budget_gb as f64 * 1024.0 * 1024.0 * 1024.0) as u64;
                            self.settings_dirty = true;
                        }
                        ui.horizontal(|ui| {
                            if ui.button("Clear cache").clicked() {
                                actions.clear_cache = true;
                            }
                            if ui.button("Close").clicked() {
                                self.show_settings_dialog = false;
                            }
                        });
                    });
            }
        });

        self.apply_actions(actions);

        // Render the 3D viewport into its offscreen ping-pong textures and register with egui
        let (views, active_idx, recreated) = self.renderer.render_viewport(
            viewport_px.0,
            viewport_px.1,
            &self.camera,
            &self.state.env,
            self.settings.quality,
        );
        self.viewport_active_idx = active_idx;
        match (self.viewport_tex_ids, recreated) {
            (None, _) => {
                let id0 = self.egui_renderer.register_native_texture(
                    &self.device,
                    views[0],
                    wgpu::FilterMode::Linear,
                );
                let id1 = self.egui_renderer.register_native_texture(
                    &self.device,
                    views[1],
                    wgpu::FilterMode::Linear,
                );
                self.viewport_tex_ids = Some([id0, id1]);
            }
            (Some(ids), true) => {
                self.egui_renderer.update_egui_texture_from_wgpu_texture(
                    &self.device,
                    views[0],
                    wgpu::FilterMode::Linear,
                    ids[0],
                );
                self.egui_renderer.update_egui_texture_from_wgpu_texture(
                    &self.device,
                    views[1],
                    wgpu::FilterMode::Linear,
                    ids[1],
                );
            }
            _ => {}
        }

        // Paint egui onto the swapchain surface
        self.egui_state
            .handle_platform_output(self.window.as_ref(), full_output.platform_output);
        let paint_jobs = self
            .egui_ctx
            .tessellate(full_output.shapes, full_output.pixels_per_point);
        let mut textures_delta = full_output.textures_delta;
        for (id, deltas) in textures_delta.set.drain() {
            for delta in deltas {
                self.egui_renderer
                    .update_texture(&self.device, &self.queue, id, &delta);
            }
        }
        let free_ids = std::mem::take(&mut textures_delta.free);

        let screen_desc = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.surface_config.width, self.surface_config.height],
            pixels_per_point: full_output.pixels_per_point,
        };

        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f) => f,
            wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
            wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated => {
                for id in &free_ids {
                    self.egui_renderer.free_texture(id);
                }
                self.surface.configure(&self.device, &self.surface_config);
                return;
            }
            _ => {
                for id in &free_ids {
                    self.egui_renderer.free_texture(id);
                }
                return;
            }
        };
        let swap_view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("miro_ui_encoder"),
            });
        self.egui_renderer
            .update_buffers(&self.device, &self.queue, &mut encoder, &paint_jobs, &screen_desc);

        {
            let mut pass = encoder
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("miro_ui_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &swap_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                })
                .forget_lifetime();
            self.egui_renderer.render(&mut pass, &paint_jobs, &screen_desc);
        }

        self.queue.submit(Some(encoder.finish()));
        self.queue.present(frame);

        for id in &free_ids {
            self.egui_renderer.free_texture(id);
        }
    }

    fn apply_actions(&mut self, actions: DeferredActions) {
        if let Some(prev) = actions.prev_state {
            self.commit_edit(prev);
        }
        if let Some((mesh_id, new_role)) = actions.role_change {
            let prev = self.state.clone();
            if let Some(mesh) = self.scene.meshes.iter_mut().find(|m| m.id == mesh_id) {
                mesh.role = new_role;
            }
            self.state.roles.insert(mesh_id.clone(), new_role);
            let preset = match new_role {
                MeshRole::Gem => find_preset("diamond", &self.metal_presets, &self.gem_presets),
                _ => find_preset("yellow_gold_18k", &self.metal_presets, &self.gem_presets),
            };
            if let Some(p) = preset {
                self.state.materials.insert(mesh_id, p);
            }
            self.commit_edit(prev);
        }
        if let Some((u, v)) = actions.viewport_click {
            let (origin, dir) = ray_from_viewport(&self.camera, self.viewport_aspect, u, v);
            if let Some(hit) = pick_scene(&self.scene, origin, dir) {
                self.selected_mesh_id = Some(hit.mesh_id.clone());
                self.needs_material_sync = true;
                if self.pin_comment_mode {
                    let id = self.annotations.iter().map(|a| a.id).max().unwrap_or(0) + 1;
                    let text = if self.new_note_text.trim().is_empty() {
                        format!("Note on {}", hit.mesh_id)
                    } else {
                        self.new_note_text.trim().to_string()
                    };
                    let author = if self.settings.author_name.trim().is_empty() {
                        "local".into()
                    } else {
                        self.settings.author_name.trim().to_string()
                    };
                    self.annotations.push(Annotation {
                        id,
                        mesh_id: hit.mesh_id,
                        position: hit.position.to_array(),
                        normal: hit.normal.to_array(),
                        camera_yaw: self.camera.yaw,
                        camera_pitch: self.camera.pitch,
                        camera_distance: self.camera.distance,
                        camera_target: self.camera.target.to_array(),
                        author,
                        timestamp: unix_now(),
                        text,
                    });
                    self.new_note_text.clear();
                    self.pin_comment_mode = false;
                    self.persist_active_annotations();
                }
            }
        }
        if let Some((id, text)) = actions.edit_note {
            if let Some(ann) = self.annotations.iter_mut().find(|a| a.id == id) {
                ann.text = text;
            }
            self.persist_active_annotations();
        }
        if let Some(id) = actions.delete_note {
            self.annotations.retain(|a| a.id != id);
            self.persist_active_annotations();
        }
        if let Some(ann) = actions.fly_to {
            self.camera.goal_yaw = ann.camera_yaw;
            self.camera.goal_pitch = ann.camera_pitch;
            self.camera.goal_distance = ann.camera_distance;
            self.camera.goal_target = glam::Vec3::from_array(ann.camera_target);
            self.renderer.reset_accumulation();
        }
        if let Some(name) = actions.save_variant {
            let assignments = self.build_project_config().meshes;
            self.variants.push(Variant { name, assignments });
        }
        if let Some(idx) = actions.apply_variant {
            if let Some(var) = self.variants.get(idx).cloned() {
                let prev = self.state.clone();
                let from = self.state.materials.clone();
                for a in var.assignments {
                    if let Some(p) =
                        find_preset(&a.material_preset_id, &self.metal_presets, &self.gem_presets)
                    {
                        self.state.materials.insert(a.mesh_id, p);
                    }
                }
                if !platform::prefers_reduced_motion() {
                    self.variant_transition = Some(VariantTransition {
                        from,
                        to: self.state.materials.clone(),
                        start: Instant::now(),
                        duration_sec: 0.14,
                    });
                }
                self.commit_edit(prev);
            }
        }
        if let Some(idx) = actions.delete_variant {
            if idx < self.variants.len() {
                self.variants.remove(idx);
            }
        }
        if actions.rebuild_piece {
            self.rebuild_configured_piece();
        }
        if actions.browse_import {
            self.begin_open_picker(PickerAction::ImportModel, "Import 3D model");
        }
        if actions.export_stl {
            self.begin_save_picker(PickerAction::ExportStl, "Export STL", "model.stl");
        }
        if actions.export_csv {
            self.begin_save_picker(PickerAction::ExportCsv, "Export stone list CSV", "stones.csv");
        }
        if actions.import_profile {
            self.begin_open_picker(PickerAction::ImportProfile, "Import SVG or DXF profile");
        }
        if actions.batch_add_angles {
            self.enqueue_multi_angle_batch();
        }
        if actions.batch_start {
            self.start_batch();
        }
        if actions.batch_dry_run {
            let est = estimate_batch(&self.batch_jobs);
            self.log(format!(
                "Batch dry run: {} job(s), est. {:.1}s, est. {:.1} MiB",
                est.job_count,
                est.estimated_seconds,
                est.estimated_bytes as f64 / (1024.0 * 1024.0)
            ));
        }
        if actions.batch_resume {
            self.resume_persisted_batch();
        }
        if actions.batch_clear_done {
            self.batch_jobs.retain(|j| {
                !matches!(
                    self.batch_states.get(&j.id).map(|(s, _)| s),
                    Some(JobState::Done | JobState::Skipped)
                )
            });
            if let Some(store) = self.store.as_ref() {
                let _ = store.clear_batch_jobs(true);
            }
        }
        if actions.load_hdri {
            self.begin_open_picker(PickerAction::LoadHdri, "Load HDRI environment (.hdr)");
        }
        if actions.clear_hdri {
            self.renderer.clear_custom_hdri();
            self.custom_hdri_label = None;
            self.log("Cleared custom HDRI; using studio preset.");
        }
        if actions.reset_layout {
            self.reset_layout();
        }
        if actions.toggle_theme {
            self.settings.theme = match self.settings.theme {
                ThemeMode::Dark => ThemeMode::Light,
                ThemeMode::Light => ThemeMode::Dark,
            };
            self.settings_dirty = true;
            apply_theme(&self.egui_ctx, self.settings.theme);
        }
        if actions.focus {
            self.camera
                .focus_bounds(self.scene.bounds_mm, platform::prefers_reduced_motion());
            self.renderer.reset_accumulation();
        }
        if actions.undo {
            self.do_undo();
        }
        if actions.redo {
            self.do_redo();
        }
        if actions.quick_screenshot {
            self.capture_screenshot(1280, 720, ExportFormat::Png, false);
        }
        if actions.custom_screenshot {
            self.capture_screenshot(
                self.export_width,
                self.export_height,
                self.export_format,
                self.export_transparent,
            );
        }
        if actions.turntable {
            self.export_turntable();
        }
        if actions.export_glb {
            self.begin_save_picker(PickerAction::ExportGlb, "Export GLB", "model.glb");
        }
        if actions.export_showcase {
            let out = PathBuf::from("exports/showcase");
            let cfg = self.build_project_config();
            match export_showcase_folder(&out, &self.scene, &cfg, &self.state.materials) {
                Ok(()) => self.log(format!("Exported showcase folder to {}", out.display())),
                Err(err) => self.log(format!("Showcase export failed: {err}")),
            }
        }
        if actions.save_config {
            self.begin_save_picker(PickerAction::SaveConfig, "Save config JSON", "miro-config.json");
        }
        if actions.load_config {
            self.begin_open_picker(PickerAction::LoadConfig, "Load config JSON");
        }
        if actions.save_notes {
            self.begin_save_picker(PickerAction::SaveNotes, "Save annotations JSON", "annotations.json");
        }
        if actions.load_notes {
            self.begin_open_picker(PickerAction::LoadNotes, "Load annotations JSON");
        }
        if let Some((id, path, cfg_json)) = actions.open_library {
            self.pending_open_config = Some((id, cfg_json));
            self.start_import(path);
        } else if let Some(p) = actions.import_path {
            self.pending_open_config = None;
            self.start_import(p);
        }
        let mut pending_logs: Vec<String> = Vec::new();
        let mut deferred_backup = false;
        let mut deferred_restore = false;
        if let Some(store) = self.store.as_ref() {
            if let Some((id, fav)) = actions.lib_fav {
                let _ = store.set_favorite(id, fav);
                self.library_dirty = true;
            }
            if let Some(id) = actions.lib_dup {
                let _ = store.duplicate_model(id);
                self.library_dirty = true;
            }
            if let Some((id, title)) = actions.lib_rename {
                let _ = store.rename_model(id, &title);
                self.library_dirty = true;
            }
            if let Some((id, tags)) = actions.lib_tags {
                let _ = store.update_model_tags(id, &tags);
                self.library_dirty = true;
            }
            if let Some(id) = actions.lib_delete {
                let _ = store.delete_model(id);
                self.library_thumbs.remove(&id);
                let _ = std::fs::remove_file(self.cache_dir.join(format!("thumbs/{id}.png")));
                if self.active_library_id == Some(id) {
                    self.active_library_id = None;
                }
                self.library_dirty = true;
            }
            if actions.backup_library {
                deferred_backup = true;
            }
            if actions.restore_library {
                deferred_restore = true;
            }
            if actions.clear_cache {
                match store.clear_cache(&self.cache_dir) {
                    Ok(()) => pending_logs.push("Cleared runtime cache.".into()),
                    Err(err) => pending_logs.push(format!("Clear cache failed: {err}")),
                }
            }
        }
        if deferred_backup {
            self.begin_save_picker(PickerAction::BackupLibrary, "Backup library", "library-backup.zip");
        }
        if deferred_restore {
            self.begin_open_picker(PickerAction::RestoreLibrary, "Restore library backup");
        }
        for line in pending_logs {
            self.log(line);
        }
    }
}

#[derive(Default)]
struct DeferredActions {
    prev_state: Option<EditableState>,
    role_change: Option<(String, MeshRole)>,
    viewport_click: Option<(f32, f32)>,
    fly_to: Option<Annotation>,
    edit_note: Option<(u64, String)>,
    delete_note: Option<u64>,
    save_variant: Option<String>,
    apply_variant: Option<usize>,
    delete_variant: Option<usize>,
    load_hdri: bool,
    clear_hdri: bool,
    browse_import: bool,
    rebuild_piece: bool,
    export_stl: bool,
    export_csv: bool,
    import_profile: bool,
    batch_add_angles: bool,
    batch_start: bool,
    batch_dry_run: bool,
    batch_resume: bool,
    batch_clear_done: bool,
    reset_layout: bool,
    toggle_theme: bool,
    focus: bool,
    undo: bool,
    redo: bool,
    quick_screenshot: bool,
    custom_screenshot: bool,
    turntable: bool,
    export_glb: bool,
    export_showcase: bool,
    save_config: bool,
    load_config: bool,
    save_notes: bool,
    load_notes: bool,
    import_path: Option<PathBuf>,
    open_library: Option<(i64, PathBuf, String)>,
    lib_fav: Option<(i64, bool)>,
    lib_dup: Option<i64>,
    lib_rename: Option<(i64, String)>,
    lib_tags: Option<(i64, String)>,
    lib_delete: Option<i64>,
    backup_library: bool,
    restore_library: bool,
    clear_cache: bool,
}

fn default_materials_for_scene(
    scene: &Scene,
    metals: &[MaterialPreset],
    gems: &[MaterialPreset],
) -> HashMap<String, MaterialPreset> {
    let default_metal = find_preset("yellow_gold_18k", metals, gems).expect("yellow gold preset");
    let default_gem = find_preset("diamond", metals, gems).expect("diamond preset");
    let mut materials = HashMap::new();
    for mesh in &scene.meshes {
        let p = match mesh.role {
            MeshRole::Gem => default_gem.clone(),
            _ => default_metal.clone(),
        };
        materials.insert(mesh.id.clone(), p);
    }
    materials
}

fn roles_for_scene(scene: &Scene) -> HashMap<String, MeshRole> {
    scene
        .meshes
        .iter()
        .map(|m| (m.id.clone(), m.role))
        .collect()
}

fn linear_to_srgb_f32(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

fn srgb_to_linear_f32(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn format_date(unix_secs: u64) -> String {
    // Civil date from Unix epoch (Howard Hinnant's algorithm, no extra crate).
    let days = (unix_secs / 86_400) as i64;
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

fn load_optional_bundled_font(ctx: &egui::Context) {
    let dir = Path::new("assets/fonts");
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        let ext = p
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase());
        if matches!(ext.as_deref(), Some("ttf") | Some("otf")) {
            if let Ok(bytes) = std::fs::read(&p) {
                let mut fonts = egui::FontDefinitions::default();
                fonts.font_data.insert(
                    "miro_ui".into(),
                    std::sync::Arc::new(egui::FontData::from_owned(bytes)),
                );
                if let Some(fam) = fonts.families.get_mut(&egui::FontFamily::Proportional) {
                    fam.insert(0, "miro_ui".into());
                }
                ctx.set_fonts(fonts);
                break;
            }
        }
    }
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

struct AppRunner {
    app: Option<MiroApp>,
    ctrl_held: bool,
}

impl ApplicationHandler for AppRunner {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.app.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title("Miro")
            .with_inner_size(LogicalSize::new(1400.0, 860.0))
            .with_min_inner_size(LogicalSize::new(900.0, 600.0));
        let window = Arc::new(event_loop.create_window(attrs).expect("create window"));
        match MiroApp::new(window) {
            Ok(app) => self.app = Some(app),
            Err(err) => {
                eprintln!("Failed to initialize Miro: {err:#}");
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(app) = self.app.as_mut() else {
            return;
        };

        let response = app.egui_state.on_window_event(app.window.as_ref(), &event);
        if response.repaint {
            app.window.request_redraw();
        }

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::DroppedFile(path) => {
                app.start_import(path);
                app.window.request_redraw();
            }
            WindowEvent::ModifiersChanged(mods) => {
                self.ctrl_held = mods.state().control_key();
            }
            WindowEvent::KeyboardInput { event, .. }
                if event.state == ElementState::Pressed
                    && !app.egui_ctx.egui_wants_keyboard_input() =>
            {
                if let PhysicalKey::Code(code) = event.physical_key {
                    app.handle_shortcut(code, self.ctrl_held);
                }
            }
            WindowEvent::MouseInput {
                button: MouseButton::Left,
                ..
            } => {}
            WindowEvent::Resized(size) if size.width > 0 && size.height > 0 => {
                app.surface_config.width = size.width;
                app.surface_config.height = size.height;
                app.surface.configure(&app.device, &app.surface_config);
                app.window.request_redraw();
            }
            WindowEvent::RedrawRequested => {
                app.render_frame();
                if app.quit_requested {
                    app.save_settings_if_dirty();
                    event_loop.exit();
                    return;
                }
                if app.camera.auto_rotate
                    || app.pending_load.is_some()
                    || app.pending_picker.is_some()
                    || app.variant_transition.is_some()
                    || app.batch_running
                    || app.renderer.accum_samples() < app.settings.quality.max_accumulation_samples()
                {
                    app.window.request_redraw();
                }
            }
            _ => {}
        }
    }
}

fn run_headless_smoke(out_path: &str) -> Result<()> {
    let scene = build_sample_solitaire_ring();
    let mut renderer = MiroRenderer::new_headless()?;
    renderer.set_scene(&scene);
    let mut camera = CameraState::default();
    camera.focus_bounds(scene.bounds_mm, true);
    let env = EnvironmentSettings::default();
    let rgba = renderer.render_to_rgba(1280, 720, &camera, &env, QualityLevel::High, 8)?;
    let img = image::RgbaImage::from_raw(1280, 720, rgba).context("build RGBA image")?;
    img.save(out_path).with_context(|| format!("save {out_path}"))?;
    println!(
        "Rendered {out_path} ({} tris, adapter: {})",
        scene.triangle_count(),
        renderer.adapter_info().name
    );
    Ok(())
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("--render-check") {
        let path = args
            .get(1)
            .map(String::as_str)
            .unwrap_or("miro-render-check.png");
        return run_headless_smoke(path);
    }

    let event_loop = EventLoop::new().context("create event loop")?;
    let mut runner = AppRunner {
        app: None,
        ctrl_held: false,
    };
    event_loop.run_app(&mut runner).context("run event loop")?;
    Ok(())
}
