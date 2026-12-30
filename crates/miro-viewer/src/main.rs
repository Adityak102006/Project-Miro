use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use miro_core::{
    CameraState, MeshRole, QualityLevel, StudioPreset, Variant, find_default_preset,
};
use miro_render::{AdapterInfoSummary, EnvironmentSettings, MiroRenderer, block_on};
use miro_viewer::{ShowcaseBundle, load_showcase};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

struct ViewerState {
    renderer: MiroRenderer,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    // Drop window last so wgpu surface tears down before the window handle closes.
    window: Arc<Window>,
    bundle: ShowcaseBundle,
    camera: CameraState,
    env: EnvironmentSettings,
    variant_idx: Option<usize>,
    last_frame: Instant,
    dragging_left: bool,
    dragging_right: bool,
    last_cursor: Option<(f64, f64)>,
}

impl ViewerState {
    fn new(window: Arc<Window>, bundle: ShowcaseBundle) -> Result<Self, String> {
        let size = window.inner_size();
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let surface = instance
            .create_surface(window.clone())
            .map_err(|e| e.to_string())?;
        let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .map_err(|_| "no compatible GPU adapter found".to_string())?;

        let info = adapter.get_info();
        let adapter_info = AdapterInfoSummary {
            name: info.name,
            backend: format!("{:?}", info.backend),
            device_type: format!("{:?}", info.device_type),
        };
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("miro_viewer_device"),
            ..Default::default()
        }))
        .map_err(|e| e.to_string())?;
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

        let mut renderer = MiroRenderer::new(device.clone(), queue.clone(), adapter_info);
        renderer.set_scene(&bundle.scene);
        apply_config_materials(&mut renderer, &bundle);

        let mut camera = CameraState::default();
        camera.focus_bounds(bundle.scene.bounds_mm, true);
        let env = EnvironmentSettings {
            preset: bundle.env_preset,
            rotation_deg: bundle.config.environment_rotation_deg,
            intensity: bundle.config.environment_intensity,
            show_background: bundle.config.show_environment_background,
        };

        Ok(Self {
            window,
            surface,
            surface_config,
            device,
            queue,
            renderer,
            bundle,
            camera,
            env,
            variant_idx: None,
            last_frame: Instant::now(),
            dragging_left: false,
            dragging_right: false,
            last_cursor: None,
        })
    }

    fn apply_variant(&mut self, var: &Variant) {
        for a in &var.assignments {
            if let Some(p) = find_default_preset(&a.material_preset_id) {
                self.renderer.set_mesh_material(&a.mesh_id, &p, false);
            }
        }
        self.renderer.reset_accumulation();
    }

    fn redraw(&mut self) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32().clamp(0.0001, 0.25);
        self.last_frame = now;
        if self.camera.tick(dt, false) {
            self.renderer.reset_accumulation();
        }
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f)
            | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
            wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated => {
                self.surface.configure(&self.device, &self.surface_config);
                return;
            }
            _ => return,
        };
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        self.renderer.render_to_surface(
            &view,
            self.surface_config.format,
            self.surface_config.width,
            self.surface_config.height,
            &self.camera,
            &self.env,
            QualityLevel::High,
        );
        self.queue.present(frame);
        if self.camera.auto_rotate
            || self.renderer.accum_samples() < QualityLevel::High.max_accumulation_samples()
        {
            self.window.request_redraw();
        }
    }
}

fn apply_config_materials(renderer: &mut MiroRenderer, bundle: &ShowcaseBundle) {
    let default_metal = find_default_preset("yellow_gold_18k").expect("default metal");
    let default_gem = find_default_preset("diamond").expect("default gem");
    for mesh in &bundle.scene.meshes {
        let preset = bundle
            .config
            .meshes
            .iter()
            .find(|a| a.mesh_id == mesh.id)
            .and_then(|a| find_default_preset(&a.material_preset_id))
            .unwrap_or_else(|| match mesh.role {
                MeshRole::Gem => default_gem.clone(),
                _ => default_metal.clone(),
            });
        renderer.set_mesh_material(&mesh.id, &preset, false);
    }
}

struct Runner {
    target: Option<PathBuf>,
    state: Option<ViewerState>,
}

impl ApplicationHandler for Runner {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let bundle = match load_showcase(self.target.as_deref()) {
            Ok(b) => b,
            Err(err) => {
                eprintln!("miro-viewer: {err}");
                event_loop.exit();
                return;
            }
        };
        let title = if bundle.config.model_name.is_empty() {
            "Miro Viewer".to_string()
        } else {
            format!("Miro Viewer — {}", bundle.config.model_name)
        };
        let attrs = Window::default_attributes()
            .with_title(title)
            .with_inner_size(LogicalSize::new(1120.0, 720.0));
        let window = match event_loop.create_window(attrs) {
            Ok(w) => Arc::new(w),
            Err(err) => {
                eprintln!("miro-viewer: failed to create window: {err}");
                event_loop.exit();
                return;
            }
        };
        match ViewerState::new(window, bundle) {
            Ok(s) => self.state = Some(s),
            Err(err) => {
                eprintln!("miro-viewer: {err}");
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(s) = self.state.as_mut() else {
            return;
        };
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) if size.width > 0 && size.height > 0 => {
                s.surface_config.width = size.width;
                s.surface_config.height = size.height;
                s.surface.configure(&s.device, &s.surface_config);
                s.window.request_redraw();
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let pressed = state == ElementState::Pressed;
                match button {
                    MouseButton::Left => s.dragging_left = pressed,
                    MouseButton::Right | MouseButton::Middle => s.dragging_right = pressed,
                    _ => {}
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if let Some((lx, ly)) = s.last_cursor {
                    let dx = (position.x - lx) as f32;
                    let dy = (position.y - ly) as f32;
                    if s.dragging_left {
                        s.camera.orbit(dx, dy);
                        s.renderer.reset_accumulation();
                        s.window.request_redraw();
                    } else if s.dragging_right {
                        s.camera.pan(dx, dy);
                        s.renderer.reset_accumulation();
                        s.window.request_redraw();
                    }
                }
                s.last_cursor = Some((position.x, position.y));
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let y = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 * 0.05,
                };
                s.camera.zoom(y);
                s.renderer.reset_accumulation();
                s.window.request_redraw();
            }
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    match code {
                        KeyCode::KeyR => s.camera.auto_rotate = !s.camera.auto_rotate,
                        KeyCode::KeyF | KeyCode::Escape => {
                            s.camera.focus_bounds(s.bundle.scene.bounds_mm, false);
                            s.renderer.reset_accumulation();
                        }
                        KeyCode::KeyE => {
                            let idx = StudioPreset::ALL
                                .iter()
                                .position(|p| *p == s.env.preset)
                                .unwrap_or(0);
                            s.env.preset = StudioPreset::ALL[(idx + 1) % StudioPreset::ALL.len()];
                            s.renderer.reset_accumulation();
                        }
                        KeyCode::KeyV if !s.bundle.config.variants.is_empty() => {
                            let next = s
                                .variant_idx
                                .map(|i| (i + 1) % s.bundle.config.variants.len())
                                .unwrap_or(0);
                            s.variant_idx = Some(next);
                            let var = s.bundle.config.variants[next].clone();
                            s.apply_variant(&var);
                        }
                        _ => {}
                    }
                    s.window.request_redraw();
                }
            }
            WindowEvent::RedrawRequested => s.redraw(),
            _ => {}
        }
    }
}

fn main() {
    let target = std::env::args().nth(1).map(PathBuf::from);
    let event_loop = match EventLoop::new() {
        Ok(el) => el,
        Err(err) => {
            eprintln!("miro-viewer: failed to create event loop: {err}");
            return;
        }
    };
    let mut runner = Runner {
        target,
        state: None,
    };
    if let Err(err) = event_loop.run_app(&mut runner) {
        eprintln!("miro-viewer: {err}");
    }
}
