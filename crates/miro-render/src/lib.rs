//! wgpu renderer, procedural HDR studio IBL, PBR + gem shaders, and headless capture.

pub mod env;
mod shaders;

use std::collections::HashMap;
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};
use std::thread::{self, Thread};

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec4};
use miro_core::{
    CameraState, MaterialKind, MaterialPreset, MetalFinish, QualityLevel, Scene, StudioPreset,
    effective_roughness, find_default_preset,
};
use thiserror::Error;
use wgpu::util::DeviceExt;

#[derive(Debug, Error)]
pub enum RenderError {
    #[error("no compatible GPU adapter found")]
    NoAdapter,
    #[error("failed to request GPU device: {0}")]
    Device(String),
    #[error("buffer map failed: {0}")]
    BufferMap(String),
    #[error("renderer error: {0}")]
    Message(String),
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuVertex {
    position: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FrameUniforms {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    env_params: [f32; 4],
    bg_color: [f32; 4],
    floor_color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MaterialUniforms {
    base_color: [f32; 4],
    params: [f32; 4],
    flags: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AccumUniforms {
    blend: f32,
    _pad: [f32; 3],
}

/// Runtime info reported in the performance readout.
#[derive(Debug, Clone)]
pub struct AdapterInfoSummary {
    pub name: String,
    pub backend: String,
    pub device_type: String,
}

/// Environment settings passed into the renderer each frame.
#[derive(Debug, Clone, PartialEq)]
pub struct EnvironmentSettings {
    pub preset: StudioPreset,
    pub rotation_deg: f32,
    pub intensity: f32,
    pub show_background: bool,
}

impl Default for EnvironmentSettings {
    fn default() -> Self {
        Self {
            preset: StudioPreset::Softbox,
            rotation_deg: 0.0,
            intensity: 1.0,
            show_background: false,
        }
    }
}

struct GpuMesh {
    id: String,
    vertex_buf: wgpu::Buffer,
    index_buf: wgpu::Buffer,
    index_count: u32,
    material_buf: wgpu::Buffer,
    material_bg: wgpu::BindGroup,
}

struct RenderTargets {
    width: u32,
    height: u32,
    sample_count: u32,
    msaa_view: Option<wgpu::TextureView>,
    depth_view: wgpu::TextureView,
    current_view: wgpu::TextureView,
    accum_textures: [wgpu::Texture; 2],
    accum_views: [wgpu::TextureView; 2],
    accum_write_idx: usize,
}

struct CachedEnv {
    view: wgpu::TextureView,
    bg_color: [f32; 3],
    floor_color: [f32; 3],
    mip_count: u32,
}

/// Core 3D renderer used for both live egui viewport compositing and headless output.
pub struct MiroRenderer {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    adapter_info: AdapterInfoSummary,

    frame_bgl: wgpu::BindGroupLayout,
    mat_bgl: wgpu::BindGroupLayout,
    accum_bgl: wgpu::BindGroupLayout,

    frame_buf: wgpu::Buffer,
    env_sampler: wgpu::Sampler,
    linear_sampler: wgpu::Sampler,
    frame_bg: wgpu::BindGroup,

    accum_buf: wgpu::Buffer,
    accum_pipeline: wgpu::RenderPipeline,

    scene_shader: wgpu::ShaderModule,
    pipelines: HashMap<u32, (wgpu::RenderPipeline, wgpu::RenderPipeline)>,
    env_cache: HashMap<StudioPreset, CachedEnv>,
    active_env: StudioPreset,

    meshes: Vec<GpuMesh>,
    targets: Option<RenderTargets>,
    accum_samples: u32,
    last_draw_calls: usize,
}

impl MiroRenderer {
    pub fn new(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        adapter_info: AdapterInfoSummary,
    ) -> Self {
        let frame_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("miro_frame_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::Cube,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let mat_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("miro_mat_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let accum_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("miro_accum_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let frame_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("miro_frame_buf"),
            contents: bytemuck::bytes_of(&FrameUniforms {
                view_proj: Mat4::IDENTITY.to_cols_array_2d(),
                inv_view_proj: Mat4::IDENTITY.to_cols_array_2d(),
                camera_pos: [0.0, 12.0, 50.0, 1.0],
                env_params: [1.0, 0.0, 0.0, (env::ENV_MIP_COUNT - 1) as f32],
                bg_color: [0.04, 0.045, 0.055, 1.0],
                floor_color: [0.06, 0.064, 0.072, 1.0],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let env_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("miro_env_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("miro_linear_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let accum_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("miro_accum_buf"),
            contents: bytemuck::bytes_of(&AccumUniforms {
                blend: 1.0,
                _pad: [0.0; 3],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let scene_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("miro_scene_shader"),
            source: wgpu::ShaderSource::Wgsl(shaders::SCENE_SHADER.into()),
        });

        let accum_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("miro_accum_shader"),
            source: wgpu::ShaderSource::Wgsl(shaders::ACCUM_SHADER.into()),
        });

        let accum_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("miro_accum_pl_layout"),
            bind_group_layouts: &[Some(&accum_bgl)],
            immediate_size: 0,
        });

        let accum_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("miro_accum_pipeline"),
            layout: Some(&accum_pl_layout),
            vertex: wgpu::VertexState {
                module: &accum_shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &accum_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let mut env_cache = HashMap::new();
        let active_env = StudioPreset::Softbox;
        let cached = upload_cubemap(&device, &queue, active_env);
        let frame_bg = create_frame_bg(&device, &frame_bgl, &frame_buf, &cached.view, &env_sampler);
        env_cache.insert(active_env, cached);

        Self {
            device,
            queue,
            adapter_info,
            frame_bgl,
            mat_bgl,
            accum_bgl,
            frame_buf,
            env_sampler,
            linear_sampler,
            frame_bg,
            accum_buf,
            accum_pipeline,
            scene_shader,
            pipelines: HashMap::new(),
            env_cache,
            active_env,
            meshes: Vec::new(),
            targets: None,
            accum_samples: 0,
            last_draw_calls: 0,
        }
    }

    /// Create a standalone headless renderer preferring the discrete GPU.
    pub fn new_headless() -> Result<Self, RenderError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .map_err(|_| RenderError::NoAdapter)?;

        let info = adapter.get_info();
        let adapter_info = AdapterInfoSummary {
            name: info.name,
            backend: format!("{:?}", info.backend),
            device_type: format!("{:?}", info.device_type),
        };

        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("miro_headless_device"),
            ..Default::default()
        }))
        .map_err(|e| RenderError::Device(e.to_string()))?;

        Ok(Self::new(Arc::new(device), Arc::new(queue), adapter_info))
    }

    pub fn adapter_info(&self) -> &AdapterInfoSummary {
        &self.adapter_info
    }

    pub fn accum_samples(&self) -> u32 {
        self.accum_samples
    }

    pub fn last_draw_calls(&self) -> usize {
        self.last_draw_calls
    }

    pub fn set_scene(&mut self, scene: &Scene) {
        self.meshes.clear();
        let default_metal = find_default_preset("yellow_gold_18k").expect("default metal");
        let default_gem = find_default_preset("diamond").expect("default gem");

        for mesh in &scene.meshes {
            let gpu_verts: Vec<GpuVertex> = mesh
                .vertices
                .iter()
                .map(|v| GpuVertex {
                    position: v.position,
                    normal: v.normal,
                    uv: v.uv,
                })
                .collect();
            let vertex_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(&format!("miro_vb_{}", mesh.id)),
                    contents: bytemuck::cast_slice(&gpu_verts),
                    usage: wgpu::BufferUsages::VERTEX,
                });
            let index_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(&format!("miro_ib_{}", mesh.id)),
                    contents: bytemuck::cast_slice(&mesh.indices),
                    usage: wgpu::BufferUsages::INDEX,
                });

            let preset = match mesh.role {
                miro_core::MeshRole::Gem => &default_gem,
                _ => &default_metal,
            };
            let mat_uniform = build_material_uniform(preset, false);
            let material_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(&format!("miro_mb_{}", mesh.id)),
                    contents: bytemuck::bytes_of(&mat_uniform),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                });
            let material_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("miro_mbg_{}", mesh.id)),
                layout: &self.mat_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: material_buf.as_entire_binding(),
                }],
            });

            self.meshes.push(GpuMesh {
                id: mesh.id.clone(),
                vertex_buf,
                index_buf,
                index_count: mesh.indices.len() as u32,
                material_buf,
                material_bg,
            });
        }
        self.reset_accumulation();
    }

    pub fn set_mesh_material(&mut self, mesh_id: &str, preset: &MaterialPreset, selected: bool) {
        if let Some(m) = self.meshes.iter().find(|m| m.id == mesh_id) {
            let uniform = build_material_uniform(preset, selected);
            self.queue
                .write_buffer(&m.material_buf, 0, bytemuck::bytes_of(&uniform));
        }
    }

    pub fn reset_accumulation(&mut self) {
        self.accum_samples = 0;
    }

    fn ensure_env(&mut self, preset: StudioPreset) {
        if self.active_env == preset && self.env_cache.contains_key(&preset) {
            return;
        }
        if !self.env_cache.contains_key(&preset) {
            let cached = upload_cubemap(&self.device, &self.queue, preset);
            self.env_cache.insert(preset, cached);
        }
        let cached = &self.env_cache[&preset];
        self.frame_bg = create_frame_bg(
            &self.device,
            &self.frame_bgl,
            &self.frame_buf,
            &cached.view,
            &self.env_sampler,
        );
        self.active_env = preset;
        self.reset_accumulation();
    }

    fn ensure_pipelines(&mut self, sample_count: u32) {
        if self.pipelines.contains_key(&sample_count) {
            return;
        }
        let scene_pl_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("miro_scene_pl_layout"),
                bind_group_layouts: &[Some(&self.frame_bgl), Some(&self.mat_bgl)],
                immediate_size: 0,
            });
        let bg_pl_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("miro_bg_pl_layout"),
                bind_group_layouts: &[Some(&self.frame_bgl)],
                immediate_size: 0,
            });

        let scene_pipe = self
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("miro_scene_pipeline"),
                layout: Some(&scene_pl_layout),
                vertex: wgpu::VertexState {
                    module: &self.scene_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<GpuVertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2],
                    })],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &self.scene_shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: Some(wgpu::Face::Back),
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: sample_count,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                multiview_mask: None,
                cache: None,
            });

        let bg_pipe = self
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("miro_bg_pipeline"),
                layout: Some(&bg_pl_layout),
                vertex: wgpu::VertexState {
                    module: &self.scene_shader,
                    entry_point: Some("vs_fullscreen"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &self.scene_shader,
                    entry_point: Some("fs_bg"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::Always),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: sample_count,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                multiview_mask: None,
                cache: None,
            });

        self.pipelines.insert(sample_count, (scene_pipe, bg_pipe));
    }

    fn ensure_targets(&mut self, width: u32, height: u32, sample_count: u32) -> bool {
        let w = width.clamp(64, 4096);
        let h = height.clamp(64, 4096);
        if let Some(t) = &self.targets {
            if t.width == w && t.height == h && t.sample_count == sample_count {
                return false;
            }
        }
        let msaa_view = if sample_count > 1 {
            Some(
                self.device
                    .create_texture(&wgpu::TextureDescriptor {
                        label: Some("miro_msaa_color"),
                        size: wgpu::Extent3d {
                            width: w,
                            height: h,
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count,
                        dimension: wgpu::TextureDimension::D2,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                        view_formats: &[],
                    })
                    .create_view(&wgpu::TextureViewDescriptor::default()),
            )
        } else {
            None
        };

        let depth_view = self
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("miro_depth"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor::default());

        let current_view = self
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("miro_current_color"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor::default());

        let make_accum = |idx: usize| {
            self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some(&format!("miro_accum_{idx}")),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            })
        };
        let t0 = make_accum(0);
        let t1 = make_accum(1);
        let v0 = t0.create_view(&wgpu::TextureViewDescriptor::default());
        let v1 = t1.create_view(&wgpu::TextureViewDescriptor::default());

        self.targets = Some(RenderTargets {
            width: w,
            height: h,
            sample_count,
            msaa_view,
            depth_view,
            current_view,
            accum_textures: [t0, t1],
            accum_views: [v0, v1],
            accum_write_idx: 0,
        });
        self.accum_samples = 0;
        true
    }

    /// Render a frame (or accumulate one additional idle sample) and return both
    /// ping-pong output views, the index of the latest output view, and whether the
    /// textures were recreated (so egui should re-register both texture IDs).
    pub fn render_viewport(
        &mut self,
        width: u32,
        height: u32,
        camera: &CameraState,
        env: &EnvironmentSettings,
        quality: QualityLevel,
    ) -> ([&wgpu::TextureView; 2], usize, bool) {
        self.ensure_env(env.preset);
        let sample_count = quality.msaa_samples();
        self.ensure_pipelines(sample_count);
        let recreated = self.ensure_targets(width, height, sample_count);

        let max_samples = quality.max_accumulation_samples();
        if self.accum_samples < max_samples {
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("miro_viewport_encoder"),
                });
            self.encode_frame(&mut encoder, camera, env, quality);
            self.queue.submit(Some(encoder.finish()));
        }

        let t = self.targets.as_ref().expect("targets initialized");
        ([&t.accum_views[0], &t.accum_views[1]], t.accum_write_idx, recreated)
    }

    fn encode_frame(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        camera: &CameraState,
        env: &EnvironmentSettings,
        quality: QualityLevel,
    ) {
        self.encode_frame_ext(encoder, camera, env, quality, false, None);
    }

    fn encode_frame_ext(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        camera: &CameraState,
        env: &EnvironmentSettings,
        quality: QualityLevel,
        transparent_bg: bool,
        proj_override: Option<Mat4>,
    ) {
        let t = self.targets.as_ref().expect("targets initialized");
        let aspect = (t.width as f32) / (t.height as f32).max(1.0);
        let mut proj = proj_override.unwrap_or_else(|| camera.proj_matrix(aspect));

        if self.accum_samples > 0 && quality.max_accumulation_samples() > 1 {
            let jx = (halton(self.accum_samples + 1, 2) - 0.5) * 1.4 / (t.width as f32);
            let jy = (halton(self.accum_samples + 1, 3) - 0.5) * 1.4 / (t.height as f32);
            proj.col_mut(2).x += jx;
            proj.col_mut(2).y += jy;
        }

        let vp = proj * camera.view_matrix();
        let inv_vp = vp.inverse();
        let eye = camera.eye();
        let rot = env.rotation_deg.to_radians();
        let cached_env = &self.env_cache[&self.active_env];

        let frame_u = FrameUniforms {
            view_proj: vp.to_cols_array_2d(),
            inv_view_proj: inv_vp.to_cols_array_2d(),
            camera_pos: Vec4::from((eye, env.intensity)).to_array(),
            env_params: [
                rot.cos(),
                rot.sin(),
                if env.show_background { 1.0 } else { 0.0 },
                (cached_env.mip_count - 1) as f32,
            ],
            bg_color: [
                cached_env.bg_color[0],
                cached_env.bg_color[1],
                cached_env.bg_color[2],
                if transparent_bg { 0.0 } else { 1.0 },
            ],
            floor_color: [
                cached_env.floor_color[0],
                cached_env.floor_color[1],
                cached_env.floor_color[2],
                if quality.high_quality_gem() { 1.0 } else { 0.0 },
            ],
        };
        self.queue
            .write_buffer(&self.frame_buf, 0, bytemuck::bytes_of(&frame_u));

        let (scene_pipe, bg_pipe) = &self.pipelines[&t.sample_count];
        let (color_view, resolve_target) = match &t.msaa_view {
            Some(msaa) => (msaa, Some(&t.current_view)),
            None => (&t.current_view, None),
        };

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("miro_scene_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: color_view,
                    depth_slice: None,
                    resolve_target,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &t.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            pass.set_bind_group(0, &self.frame_bg, &[]);
            pass.set_pipeline(bg_pipe);
            pass.draw(0..3, 0..1);

            pass.set_pipeline(scene_pipe);
            for mesh in &self.meshes {
                pass.set_bind_group(1, &mesh.material_bg, &[]);
                pass.set_vertex_buffer(0, mesh.vertex_buf.slice(..));
                pass.set_index_buffer(mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..mesh.index_count, 0, 0..1);
            }
        }
        self.last_draw_calls = 1 + self.meshes.len();

        let prev_idx = t.accum_write_idx;
        let next_idx = 1 - prev_idx;
        let next_samples = self.accum_samples + 1;
        let blend = if next_samples <= 1 {
            1.0
        } else {
            1.0 / (next_samples as f32)
        };
        self.queue.write_buffer(
            &self.accum_buf,
            0,
            bytemuck::bytes_of(&AccumUniforms {
                blend,
                _pad: [0.0; 3],
            }),
        );

        let accum_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("miro_accum_bg"),
            layout: &self.accum_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.accum_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&t.current_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&t.accum_views[prev_idx]),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                },
            ],
        });

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("miro_accum_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &t.accum_views[next_idx],
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.accum_pipeline);
            pass.set_bind_group(0, &accum_bg, &[]);
            pass.draw(0..3, 0..1);
        }

        if let Some(targets) = self.targets.as_mut() {
            targets.accum_write_idx = next_idx;
        }
        self.accum_samples = next_samples;
    }

    /// Render the current scene headlessly to RGBA8 bytes (sRGB-encoded).
    pub fn render_to_rgba(
        &mut self,
        width: u32,
        height: u32,
        camera: &CameraState,
        env: &EnvironmentSettings,
        quality: QualityLevel,
        samples: u32,
    ) -> Result<Vec<u8>, RenderError> {
        self.render_to_rgba_ext(width, height, camera, env, quality, samples, false)
    }

    /// Render the current scene headlessly with optional transparent background.
    /// Automatically tiles resolutions above 2048 px on either axis to keep VRAM flat.
    #[allow(clippy::too_many_arguments)]
    pub fn render_to_rgba_ext(
        &mut self,
        width: u32,
        height: u32,
        camera: &CameraState,
        env: &EnvironmentSettings,
        quality: QualityLevel,
        samples: u32,
        transparent_bg: bool,
    ) -> Result<Vec<u8>, RenderError> {
        let max_tile = 2048u32;
        if width <= max_tile && height <= max_tile {
            return self.render_single_tile(
                width,
                height,
                camera,
                env,
                quality,
                samples,
                transparent_bg,
                None,
            );
        }

        let mut full = vec![0u8; (width as usize) * (height as usize) * 4];
        let full_aspect = (width as f32) / (height as f32).max(1.0);
        let mut ty = 0u32;
        while ty < height {
            let th = (height - ty).min(max_tile);
            let mut tx = 0u32;
            while tx < width {
                let tw = (width - tx).min(max_tile);
                let tile_proj = sub_frustum_proj(camera, full_aspect, width, height, tx, ty, tw, th);
                let tile = self.render_single_tile(
                    tw,
                    th,
                    camera,
                    env,
                    quality,
                    samples,
                    transparent_bg,
                    Some(tile_proj),
                )?;
                for row in 0..th {
                    let src = (row * tw * 4) as usize;
                    let dst = (((ty + row) * width + tx) * 4) as usize;
                    let len = (tw * 4) as usize;
                    full[dst..dst + len].copy_from_slice(&tile[src..src + len]);
                }
                tx += tw;
            }
            ty += th;
        }
        Ok(full)
    }

    #[allow(clippy::too_many_arguments)]
    fn render_single_tile(
        &mut self,
        width: u32,
        height: u32,
        camera: &CameraState,
        env: &EnvironmentSettings,
        quality: QualityLevel,
        samples: u32,
        transparent_bg: bool,
        proj_override: Option<Mat4>,
    ) -> Result<Vec<u8>, RenderError> {
        self.reset_accumulation();
        self.ensure_env(env.preset);
        let sample_count = quality.msaa_samples();
        self.ensure_pipelines(sample_count);
        self.ensure_targets(width, height, sample_count);
        let target_samples = samples.max(1);
        for _ in 0..target_samples {
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("miro_tile_encoder"),
                });
            self.encode_frame_ext(&mut encoder, camera, env, quality, transparent_bg, proj_override);
            self.queue.submit(Some(encoder.finish()));
        }
        let t = self.targets.as_ref().expect("targets initialized");
        let w = t.width;
        let h = t.height;
        let unpadded_bpr = w * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = unpadded_bpr.div_ceil(align) * align;

        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("miro_readback"),
            size: (padded_bpr as u64) * (h as u64),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("miro_readback_encoder"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &t.accum_textures[t.accum_write_idx],
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(Some(encoder.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| RenderError::BufferMap(e.to_string()))?
            .map_err(|e| RenderError::BufferMap(e.to_string()))?;

        let data = slice
            .get_mapped_range()
            .map_err(|e| RenderError::BufferMap(e.to_string()))?;
        let mut out = vec![0u8; (w * h * 4) as usize];
        for row in 0..h as usize {
            let src = row * padded_bpr as usize;
            let dst = row * unpadded_bpr as usize;
            out[dst..dst + unpadded_bpr as usize]
                .copy_from_slice(&data[src..src + unpadded_bpr as usize]);
        }
        drop(data);
        readback.unmap();
        Ok(out)
    }
}

fn build_material_uniform(preset: &MaterialPreset, selected: bool) -> MaterialUniforms {
    let kind = match preset.kind {
        MaterialKind::Metal => 0.0,
        MaterialKind::Gem => 1.0,
        MaterialKind::Standard => 2.0,
    };
    let finish = match preset.finish {
        MetalFinish::Polished => 0.0,
        MetalFinish::Matte => 1.0,
        MetalFinish::Brushed => 2.0,
        MetalFinish::Hammered => 3.0,
    };
    let roughness = if preset.kind == MaterialKind::Metal {
        effective_roughness(preset.roughness, preset.finish)
    } else {
        preset.roughness
    };
    MaterialUniforms {
        base_color: [
            preset.color[0],
            preset.color[1],
            preset.color[2],
            preset.metallic,
        ],
        params: [roughness, preset.ior, preset.dispersion, kind],
        flags: [if selected { 1.0 } else { 0.0 }, finish, 0.0, 0.0],
    }
}

fn upload_cubemap(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    preset: StudioPreset,
) -> CachedEnv {
    let generated = env::generate_studio_cubemap(preset);
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(&format!("miro_env_{}", preset.id())),
        size: wgpu::Extent3d {
            width: generated.base_size,
            height: generated.base_size,
            depth_or_array_layers: 6,
        },
        mip_level_count: generated.mip_count,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });

    for (mip_idx, faces) in generated.mips.iter().enumerate() {
        let size = (generated.base_size >> mip_idx).max(1);
        for (face_idx, data) in faces.iter().enumerate() {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: mip_idx as u32,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: face_idx as u32,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                bytemuck::cast_slice(data),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(size * 8),
                    rows_per_image: Some(size),
                },
                wgpu::Extent3d {
                    width: size,
                    height: size,
                    depth_or_array_layers: 1,
                },
            );
        }
    }

    let view = tex.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::Cube),
        ..Default::default()
    });
    CachedEnv {
        view,
        bg_color: generated.bg_color_linear,
        floor_color: generated.floor_color_linear,
        mip_count: generated.mip_count,
    }
}

fn create_frame_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    frame_buf: &wgpu::Buffer,
    env_view: &wgpu::TextureView,
    env_sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("miro_frame_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: frame_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(env_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(env_sampler),
            },
        ],
    })
}

fn sub_frustum_proj(
    camera: &CameraState,
    full_aspect: f32,
    full_w: u32,
    full_h: u32,
    tile_x: u32,
    tile_y: u32,
    tile_w: u32,
    tile_h: u32,
) -> Mat4 {
    let base = camera.proj_matrix(full_aspect);
    let sx = (full_w as f32) / (tile_w as f32);
    let sy = (full_h as f32) / (tile_h as f32);
    let tx = (full_w as f32 - 2.0 * tile_x as f32 - tile_w as f32) / (tile_w as f32);
    let ty = (2.0 * tile_y as f32 + tile_h as f32 - full_h as f32) / (tile_h as f32);
    let crop = Mat4::from_cols(
        Vec4::new(sx, 0.0, 0.0, 0.0),
        Vec4::new(0.0, sy, 0.0, 0.0),
        Vec4::new(0.0, 0.0, 1.0, 0.0),
        Vec4::new(tx, ty, 0.0, 1.0),
    );
    crop * base
}

fn halton(mut index: u32, base: u32) -> f32 {
    let mut f = 1.0f32;
    let mut r = 0.0f32;
    while index > 0 {
        f /= base as f32;
        r += f * (index % base) as f32;
        index /= base;
    }
    r
}

struct ThreadWaker(Thread);
impl Wake for ThreadWaker {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
}

/// Minimal `std` future executor for `wgpu`'s initialization calls (no extra crate).
pub fn block_on<F: std::future::Future>(future: F) -> F::Output {
    let waker = Waker::from(Arc::new(ThreadWaker(thread::current())));
    let mut cx = Context::from_waker(&waker);
    let mut fut = std::pin::pin!(future);
    loop {
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(val) => return val,
            Poll::Pending => thread::park(),
        }
    }
}
