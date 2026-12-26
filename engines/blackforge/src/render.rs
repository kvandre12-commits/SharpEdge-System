//! wgpu renderer v0.3: warehouse (atlas PBR + normals + ORM AO + 6 point
//! lights + sun shadow + fog + ACES) and CC0 prop instances (own
//! diff/normal/ORM textures). `legacy_mode` reproduces v0.2 lighting for
//! the before/after evidence pair. Frame submission lives in render_draw.

use glam::{Mat4, Vec3};
use wgpu::util::DeviceExt;

use crate::props::{Placement, PropAsset};
use crate::shaders;

pub const WIDTH: u32 = 1280;
pub const HEIGHT: u32 = 720;
pub const SHADOW_SIZE: u32 = 2048;
pub const SAMPLES: u32 = 4;

#[derive(Debug)]
pub enum RenderError {
    NoAdapter(String),
    Device(String),
    ReadbackTimeout,
}

impl std::fmt::Display for RenderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RenderError::NoAdapter(m) => write!(f, "no adapter: {m}"),
            RenderError::Device(m) => write!(f, "device: {m}"),
            RenderError::ReadbackTimeout => write!(f, "readback timeout"),
        }
    }
}
impl std::error::Error for RenderError {}

/// One localized ceiling light (world pos, range meters, RGB intensity 0..~2).
#[derive(Clone, Copy, Debug)]
pub struct PointLight {
    pub pos: Vec3,
    pub range: f32,
    pub color: [f32; 3],
    pub intensity: f32,
}

impl PointLight {
    pub fn ceil(x: f32, z: f32) -> Self {
        Self { pos: Vec3::new(x, 5.55, z), range: 11.0, color: [1.0, 0.93, 0.82], intensity: 1.0 }
    }
}

/// Six fixture lights matching the ceiling panel grid (subset for perf).
/// v0.4: default only — the governed scene path overrides via
/// `Renderer::with_lights` from manifest data. Kept so legacy callers
/// (debug/regression) retain v0.3 behaviour.
pub fn ceiling_lights() -> [PointLight; 6] {
    // Industrial truth: not every fixture works. 3 live pools, 3 dead
    // (panels still emissive-looking? No — dead fixtures' panels are the
    // warehouse LIGHT_PANEL boxes; their lights are off, creating the
    // bright/dark pool pattern a real hall shows. A1 measures this.)
    let live = |x: f32, z: f32| PointLight { intensity: 1.6, ..PointLight::ceil(x, z) };
    let dead = |x: f32, z: f32| PointLight { intensity: 0.0, ..PointLight::ceil(x, z) };
    [
        live(-12.0, -8.0),
        dead(0.0, -8.0),
        live(12.0, -8.0),
        dead(-12.0, 8.0),
        live(0.0, 8.0),
        dead(12.0, 8.0),
    ]
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuCamera {
    pub view_proj: [[f32; 4]; 4],
    pub light_view_proj: [[f32; 4]; 4],
    pub light_dir: [f32; 4],
    pub cam_pos: [f32; 4],
    pub params: [f32; 4], // legacy, exposure, fog_density, unused
    pub light_pos: [[f32; 4]; 6],
    pub light_col: [[f32; 4]; 6],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vtx {
    pub pos: [f32; 3],
    pub _pad0: f32,
    pub normal: [f32; 3],
    pub _pad1: f32,
    pub uv: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ModelU {
    m: [[f32; 4]; 4],
    tint: [f32; 4],
}

pub struct PropGpu {
    pub asset_id: String,
    pub vbuf: wgpu::Buffer,
    pub ibuf: wgpu::Buffer,
    pub n_idx: u32,
    pub bind: wgpu::BindGroup,
    /// Per-asset model uniform (matrix+tint), rewritten per placement.
    pub model_buf: wgpu::Buffer,
}

pub struct Frame {
    pub png_bytes: Vec<u8>,
    pub rgba: Vec<u8>,
    pub adapter_info: String,
    pub backend: String,
    pub frame_ms: f64,
}

pub struct Renderer {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    adapter_info: String,
    backend: String,
    pub pipe: wgpu::RenderPipeline,
    pub prop_pipe: wgpu::RenderPipeline,
    pub shadow_pipe: wgpu::RenderPipeline,
    pub cam_buf: wgpu::Buffer,
    pub shadow_view: wgpu::TextureView,
    pub sampler: wgpu::Sampler,
    pub shadow_sampler: wgpu::Sampler,
    pub albedo_view: wgpu::TextureView,
    pub normal_view: wgpu::TextureView,
    pub orm_view: wgpu::TextureView,
    pub bind_layout: wgpu::BindGroupLayout,
    pub shadow_layout: wgpu::BindGroupLayout,
    pub prop_layout: wgpu::BindGroupLayout,
    pub props: Vec<PropGpu>,
    pub texture_bytes_uploaded: usize,
    pub lights: [PointLight; 6],
    pub legacy_mode: bool,
    pub exposure: f32,
    pub fog_density: f32,
}

pub fn light_matrix(light_dir: Vec3, center: Vec3) -> Mat4 {
    let eye = center + light_dir * 40.0;
    let view = Mat4::look_at_rh(eye, center, Vec3::Y);
    let proj = Mat4::orthographic_rh(-28.0, 28.0, -28.0, 28.0, 1.0, 95.0);
    proj * view
}

/// Texture color space policy (canonical PBR contract):
/// - color textures (baseColor/albedo): sRGB decode once via Rgba8UnormSrgb
///   internal format (sampling yields linear). Mips: plain box filter on
///   encoded bytes — deferred to v0.5 per certification scope.
/// - data textures (normal maps, ORM): sampled RAW in linear space via
///   Rgba8Unorm. (Previously these were wrongly uploaded as sRGB, which
///   non-linearly distorted normals/roughness/metallic — fixed here;
///   gates A1-A7 re-verified after the change.)
fn make_tex(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    rgba: &[u8],
    w: u32,
    h: u32,
    mips: bool,
) -> wgpu::TextureView {
    make_tex_fmt(device, queue, label, rgba, w, h, mips, wgpu::TextureFormat::Rgba8UnormSrgb)
}

fn make_tex_fmt(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    rgba: &[u8],
    w: u32,
    h: u32,
    mips: bool,
    format: wgpu::TextureFormat,
) -> wgpu::TextureView {
    let levels = if mips {
        crate::atlas::mip_chain(rgba, w, h)
    } else {
        vec![(w, h, rgba.to_vec())]
    };
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: levels.len() as u32,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    for (level, (lw, lh, data)) in levels.iter().enumerate() {
        queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: level as u32, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            data,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(*lw * 4), rows_per_image: Some(*lh) },
            wgpu::Extent3d { width: *lw, height: *lh, depth_or_array_layers: 1 },
        );
    }
    tex.create_view(&Default::default())
}

impl Renderer {
    /// `atlas` = warehouse textures; `prop_assets` = CC0 props (each with
    /// own textures). Placements resolved at draw time via layout map.
    pub async fn new(
        atlas: &crate::atlas::Atlas,
        prop_assets: &[PropAsset],
        legacy_mode: bool,
    ) -> Result<Self, RenderError> {
        let desc = wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            ..Default::default()
        };
        let instance = wgpu::Instance::new(&desc);
        let adapters = instance.enumerate_adapters(wgpu::Backends::PRIMARY);
        if adapters.is_empty() {
            return Err(RenderError::NoAdapter("no PRIMARY adapters".into()));
        }
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
            })
            .await
            .map_err(|e| RenderError::NoAdapter(e.to_string()))?;
        let info = adapter.get_info();
        let backend = format!("{:?}", info.backend);
        let adapter_info = format!(
            "{} | backend={:?} device_type={:?} driver={} ({})",
            info.name, info.backend, info.device_type, info.driver, info.driver_info
        );
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("sharpedge-v03"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::downlevel_defaults(),
                memory_hints: Default::default(),
                trace: Default::default(),
            })
            .await
            .map_err(|e| RenderError::Device(e.to_string()))?;

        let mut uploaded = atlas.rgba.len() + atlas.normal_rgba.len() + atlas.orm_rgba.len();
        let albedo_view = make_tex(&device, &queue, "atlas", &atlas.rgba, crate::atlas::SIZE, crate::atlas::SIZE, true);
        let normal_view = make_tex_fmt(&device, &queue, "atlas-nrm", &atlas.normal_rgba, crate::atlas::SIZE, crate::atlas::SIZE, true, wgpu::TextureFormat::Rgba8Unorm);
        let orm_view = make_tex_fmt(&device, &queue, "atlas-orm", &atlas.orm_rgba, crate::atlas::SIZE, crate::atlas::SIZE, true, wgpu::TextureFormat::Rgba8Unorm);

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("smp"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow-smp"),
            compare: Some(wgpu::CompareFunction::LessEqual),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow"),
            size: wgpu::Extent3d { width: SHADOW_SIZE, height: SHADOW_SIZE, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shadow_view = shadow_tex.create_view(&Default::default());

        let cam_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("camera"),
            size: std::mem::size_of::<GpuCamera>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let buf = |binding: u32, vis: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: vis,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let tex_e = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
            count: None,
        };
        let smp_e = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        };

        let bind_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("main-layout"),
            entries: &[
                buf(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                tex_e(1),
                smp_e(2),
                wgpu::BindGroupLayoutEntry { binding: 3, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 4, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison), count: None },
                tex_e(5),
                tex_e(6),
            ],
        });
        let shadow_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadow-layout"),
            entries: &[buf(0, wgpu::ShaderStages::VERTEX)],
        });
        let prop_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("prop-layout"),
            entries: &[
                buf(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                tex_e(1),
                tex_e(2),
                tex_e(3),
                smp_e(4),
                wgpu::BindGroupLayoutEntry { binding: 5, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 6, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison), count: None },
            ],
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("main"),
            source: wgpu::ShaderSource::Wgsl(shaders::MAIN_SHADER.into()),
        });
        let shadow_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shadow"),
            source: wgpu::ShaderSource::Wgsl(shaders::SHADOW_SHADER.into()),
        });
        let prop_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("prop"),
            source: wgpu::ShaderSource::Wgsl(shaders::PROP_SHADER.into()),
        });

        let prim = wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: Some(wgpu::Face::Back),
            polygon_mode: wgpu::PolygonMode::Fill,
            unclipped_depth: false,
            conservative: false,
        };
        let depth = wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: true,
            depth_compare: wgpu::CompareFunction::Less,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        };
        let msaa = wgpu::MultisampleState { count: SAMPLES, mask: !0, alpha_to_coverage_enabled: false };
        fn frag<'a>(m: &'a wgpu::ShaderModule) -> Option<wgpu::FragmentState<'a>> {
            Some(wgpu::FragmentState {
                module: m,
                entry_point: Some("fs"),
                targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8UnormSrgb, blend: Some(wgpu::BlendState::REPLACE), write_mask: wgpu::ColorWrites::ALL })],
                compilation_options: Default::default(),
            })
        }

        let vlayout = [wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vtx>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute { offset: 0, shader_location: 0, format: wgpu::VertexFormat::Float32x3 },
                wgpu::VertexAttribute { offset: 16, shader_location: 1, format: wgpu::VertexFormat::Float32x3 },
                wgpu::VertexAttribute { offset: 32, shader_location: 2, format: wgpu::VertexFormat::Float32x4 },
            ],
        }];
        let main_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("main-pl"),
            bind_group_layouts: &[&bind_layout],
            push_constant_ranges: &[],
        });
        let pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("warehouse"),
            layout: Some(&main_pl),
            vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), buffers: &vlayout, compilation_options: Default::default() },
            fragment: frag(&shader),
            primitive: prim.clone(),
            depth_stencil: Some(depth.clone()),
            multisample: msaa.clone(),
            multiview: None,
            cache: None,
        });

        let shadow_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shadow-pl"),
            bind_group_layouts: &[&shadow_layout],
            push_constant_ranges: &[],
        });
        let shadow_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shadow-pass"),
            layout: Some(&shadow_pl),
            vertex: wgpu::VertexState {
                module: &shadow_shader,
                entry_point: Some("vs"),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<Vtx>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[wgpu::VertexAttribute { offset: 0, shader_location: 0, format: wgpu::VertexFormat::Float32x3 }],
                }],
                compilation_options: Default::default(),
            },
            fragment: None,
            primitive: prim.clone(),
            depth_stencil: Some(wgpu::DepthStencilState { format: wgpu::TextureFormat::Depth32Float, depth_write_enabled: true, depth_compare: wgpu::CompareFunction::Less, stencil: wgpu::StencilState::default(), bias: wgpu::DepthBiasState::default() }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        // Prop pipeline (group0 = shared camera layout, group1 = per-asset)
        let prop_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("prop-pl"),
            bind_group_layouts: &[&bind_layout, &prop_layout],
            push_constant_ranges: &[],
        });
        #[repr(C)]
        #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct PVtx {
            pos: [f32; 3],
            _p0: f32,
            normal: [f32; 3],
            _p1: f32,
            uv: [f32; 2],
            _p2: [f32; 2],
        }
        let prop_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("prop"),
            layout: Some(&prop_pl),
            vertex: wgpu::VertexState {
                module: &prop_shader,
                entry_point: Some("vs"),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<PVtx>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute { offset: 0, shader_location: 0, format: wgpu::VertexFormat::Float32x3 },
                        wgpu::VertexAttribute { offset: 16, shader_location: 1, format: wgpu::VertexFormat::Float32x3 },
                        wgpu::VertexAttribute { offset: 32, shader_location: 2, format: wgpu::VertexFormat::Float32x2 },
                    ],
                }],
                compilation_options: Default::default(),
            },
            fragment: frag(&prop_shader),
            primitive: prim.clone(),
            depth_stencil: Some(depth.clone()),
            multisample: msaa.clone(),
            multiview: None,
            cache: None,
        });

        // Upload each prop asset's geometry + textures.
        let mut props: Vec<PropGpu> = Vec::new();
        for asset in prop_assets {
            let verts: Vec<PVtx> = asset
                .mesh
                .positions
                .iter()
                .zip(asset.mesh.normals.iter())
                .zip(asset.mesh.uvs.iter())
                .map(|((p, n), u)| PVtx { pos: *p, _p0: 0.0, normal: *n, _p1: 0.0, uv: *u, _p2: [0.0, 0.0] })
                .collect();
            let vbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("prop-v"),
                contents: bytemuck::cast_slice(&verts),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let ibuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("prop-i"),
                contents: bytemuck::cast_slice(&asset.mesh.indices),
                usage: wgpu::BufferUsages::INDEX,
            });
            let (dw, dh, dpix) = &asset.textures.diff;
            uploaded += dpix.len();
            let dview = make_tex(&device, &queue, "prop-diff", dpix, *dw, *dh, true);
            let (nw, nh, npix) = match &asset.textures.normal {
                Some(t) => t.clone(),
                None => (*dw, *dh, vec![128u8, 128, 255, 255].repeat((*dw * *dh) as usize)),
            };
            uploaded += npix.len();
            let nview = make_tex_fmt(&device, &queue, "prop-nrm", &npix, nw, nh, true, wgpu::TextureFormat::Rgba8Unorm);
            let (ow, oh, opix) = match &asset.textures.arm {
                Some(t) => t.clone(),
                None => (*dw, *dh, vec![255u8, 200, 0, 255].repeat((*dw * *dh) as usize)),
            };
            uploaded += opix.len();
            let oview = make_tex_fmt(&device, &queue, "prop-orm", &opix, ow, oh, true, wgpu::TextureFormat::Rgba8Unorm);

            // Per-asset bind group (matrix filled per placement at draw via
            // uniform rewrite — placements share the asset's buffers; the
            // model's uniform is rewritten per placement before its draw).
            let mbuf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("prop-model"),
                size: std::mem::size_of::<ModelU>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("prop-bind"),
                layout: &prop_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: mbuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&dview) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&nview) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&oview) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&sampler) },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&shadow_view) },
                    wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&shadow_sampler) },
                ],
            });
            props.push(PropGpu {
                asset_id: asset.id.clone(),
                vbuf,
                ibuf,
                n_idx: asset.mesh.indices.len() as u32,
                bind,
                model_buf: mbuf,
            });
        }

        Ok(Self {
            device,
            queue,
            adapter_info,
            backend,
            pipe,
            prop_pipe,
            shadow_pipe,
            cam_buf,
            shadow_view,
            sampler,
            shadow_sampler,
            albedo_view,
            normal_view,
            orm_view,
            bind_layout,
            shadow_layout,
            prop_layout,
            props,
            texture_bytes_uploaded: uploaded,
            lights: ceiling_lights(),
            legacy_mode,
            exposure: 1.05,
            fog_density: 0.012,
        })
    }

    pub fn adapter_info(&self) -> (&str, &str) {
        (&self.adapter_info, &self.backend)
    }

    /// v0.4 governed-scene overrides (from manifest data): point lights,
    /// exposure, fog. Shader caps point lights at 6 (manifest-enforced).
    pub fn with_scene_lights(mut self, lights: &[PointLight], exposure: f32, fog_density: f32) -> Self {
        for (i, l) in lights.iter().enumerate().take(6) {
            self.lights[i] = *l;
        }
        self.exposure = exposure;
        self.fog_density = fog_density;
        self
    }

    pub fn placements_for(&self, placements: &[Placement]) -> Vec<Placement> {
        placements.to_vec()
    }
}

/// Warehouse vertex slice from tessellation pools (v0.2-compatible).
pub fn warehouse_vertices(
    pos: &[[f32; 3]],
    nor: &[[f32; 3]],
    uvrect: &[[f32; 4]],
) -> Vec<Vtx> {
    pos.iter()
        .zip(nor.iter())
        .zip(uvrect.iter())
        .map(|((p, n), u)| Vtx { pos: *p, _pad0: 0.0, normal: *n, _pad1: 0.0, uv: *u })
        .collect()
}
