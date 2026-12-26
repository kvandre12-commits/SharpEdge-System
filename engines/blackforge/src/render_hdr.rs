//! BLACK FORGE HDR renderer (v0.4 shading core replacement).
//!
//! Follows `render.rs` + `render_draw.rs` idioms exactly (wgpu 26 API,
//! pollster-free `device.poll(Wait)` readback, `Frame` reuse) with the
//! new pipeline shape:
//!
//! ```text
//! shadow (Depth32Float) -> scene HDR (Rgba16Float, 4x MSAA resolve,
//! depth stored multisampled) -> SSAO-lite (half res, from depth)
//! -> bloom (bright + separable blur, quarter res)
//! -> TAA resolve (HDR history ping-pong) -> tonemap (+bloom, *AO)
//! -> Rgba8Unorm bytes -> PNG readback
//! ```
//!
//! Known integration risks for the central build (flagged honestly,
//! not hidden): (1) the SSAO pass samples the *multisampled* scene
//! depth texture (`texture_depth_multisampled_2d`, sample 0) — wgpu
//! has no depth resolve, so if a target backend refuses binding a
//! stored multisample depth as sampled, fall back to a single-sample
//! depth pre-pass or a fragment-shader depth copy. (2) `Rgba16Float`
//! rendering is core on lavapipe; the tonemap target is deliberately
//! `Rgba8Unorm` (not *Srgb) because the sRGB encode happens in-shader.
//! (3) Point-light intensities from v0.3 are rescaled to candela by
//! `point_intensity_scale` (default 25.0): v0.3's intensity 1.6 at
//! ~5 m looked right under linear falloff; under 1/d^2 it needs
//! roughly 40 cd for the same pools. Spot intensities are candela
//! as-is. The integrator should re-tune against the v0.4 captures.
//!
//! No code path in this module is exercised until the central
//! integrator wires `RendererHdr` into main/interactive and adds the
//! module declarations to lib.rs (deliberately not done here — new
//! files only, per lane discipline).

use glam::{Mat4, Vec3};
use wgpu::util::DeviceExt;

use crate::post_hdr;
use crate::props::{Placement, PropAsset};
use crate::render::{Frame, PointLight, RenderError, Vtx, SAMPLES, SHADOW_SIZE};
use crate::shaders_hdr;

pub use crate::shaders_hdr::{MAX_POINT_LIGHTS, MAX_SPOT_LIGHTS};

/// BLACK FORGE default render resolution (the v0.4 pipeline targets
/// HD; `RendererHdr::new` takes an explicit size so tests can run
/// smaller on llvmpipe).
pub const BF_WIDTH: u32 = 1920;
pub const BF_HEIGHT: u32 = 1080;

#[derive(Debug, Clone)]
pub struct AdapterCapabilities {
    pub adapter_name: String,
    pub backend: String,
    pub device_type: String,
    /// True iff the adapter reports `DeviceType::Cpu` (llvmpipe /
    /// lavapipe software rasterizer). Never hardcoded.
    pub is_software: bool,
    pub vendor: u32,
    pub device_id: u32,
    pub driver: String,
    pub driver_info: String,
    /// Detected from `adapter.features()`; the device does not
    /// request it in `new` (capability is advisory this phase).
    pub supports_timestamp_queries: bool,
    pub features_summary: String,
}

impl AdapterCapabilities {
    pub fn summary(&self) -> String {
        format!(
            "{} | backend={} device_type={} software={} ts_queries={} driver={} ({})",
            self.adapter_name,
            self.backend,
            self.device_type,
            self.is_software,
            self.supports_timestamp_queries,
            self.driver,
            self.driver_info
        )
    }
}

/// One spot light. `intensity` is candela (multiplied by color);
/// `cos_outer` is the cosine of the outer cone half-angle.
#[derive(Clone, Copy, Debug)]
pub struct SpotLight {
    pub pos: Vec3,
    pub dir: Vec3,
    pub cos_outer: f32,
    pub range: f32,
    pub color: [f32; 3],
    pub intensity: f32,
}

impl SpotLight {
    pub fn new(pos: Vec3, dir: Vec3, half_angle_deg: f32, range: f32, color: [f32; 3], intensity: f32) -> Self {
        Self {
            pos,
            dir: dir.normalize(),
            cos_outer: half_angle_deg.to_radians().cos(),
            range,
            color,
            intensity,
        }
    }
}

/// Tunable HDR pipeline settings (written into uniforms per frame).
#[derive(Clone, Debug)]
pub struct HdrSettings {
    pub exposure: f32,
    pub sun_color: [f32; 3],
    pub hemi_sky: [f32; 3],
    pub hemi_ground: [f32; 3],
    pub env_intensity: f32,
    pub env_max_lod: f32,
    pub emissive_boost: f32,
    pub fog_density: f32,
    pub shadow_radius_texels: f32,
    pub shadow_normal_bias_m: f32,
    pub ssao_radius_m: f32,
    pub ssao_bias_m: f32,
    pub ssao_strength: f32,
    pub ssao_contrast_pow: f32,
    pub ssao_taps: u32,
    pub bloom_threshold: f32,
    pub bloom_knee: f32,
    pub bloom_strength: f32,
    /// Blend toward current frame in TAA (0.12 = heavy accumulation,
    /// intended for static/slow cinematic cameras; 1.0 = bypass).
    pub taa_blend_to_current: f32,
    pub vignette: f32,
    pub saturation: f32,
    /// Tonemap encode mode: 0 = raw linear (debug), 1 = pow-2.2,
    /// 2 = piecewise sRGB (default; matches the Unorm target).
    pub encode_mode: f32,
    /// Maps legacy v0.3 point intensity units to candela.
    pub point_intensity_scale: f32,
}

impl Default for HdrSettings {
    fn default() -> Self {
        Self {
            exposure: 1.0,
            sun_color: [5.5, 5.3, 4.9],
            hemi_sky: [0.50, 0.52, 0.55],
            hemi_ground: [0.24, 0.22, 0.20],
            env_intensity: 0.55,
            env_max_lod: 4.0, // refined from the uploaded mip count in new()
            emissive_boost: 1.6, // Art Director: fixtures dim, reactor owns bloom
            fog_density: 0.012,
            shadow_radius_texels: 1.5,
            shadow_normal_bias_m: 0.03,
            ssao_radius_m: 0.55,
            ssao_bias_m: 0.02,
            ssao_strength: 0.85,
            ssao_contrast_pow: 1.15,
            ssao_taps: 12,
            bloom_threshold: 0.85,
            bloom_knee: 0.35,
            bloom_strength: 0.55,
            taa_blend_to_current: 0.12,
            vignette: 0.32,
            saturation: 1.08,
            encode_mode: 2.0,
            point_intensity_scale: 25.0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuCameraHdr {
    pub view_proj: [[f32; 4]; 4],
    pub inv_view_proj: [[f32; 4]; 4],
    pub light_view_proj: [[f32; 4]; 4],
    pub light_dir: [f32; 4],
    pub cam_pos: [f32; 4],
    pub params: [f32; 4],     // fog, time, shadow radius, shadow bias m
    pub env_params: [f32; 4], // ibl intensity, env max lod, pad, emissive boost
    pub hemi_sky: [f32; 4],
    pub hemi_ground: [f32; 4],
    pub sun_color: [f32; 4],
    pub light_counts: [u32; 4], // point, spot, pad, pad
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuLightRec {
    pub pos_range: [f32; 4],
    pub dir_spot: [f32; 4],
    pub color_intensity: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SsaoParamsGpu {
    inv_view_proj: [[f32; 4]; 4],
    view_proj: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    params: [f32; 4],
    params2: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Vec4ParamsGpu {
    a: [f32; 4],
    b: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ConeUniformsGpu {
    view_proj: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    cone_axis: [f32; 4],
    params: [f32; 4],
    color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ParticleUniformsGpu {
    view_proj: [[f32; 4]; 4],
    cam_right: [f32; 4],
    cam_up: [f32; 4],
    params: [f32; 4],
}

/// Per-instance particle record (mirrors PARTICLE_SHADER slots 1-3).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ParticleInst {
    pub pos_size: [f32; 4],    // xyz center (m), w half-size (m)
    pub color_alpha: [f32; 4], // rgb, a
    pub misc: [f32; 4],        // x roll rad, y softness 0..1, zw pad
}

/// Placement of a volumetric cone: geometry is caller-built cone
/// vertices (warehouse `Vtx` layout works: uv.xy used, uv.y 0=lamp).
#[derive(Clone, Copy, Debug)]
pub struct ConeSettings {
    pub axis: Vec3,
    pub height_m: f32,
    pub intensity: f32,
    pub noise_scale: f32,
    pub falloff_pow: f32,
    pub color: [f32; 3],
}

pub struct PropGpuHdr {
    pub asset_id: String,
    pub vbuf: wgpu::Buffer,
    pub ibuf: wgpu::Buffer,
    pub n_idx: u32,
    /// Group-1 bind group (model + this asset's textures), as v0.3.
    pub bind: wgpu::BindGroup,
    pub model_buf: wgpu::Buffer,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ModelU {
    m: [[f32; 4]; 4],
    tint: [f32; 4],
}

fn make_tex_hdr(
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

fn additive_blend() -> wgpu::BlendState {
    let c = wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    };
    wgpu::BlendState { color: c, alpha: c }
}

fn post_pipeline(
    device: &wgpu::Device,
    label: &str,
    module: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some("fs"),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState::REPLACE),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            polygon_mode: wgpu::PolygonMode::Fill,
            unclipped_depth: false,
            conservative: false,
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    })
}

pub struct RendererHdr {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    caps: AdapterCapabilities,
    adapter_info: String,
    pub width: u32,
    pub height: u32,
    pub settings: HdrSettings,

    pub pipe: wgpu::RenderPipeline,       // warehouse HDR
    pub prop_pipe: wgpu::RenderPipeline,  // prop HDR
    pub shadow_pipe: wgpu::RenderPipeline,
    pub cone_pipe: wgpu::RenderPipeline,
    pub particle_pipe: wgpu::RenderPipeline,
    pub ssao_pipe: wgpu::RenderPipeline,
    pub bright_pipe: wgpu::RenderPipeline,
    pub blur_pipe: wgpu::RenderPipeline,
    pub taa_pipe: wgpu::RenderPipeline,
    pub tonemap_pipe: wgpu::RenderPipeline,

    pub cam_buf: wgpu::Buffer,
    pub lights_buf: wgpu::Buffer,
    pub ssao_buf: wgpu::Buffer,
    pub bright_buf: wgpu::Buffer,
    pub blur_buf_h: wgpu::Buffer,
    pub blur_buf_v: wgpu::Buffer,
    pub taa_buf: wgpu::Buffer,
    pub tone_buf: wgpu::Buffer,
    pub cone_buf: wgpu::Buffer,
    pub particle_buf: wgpu::Buffer,

    pub shadow_view: wgpu::TextureView,
    pub sampler: wgpu::Sampler,
    pub shadow_sampler: wgpu::Sampler,
    pub env_view: wgpu::TextureView,
    pub env_sampler: wgpu::Sampler,
    pub albedo_view: wgpu::TextureView,
    pub normal_view: wgpu::TextureView,
    pub orm_view: wgpu::TextureView,

    pub bind_layout: wgpu::BindGroupLayout, // group0 scene (shared)
    pub prop_layout: wgpu::BindGroupLayout, // group1 per-asset
    pub shadow_layout: wgpu::BindGroupLayout,
    pub main_bind: wgpu::BindGroup,
    pub cone_bind: wgpu::BindGroup,
    pub particle_bind: wgpu::BindGroup,

    pub ssao_layout: wgpu::BindGroupLayout,
    pub bright_layout: wgpu::BindGroupLayout,
    pub blur_layout: wgpu::BindGroupLayout,
    pub taa_layout: wgpu::BindGroupLayout,
    pub tone_layout: wgpu::BindGroupLayout,

    pub props: Vec<PropGpuHdr>,
    pub texture_bytes_uploaded: usize,
    pub env_mip_levels: u32,

    point_lights: Vec<PointLight>,
    spot_lights: Vec<SpotLight>,

    // TAA history ping-pong (index = read slot; write is the other).
    history: [wgpu::Texture; 2],
    history_views: [wgpu::TextureView; 2],
    history_read_idx: usize,
    taa_valid: bool,

    cone_geo: Option<(wgpu::Buffer, wgpu::Buffer, u32)>,
    cone_settings: Option<ConeSettings>,
    particle_quad: wgpu::Buffer,
    particle_insts: Option<(wgpu::Buffer, u32)>,
    pub particle_alpha: f32,
}

impl RendererHdr {
    /// Construct at BF_WIDTH x BF_HEIGHT.
    pub async fn new_default(
        atlas: &crate::atlas::Atlas,
        prop_assets: &[PropAsset],
    ) -> Result<Self, RenderError> {
        Self::new(atlas, prop_assets, BF_WIDTH, BF_HEIGHT).await
    }

    /// Construct at an explicit render size (tests on llvmpipe should
    /// pass something small; the default HD size is for cinematics).
    pub async fn new(
        atlas: &crate::atlas::Atlas,
        prop_assets: &[PropAsset],
        width: u32,
        height: u32,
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
        let feats = adapter.features();
        let caps = AdapterCapabilities {
            adapter_name: info.name.clone(),
            backend: format!("{:?}", info.backend),
            device_type: format!("{:?}", info.device_type),
            is_software: info.device_type == wgpu::DeviceType::Cpu,
            vendor: info.vendor,
            device_id: info.device,
            driver: info.driver.clone(),
            driver_info: info.driver_info.clone(),
            supports_timestamp_queries: feats.contains(wgpu::Features::TIMESTAMP_QUERY),
            features_summary: format!("{:?}", feats),
        };
        let adapter_info = caps.summary();
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("sharpedge-blackforge"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::downlevel_defaults(),
                memory_hints: Default::default(),
                trace: Default::default(),
            })
            .await
            .map_err(|e| RenderError::Device(e.to_string()))?;

        let mut uploaded = atlas.rgba.len() + atlas.normal_rgba.len() + atlas.orm_rgba.len();
        let albedo_view = make_tex_hdr(&device, &queue, "atlas", &atlas.rgba, crate::atlas::SIZE, crate::atlas::SIZE, true, wgpu::TextureFormat::Rgba8UnormSrgb);
        let normal_view = make_tex_hdr(&device, &queue, "atlas-nrm", &atlas.normal_rgba, crate::atlas::SIZE, crate::atlas::SIZE, true, wgpu::TextureFormat::Rgba8Unorm);
        let orm_view = make_tex_hdr(&device, &queue, "atlas-orm", &atlas.orm_rgba, crate::atlas::SIZE, crate::atlas::SIZE, true, wgpu::TextureFormat::Rgba8Unorm);

        // Generated gradient equirect env (CPU box mips; see
        // shaders_hdr::build_env_gradient). Repeat wrap on U for the
        // equirect seam; Linear mipmap filtering drives the IBL lod.
        let env_bytes = shaders_hdr::build_env_gradient(512, 256);
        let env_levels = crate::atlas::mip_chain(&env_bytes, 512, 256);
        let env_mip_levels = env_levels.len() as u32;
        uploaded += env_bytes.len();
        let env_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("env-gradient"),
            size: wgpu::Extent3d { width: 512, height: 256, depth_or_array_layers: 1 },
            mip_level_count: env_mip_levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        for (level, (lw, lh, data)) in env_levels.iter().enumerate() {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo { texture: &env_tex, mip_level: level as u32, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                data,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(*lw * 4), rows_per_image: Some(*lh) },
                wgpu::Extent3d { width: *lw, height: *lh, depth_or_array_layers: 1 },
            );
        }
        let env_view = env_tex.create_view(&Default::default());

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
        let env_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("env-smp"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        // Linear (non-filtering) sampler for post passes sampling
        // Rgba16Float (filterable float32 on most backends, but the
        // downlevel binding declares Filter) — Rgba16Float IS
        // filterable in core wgpu, so reuse is safe on lavapipe.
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

        let mk_buf = |device: &wgpu::Device, label: &str, size: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let cam_buf = mk_buf(&device, "camera-hdr", std::mem::size_of::<GpuCameraHdr>() as u64);
        let lights_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lights-storage"),
            size: (std::mem::size_of::<GpuLightRec>() * 12) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let ssao_buf = mk_buf(&device, "ssao-params", std::mem::size_of::<SsaoParamsGpu>() as u64);
        let bright_buf = mk_buf(&device, "bright-params", std::mem::size_of::<Vec4ParamsGpu>() as u64);
        let blur_buf_h = mk_buf(&device, "blur-h", std::mem::size_of::<Vec4ParamsGpu>() as u64);
        let blur_buf_v = mk_buf(&device, "blur-v", std::mem::size_of::<Vec4ParamsGpu>() as u64);
        let taa_buf = mk_buf(&device, "taa-params", std::mem::size_of::<Vec4ParamsGpu>() as u64);
        let tone_buf = mk_buf(&device, "tone-params", std::mem::size_of::<Vec4ParamsGpu>() as u64);
        let cone_buf = mk_buf(&device, "cone-u", std::mem::size_of::<ConeUniformsGpu>() as u64);
        let particle_buf = mk_buf(&device, "particle-u", std::mem::size_of::<ParticleUniformsGpu>() as u64);

        let buf_e = |binding: u32, vis: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: vis,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let tex_e = |binding: u32, multisampled: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled },
            count: None,
        };
        let depth_e = |binding: u32, multisampled: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled },
            count: None,
        };
        let smp_e = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        };
        let storage_bytes = (std::mem::size_of::<GpuLightRec>() * 12) as u64;

        let bind_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene-hdr-layout"),
            entries: &[
                buf_e(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                tex_e(1, false),
                smp_e(2),
                depth_e(3, false),
                wgpu::BindGroupLayoutEntry { binding: 4, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison), count: None },
                tex_e(5, false),
                tex_e(6, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: std::num::NonZeroU64::new(storage_bytes),
                    },
                    count: None,
                },
                tex_e(8, false),
                smp_e(9),
            ],
        });
        let shadow_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadow-layout"),
            entries: &[buf_e(0, wgpu::ShaderStages::VERTEX)],
        });
        let prop_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("prop-hdr-layout"),
            entries: &[buf_e(0, wgpu::ShaderStages::VERTEX_FRAGMENT), tex_e(1, false), tex_e(2, false), tex_e(3, false), smp_e(4)],
        });
        let cone_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cone-layout"),
            entries: &[buf_e(0, wgpu::ShaderStages::VERTEX_FRAGMENT)],
        });
        let particle_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("particle-layout"),
            entries: &[buf_e(0, wgpu::ShaderStages::VERTEX_FRAGMENT)],
        });
        let ssao_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ssao-layout"),
            entries: &[buf_e(0, wgpu::ShaderStages::FRAGMENT), depth_e(1, true)],
        });
        let bright_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bright-layout"),
            entries: &[buf_e(0, wgpu::ShaderStages::FRAGMENT), tex_e(1, false), smp_e(2)],
        });
        let blur_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("blur-layout"),
            entries: &[buf_e(0, wgpu::ShaderStages::FRAGMENT), tex_e(1, false), smp_e(2)],
        });
        let taa_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("taa-layout"),
            entries: &[buf_e(0, wgpu::ShaderStages::FRAGMENT), tex_e(1, false), tex_e(2, false), smp_e(3)],
        });
        let tone_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tone-layout"),
            entries: &[buf_e(0, wgpu::ShaderStages::FRAGMENT), tex_e(1, false), tex_e(2, false), tex_e(3, false), smp_e(4)],
        });

        let main_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("main-bind-hdr"),
            layout: &bind_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: cam_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&albedo_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&sampler) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&shadow_view) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&shadow_sampler) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&normal_view) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&orm_view) },
                wgpu::BindGroupEntry { binding: 7, resource: lights_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&env_view) },
                wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::Sampler(&env_sampler) },
            ],
        });
        let cone_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cone-bind"),
            layout: &cone_layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: cone_buf.as_entire_binding() }],
        });
        let particle_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("particle-bind"),
            layout: &particle_layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: particle_buf.as_entire_binding() }],
        });

        let mk_shader = |device: &wgpu::Device, label: &'static str, src: &str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            })
        };
        let shader = mk_shader(&device, "main-hdr", &shaders_hdr::warehouse_hdr_shader());
        let shadow_shader = mk_shader(&device, "shadow-hdr", shaders_hdr::SHADOW_HDR_SHADER);
        let prop_shader = mk_shader(&device, "prop-hdr", &shaders_hdr::prop_hdr_shader());
        let cone_shader = mk_shader(&device, "cone", shaders_hdr::VOLUME_CONE_SHADER);
        let particle_shader = mk_shader(&device, "particle", shaders_hdr::PARTICLE_SHADER);
        let ssao_shader = mk_shader(&device, "ssao", &post_hdr::ssao_shader());
        let bright_shader = mk_shader(&device, "bright", &post_hdr::bright_pass_shader());
        let blur_shader = mk_shader(&device, "blur", &post_hdr::blur_shader());
        let taa_shader = mk_shader(&device, "taa", &post_hdr::taa_shader());
        let tone_shader = mk_shader(&device, "tonemap", &post_hdr::tonemap_shader());

        let prim = wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: Some(wgpu::Face::Back),
            polygon_mode: wgpu::PolygonMode::Fill,
            unclipped_depth: false,
            conservative: false,
        };
        let depth_state = wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: true,
            depth_compare: wgpu::CompareFunction::Less,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        };
        let msaa = wgpu::MultisampleState { count: SAMPLES, mask: !0, alpha_to_coverage_enabled: false };
        fn hdr_frag<'a>(m: &'a wgpu::ShaderModule) -> Option<wgpu::FragmentState<'a>> {
            // Named target (temporary array literal would dangle).
            let tgt = [Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba16Float, blend: Some(wgpu::BlendState::REPLACE), write_mask: wgpu::ColorWrites::ALL })];
            let leaked: &'a [Option<wgpu::ColorTargetState>] = Box::leak(Box::new(tgt));
            Some(wgpu::FragmentState {
                module: m,
                entry_point: Some("fs"),
                targets: leaked,
                compilation_options: Default::default(),
            })
        }
        fn additive_frag<'a>(m: &'a wgpu::ShaderModule) -> Option<wgpu::FragmentState<'a>> {
            let tgt = [Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba16Float, blend: Some(additive_blend()), write_mask: wgpu::ColorWrites::ALL })];
            let leaked: &'a [Option<wgpu::ColorTargetState>] = Box::leak(Box::new(tgt));
            Some(wgpu::FragmentState {
                module: m,
                entry_point: Some("fs"),
                targets: leaked,
                compilation_options: Default::default(),
            })
        }
        let no_depth_write = |compare: wgpu::CompareFunction| wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: false,
            depth_compare: compare,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        };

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
            label: Some("main-pl-hdr"),
            bind_group_layouts: &[&bind_layout],
            push_constant_ranges: &[],
        });
        let pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("warehouse-hdr"),
            layout: Some(&main_pl),
            vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), buffers: &vlayout, compilation_options: Default::default() },
            fragment: hdr_frag(&shader),
            primitive: prim.clone(),
            depth_stencil: Some(depth_state.clone()),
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
            depth_stencil: Some(depth_state.clone()),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let prop_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("prop-pl-hdr"),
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
            label: Some("prop-hdr"),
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
            fragment: hdr_frag(&prop_shader),
            primitive: prim.clone(),
            depth_stencil: Some(depth_state.clone()),
            multisample: msaa.clone(),
            multiview: None,
            cache: None,
        });

        // Volumetric cone + particles: additive, depth-test only.
        let cone_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cone-pl"),
            bind_group_layouts: &[&cone_layout],
            push_constant_ranges: &[],
        });
        let cone_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("vol-cone"),
            layout: Some(&cone_pl),
            vertex: wgpu::VertexState {
                module: &cone_shader,
                entry_point: Some("vs"),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<Vtx>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute { offset: 0, shader_location: 0, format: wgpu::VertexFormat::Float32x3 },
                        wgpu::VertexAttribute { offset: 16, shader_location: 1, format: wgpu::VertexFormat::Float32x3 },
                        wgpu::VertexAttribute { offset: 32, shader_location: 2, format: wgpu::VertexFormat::Float32x2 },
                    ],
                }],
                compilation_options: Default::default(),
            },
            fragment: additive_frag(&cone_shader),
            primitive: wgpu::PrimitiveState { cull_mode: None, ..prim.clone() },
            depth_stencil: Some(no_depth_write(wgpu::CompareFunction::LessEqual)),
            multisample: msaa.clone(),
            multiview: None,
            cache: None,
        });
        let particle_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("particle-pl"),
            bind_group_layouts: &[&particle_layout],
            push_constant_ranges: &[],
        });
        let particle_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("particles"),
            layout: Some(&particle_pl),
            vertex: wgpu::VertexState {
                module: &particle_shader,
                entry_point: Some("vs"),
                buffers: &[
                    wgpu::VertexBufferLayout {
                        array_stride: 8,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &[wgpu::VertexAttribute { offset: 0, shader_location: 0, format: wgpu::VertexFormat::Float32x2 }],
                    },
                    wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<ParticleInst>() as u64,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &[
                            wgpu::VertexAttribute { offset: 0, shader_location: 1, format: wgpu::VertexFormat::Float32x4 },
                            wgpu::VertexAttribute { offset: 16, shader_location: 2, format: wgpu::VertexFormat::Float32x4 },
                            wgpu::VertexAttribute { offset: 32, shader_location: 3, format: wgpu::VertexFormat::Float32x4 },
                        ],
                    },
                ],
                compilation_options: Default::default(),
            },
            fragment: additive_frag(&particle_shader),
            primitive: wgpu::PrimitiveState { cull_mode: None, ..prim.clone() },
            depth_stencil: Some(no_depth_write(wgpu::CompareFunction::Less)),
            multisample: msaa.clone(),
            multiview: None,
            cache: None,
        });

        // Fullscreen post pipelines.
        let mk_pl = |device: &wgpu::Device, label: &str, l: &wgpu::BindGroupLayout| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[l],
                push_constant_ranges: &[],
            })
        };
        let ssao_pipe = post_pipeline(&device, "ssao", &ssao_shader, &mk_pl(&device, "ssao-pl", &ssao_layout), wgpu::TextureFormat::Rgba16Float);
        let bright_pipe = post_pipeline(&device, "bright", &bright_shader, &mk_pl(&device, "bright-pl", &bright_layout), wgpu::TextureFormat::Rgba16Float);
        let blur_pipe = post_pipeline(&device, "blur", &blur_shader, &mk_pl(&device, "blur-pl", &blur_layout), wgpu::TextureFormat::Rgba16Float);
        let taa_pipe = post_pipeline(&device, "taa", &taa_shader, &mk_pl(&device, "taa-pl", &taa_layout), wgpu::TextureFormat::Rgba16Float);
        let tonemap_pipe = post_pipeline(&device, "tonemap", &tone_shader, &mk_pl(&device, "tone-pl", &tone_layout), wgpu::TextureFormat::Rgba8Unorm);

        // Unit-quad corners for billboards (two triangles).
        let quad_corners: [[f32; 2]; 6] = [
            [-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0],
            [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0],
        ];
        let particle_quad = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("particle-quad"),
            contents: bytemuck::cast_slice(&quad_corners),
            usage: wgpu::BufferUsages::VERTEX,
        });

        // TAA history pair (ping-pong; contents start undefined and
        // taa_valid=false forces a pure-current first frame).
        let mk_history = |device: &wgpu::Device, label: &str| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
        };
        let history_a = mk_history(&device, "history-a");
        let history_b = mk_history(&device, "history-b");
        let history_views = [
            history_a.create_view(&Default::default()),
            history_b.create_view(&Default::default()),
        ];

        // Upload each prop asset (mirrors render.rs PropGpu upload).
        let mut props: Vec<PropGpuHdr> = Vec::new();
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
            let dview = make_tex_hdr(&device, &queue, "prop-diff", dpix, *dw, *dh, true, wgpu::TextureFormat::Rgba8UnormSrgb);
            let (nw, nh, npix) = match &asset.textures.normal {
                Some(t) => t.clone(),
                None => (*dw, *dh, vec![128u8, 128, 255, 255].repeat((*dw * *dh) as usize)),
            };
            uploaded += npix.len();
            let nview = make_tex_hdr(&device, &queue, "prop-nrm", &npix, nw, nh, true, wgpu::TextureFormat::Rgba8Unorm);
            let (ow, oh, opix) = match &asset.textures.arm {
                Some(t) => t.clone(),
                None => (*dw, *dh, vec![255u8, 200, 0, 255].repeat((*dw * *dh) as usize)),
            };
            uploaded += opix.len();
            let oview = make_tex_hdr(&device, &queue, "prop-orm", &opix, ow, oh, true, wgpu::TextureFormat::Rgba8Unorm);
            let mbuf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("prop-model"),
                size: std::mem::size_of::<ModelU>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("prop-bind-hdr"),
                layout: &prop_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: mbuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&dview) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&nview) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&oview) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&sampler) },
                ],
            });
            props.push(PropGpuHdr {
                asset_id: asset.id.clone(),
                vbuf,
                ibuf,
                n_idx: asset.mesh.indices.len() as u32,
                bind,
                model_buf: mbuf,
            });
        }

        let mut settings = HdrSettings::default();
        settings.env_max_lod = env_mip_levels.saturating_sub(1) as f32;

        // Quarter-res blur directions are resolution-fixed: write the
        // two persistent blur uniforms once (H and V buffers exist so
        // both blur rounds in one submission read distinct values).
        let bw = (width / 4).max(1) as f32;
        let bh = (height / 4).max(1) as f32;
        let blur_h = Vec4ParamsGpu { a: [1.0 / bw, 0.0, 0.0, 0.0], b: [0.0; 4] };
        let blur_v = Vec4ParamsGpu { a: [0.0, 1.0 / bh, 0.0, 0.0], b: [0.0; 4] };
        queue.write_buffer(&blur_buf_h, 0, bytemuck::bytes_of(&blur_h));
        queue.write_buffer(&blur_buf_v, 0, bytemuck::bytes_of(&blur_v));

        // Default light set: the v0.3 ceiling fixtures (first 6 of 8
        // point slots; spot slots empty until the scene provides).
        let point_lights: Vec<PointLight> = crate::render::ceiling_lights().to_vec();
        write_light_records(&queue, &lights_buf, &point_lights, &[], settings.point_intensity_scale);

        Ok(Self {
            device,
            queue,
            caps,
            adapter_info,
            width,
            height,
            settings,
            pipe,
            prop_pipe,
            shadow_pipe,
            cone_pipe,
            particle_pipe,
            ssao_pipe,
            bright_pipe,
            blur_pipe,
            taa_pipe,
            tonemap_pipe,
            cam_buf,
            lights_buf,
            ssao_buf,
            bright_buf,
            blur_buf_h,
            blur_buf_v,
            taa_buf,
            tone_buf,
            cone_buf,
            particle_buf,
            shadow_view,
            sampler,
            shadow_sampler,
            env_view,
            env_sampler,
            albedo_view,
            normal_view,
            orm_view,
            bind_layout,
            prop_layout,
            shadow_layout,
            main_bind,
            cone_bind,
            particle_bind,
            ssao_layout,
            bright_layout,
            blur_layout,
            taa_layout,
            tone_layout,
            props,
            texture_bytes_uploaded: uploaded,
            env_mip_levels,
            point_lights,
            spot_lights: Vec::new(),
            history: [history_a, history_b],
            history_views,
            history_read_idx: 0,
            taa_valid: false,
            cone_geo: None,
            cone_settings: None,
            particle_quad,
            particle_insts: None,
            particle_alpha: 1.0,
        })
    }

    pub fn capabilities(&self) -> &AdapterCapabilities {
        &self.caps
    }

    pub fn adapter_info(&self) -> (&str, &str) {
        (&self.adapter_info, &self.caps.backend)
    }

    /// Replace the point/spot light sets (caps 8 point, 4 spot;
    /// extras are dropped, never wrapped). Counts land in the camera
    /// uniform; records are rewritten into the storage buffer.
    pub fn set_lights(&mut self, points: &[PointLight], spots: &[SpotLight]) {
        self.point_lights = points.iter().copied().take(MAX_POINT_LIGHTS as usize).collect();
        self.spot_lights = spots.iter().copied().take(MAX_SPOT_LIGHTS as usize).collect();
        write_light_records(
            &self.queue,
            &self.lights_buf,
            &self.point_lights,
            &self.spot_lights,
            self.settings.point_intensity_scale,
        );
    }

    /// Invalidate TAA history (camera cut / teleport / first frame).
    /// Next frame blends 100% toward current and reseeds history.
    pub fn reset_history(&mut self) {
        self.taa_valid = false;
    }

    /// Install/replace the volumetric cone geometry + look. Geometry
    /// is caller-built (pos/normal/uv in the warehouse `Vtx` stride).
    pub fn set_cone(&mut self, verts: &[Vtx], idx: &[u32], settings: ConeSettings) {
        let vbuf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cone-v"),
            contents: bytemuck::cast_slice(verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let ibuf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cone-i"),
            contents: bytemuck::cast_slice(idx),
            usage: wgpu::BufferUsages::INDEX,
        });
        self.cone_geo = Some((vbuf, ibuf, idx.len() as u32));
        self.cone_settings = Some(settings);
    }

    pub fn clear_cone(&mut self) {
        self.cone_geo = None;
        self.cone_settings = None;
    }

    /// Install/replace billboard particle instances (additive).
    pub fn set_particles(&mut self, insts: &[ParticleInst]) {
        if insts.is_empty() {
            self.particle_insts = None;
            return;
        }
        let buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("particle-insts"),
            contents: bytemuck::cast_slice(insts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        self.particle_insts = Some((buf, insts.len() as u32));
    }

    fn camera_uniform(&self, view_proj: Mat4, light_dir: Vec3, cam_pos: Vec3, time: f32) -> GpuCameraHdr {
        let lv = crate::render::light_matrix(light_dir, Vec3::new(0.0, 1.5, 0.0));
        let ld = light_dir.normalize();
        let s = &self.settings;
        GpuCameraHdr {
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: view_proj.inverse().to_cols_array_2d(),
            light_view_proj: lv.to_cols_array_2d(),
            light_dir: [ld.x, ld.y, ld.z, 0.0],
            cam_pos: [cam_pos.x, cam_pos.y, cam_pos.z, 0.0],
            params: [s.fog_density, time, s.shadow_radius_texels, s.shadow_normal_bias_m],
            env_params: [s.env_intensity, s.env_max_lod, 0.0, s.emissive_boost],
            hemi_sky: [s.hemi_sky[0], s.hemi_sky[1], s.hemi_sky[2], 0.0],
            hemi_ground: [s.hemi_ground[0], s.hemi_ground[1], s.hemi_ground[2], 0.0],
            sun_color: [s.sun_color[0], s.sun_color[1], s.sun_color[2], 0.0],
            light_counts: [
                (self.point_lights.len() as u32).min(MAX_POINT_LIGHTS),
                (self.spot_lights.len() as u32).min(MAX_SPOT_LIGHTS),
                0,
                0,
            ],
        }
    }

    fn draw_fullscreen(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        label: &str,
        pipe: &wgpu::RenderPipeline,
        bind: &wgpu::BindGroup,
        target: &wgpu::TextureView,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(label),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: 1.0 }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, bind, &[]);
        pass.draw(0..3, 0..1);
    }

    /// Render one HDR frame and read back the tonemapped sRGB bytes.
    /// `jitter_delta_uv` is prev-jitter minus current-jitter in UV
    /// (the TAA history sample offset); pass [0,0] for static cameras.
    /// Mirrors `render_draw.rs::render_frame` readback/PNG exactly.
    #[allow(clippy::too_many_arguments)]
    pub fn render_frame(
        &mut self,
        verts: &[Vtx],
        idx: &[u32],
        shadow_idx: &[u32],
        placements: &[Placement],
        view_proj: Mat4,
        light_dir: Vec3,
        cam_pos: Vec3,
        time: f32,
        jitter_delta_uv: [f32; 2],
    ) -> Result<Frame, RenderError> {
        let t0 = std::time::Instant::now();
        let (w, h) = (self.width, self.height);
        let s = self.settings.clone();

        let cam = self.camera_uniform(view_proj, light_dir, cam_pos, time);
        self.queue.write_buffer(&self.cam_buf, 0, bytemuck::bytes_of(&cam));
        let bright = Vec4ParamsGpu { a: [s.bloom_threshold, s.bloom_knee, 0.0, 0.0], b: [0.0; 4] };
        self.queue.write_buffer(&self.bright_buf, 0, bytemuck::bytes_of(&bright));
        let tone = Vec4ParamsGpu {
            a: [s.exposure, s.bloom_strength, 1.0, s.saturation],
            b: [s.vignette, s.encode_mode, 0.0, 0.0],
        };
        self.queue.write_buffer(&self.tone_buf, 0, bytemuck::bytes_of(&tone));
        let blend = if self.taa_valid { s.taa_blend_to_current } else { 1.0 };
        let taa_u = Vec4ParamsGpu {
            a: [blend, jitter_delta_uv[0], jitter_delta_uv[1], 0.0],
            b: [1.0 / w as f32, 1.0 / h as f32, 0.0, 0.0],
        };
        self.queue.write_buffer(&self.taa_buf, 0, bytemuck::bytes_of(&taa_u));
        let ssao_u = SsaoParamsGpu {
            inv_view_proj: view_proj.inverse().to_cols_array_2d(),
            view_proj: view_proj.to_cols_array_2d(),
            cam_pos: [cam_pos.x, cam_pos.y, cam_pos.z, 0.0],
            params: [s.ssao_radius_m, s.ssao_bias_m, s.ssao_strength, s.ssao_contrast_pow],
            params2: [w as f32, h as f32, s.ssao_taps as f32, 0.0],
        };
        self.queue.write_buffer(&self.ssao_buf, 0, bytemuck::bytes_of(&ssao_u));

        // Cone/particle uniforms are frame-dependent (view basis).
        if let Some(cs) = self.cone_settings {
            let axis = cs.axis.normalize_or_zero();
            let cu = ConeUniformsGpu {
                view_proj: view_proj.to_cols_array_2d(),
                cam_pos: [cam_pos.x, cam_pos.y, cam_pos.z, 0.0],
                cone_axis: [axis.x, axis.y, axis.z, cs.height_m],
                params: [cs.intensity, time, cs.noise_scale, cs.falloff_pow],
                color: [cs.color[0], cs.color[1], cs.color[2], 1.0],
            };
            self.queue.write_buffer(&self.cone_buf, 0, bytemuck::bytes_of(&cu));
        }
        if self.particle_insts.is_some() {
            let inv = view_proj.inverse();
            let right = inv.col(0).truncate().normalize_or_zero();
            let up = inv.col(1).truncate().normalize_or_zero();
            let pu = ParticleUniformsGpu {
                view_proj: view_proj.to_cols_array_2d(),
                cam_right: [right.x, right.y, right.z, 0.0],
                cam_up: [up.x, up.y, up.z, 0.0],
                params: [self.particle_alpha, time, 0.0, 0.0],
            };
            self.queue.write_buffer(&self.particle_buf, 0, bytemuck::bytes_of(&pu));
        }

        let lv = crate::render::light_matrix(light_dir, Vec3::new(0.0, 1.5, 0.0));
        let vbuf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wh-v"),
            contents: bytemuck::cast_slice(verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let ibuf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wh-i"),
            contents: bytemuck::cast_slice(idx),
            usage: wgpu::BufferUsages::INDEX,
        });
        let sbuf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wh-shadow-i"),
            contents: bytemuck::cast_slice(shadow_idx),
            usage: wgpu::BufferUsages::INDEX,
        });
        for pl in placements {
            if let Some(gpu) = self.props.iter().find(|p| p.asset_id == pl.asset_id) {
                let mu = ModelU { m: pl.matrix.to_cols_array_2d(), tint: pl.tint };
                self.queue.write_buffer(&gpu.model_buf, 0, bytemuck::bytes_of(&mu));
            }
        }

        let mk_hdr_tex = |device: &wgpu::Device, label: &str, tw: u32, th: u32, samples: u32, extra: wgpu::TextureUsages| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: tw, height: th, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: samples,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | extra,
                view_formats: &[],
            })
        };
        let msaa_tex = mk_hdr_tex(&self.device, "msaa-hdr", w, h, SAMPLES, wgpu::TextureUsages::empty());
        let hdr_tex = mk_hdr_tex(&self.device, "hdr", w, h, 1, wgpu::TextureUsages::COPY_SRC);
        let depth_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("depth-msaa"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: SAMPLES,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let half_w = (w / 2).max(1);
        let half_h = (h / 2).max(1);
        let quarter_w = (w / 4).max(1);
        let quarter_h = (h / 4).max(1);
        let ao_tex = mk_hdr_tex(&self.device, "ao-half", half_w, half_h, 1, wgpu::TextureUsages::empty());
        let bloom_a = mk_hdr_tex(&self.device, "bloom-a", quarter_w, quarter_h, 1, wgpu::TextureUsages::empty());
        let bloom_b = mk_hdr_tex(&self.device, "bloom-b", quarter_w, quarter_h, 1, wgpu::TextureUsages::empty());
        let taa_out = mk_hdr_tex(&self.device, "taa-out", w, h, 1, wgpu::TextureUsages::COPY_SRC);
        let out_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ldr-out"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            // Raw Unorm on purpose: the tonemap shader performs the
            // sRGB/pow encode itself (see post_hdr::TONEMAP_BODY).
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });

        let shadow_cam_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("shadow-cam"),
            contents: bytemuck::bytes_of(&lv.to_cols_array_2d()),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let shadow_bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shadow-bind"),
            layout: &self.shadow_layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: shadow_cam_buf.as_entire_binding() }],
        });

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        // Shadow pass (warehouse casters only; prop shadows are not
        // cast into the directional map — same documented v0.3
        // limitation, contact grounding via baked AO + falloff).
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.shadow_pipe);
            pass.set_bind_group(0, &shadow_bind, &[]);
            pass.set_vertex_buffer(0, vbuf.slice(..));
            pass.set_index_buffer(sbuf.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..shadow_idx.len() as u32, 0, 0..1);
        }
        // Scene HDR pass: MSAA color resolves into hdr_tex; the
        // multisampled depth is STORED for the SSAO pass.
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene-hdr"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &msaa_tex.create_view(&Default::default()),
                    depth_slice: None,
                    resolve_target: Some(&hdr_tex.create_view(&Default::default())),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r: (s.hemi_sky[0] * (0.10 + 1.6 * s.env_intensity)) as f64, g: (s.hemi_sky[1] * (0.10 + 1.6 * s.env_intensity)) as f64, b: (s.hemi_sky[2] * (0.10 + 1.6 * s.env_intensity)) as f64, a: 1.0 }),
                        store: wgpu::StoreOp::Discard,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_tex.create_view(&Default::default()),
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.pipe);
            pass.set_bind_group(0, &self.main_bind, &[]);
            pass.set_vertex_buffer(0, vbuf.slice(..));
            pass.set_index_buffer(ibuf.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..idx.len() as u32, 0, 0..1);
            pass.set_pipeline(&self.prop_pipe);
            pass.set_bind_group(0, &self.main_bind, &[]);
            for pl in placements {
                if let Some(gpu) = self.props.iter().find(|p| p.asset_id == pl.asset_id) {
                    pass.set_bind_group(1, &gpu.bind, &[]);
                    pass.set_vertex_buffer(0, gpu.vbuf.slice(..));
                    pass.set_index_buffer(gpu.ibuf.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..gpu.n_idx, 0, 0..1);
                }
            }
            // Additive volumetrics/particles composite in HDR before
            // resolve so bloom/AO-ordering stays sane.
            if let Some((cv, ci, n_idx)) = &self.cone_geo {
                pass.set_pipeline(&self.cone_pipe);
                pass.set_bind_group(0, &self.cone_bind, &[]);
                pass.set_vertex_buffer(0, cv.slice(..));
                pass.set_index_buffer(ci.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..*n_idx, 0, 0..1);
            }
            if let Some((inst_buf, n_inst)) = &self.particle_insts {
                pass.set_pipeline(&self.particle_pipe);
                pass.set_bind_group(0, &self.particle_bind, &[]);
                pass.set_vertex_buffer(0, self.particle_quad.slice(..));
                pass.set_vertex_buffer(1, inst_buf.slice(..));
                pass.draw(0..6, 0..*n_inst);
            }
        }

        // SSAO from the stored multisampled depth (sample 0).
        {
            let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ssao-bind"),
                layout: &self.ssao_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.ssao_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&depth_tex.create_view(&Default::default())) },
                ],
            });
            self.draw_fullscreen(&mut encoder, "ssao", &self.ssao_pipe, &bind, &ao_tex.create_view(&Default::default()));
        }
        // Bloom: bright -> A, then two H/V separable rounds
        // (A->B->A per round) = 4 blur passes total.
        let hdr_view = hdr_tex.create_view(&Default::default());
        let bloom_a_view = bloom_a.create_view(&Default::default());
        let bloom_b_view = bloom_b.create_view(&Default::default());
        {
            let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bright-bind"),
                layout: &self.bright_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.bright_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&hdr_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                ],
            });
            self.draw_fullscreen(&mut encoder, "bloom-bright", &self.bright_pipe, &bind, &bloom_a_view);
        }
        let blur_pass = |enc: &mut wgpu::CommandEncoder, dev: &wgpu::Device, label: &str, src: &wgpu::TextureView, buf: &wgpu::Buffer, dst: &wgpu::TextureView, me: &Self| {
            let bind = dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &me.blur_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(src) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&me.sampler) },
                ],
            });
            me.draw_fullscreen(enc, label, &me.blur_pipe, &bind, dst);
        };
        blur_pass(&mut encoder, &self.device, "bloom-blur-h1", &bloom_a_view, &self.blur_buf_h, &bloom_b_view, self);
        blur_pass(&mut encoder, &self.device, "bloom-blur-v1", &bloom_b_view, &self.blur_buf_v, &bloom_a_view, self);
        blur_pass(&mut encoder, &self.device, "bloom-blur-h2", &bloom_a_view, &self.blur_buf_h, &bloom_b_view, self);
        blur_pass(&mut encoder, &self.device, "bloom-blur-v2", &bloom_b_view, &self.blur_buf_v, &bloom_a_view, self);

        // TAA resolve against the read history slot, then copy the
        // resolve into the write slot for the next frame.
        let read_idx = self.history_read_idx;
        let write_idx = 1 - read_idx;
        let taa_out_view = taa_out.create_view(&Default::default());
        {
            let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("taa-bind"),
                layout: &self.taa_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.taa_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&hdr_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&self.history_views[read_idx]) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                ],
            });
            self.draw_fullscreen(&mut encoder, "taa", &self.taa_pipe, &bind, &taa_out_view);
        }
        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo { texture: &taa_out, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyTextureInfo { texture: &self.history[write_idx], mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        self.history_read_idx = write_idx;
        self.taa_valid = true;

        // Tonemap (+ bloom additive, AO on the scene term) -> bytes.
        {
            let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tonemap-bind"),
                layout: &self.tone_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.tone_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&taa_out_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&bloom_a_view) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&ao_tex.create_view(&Default::default())) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                ],
            });
            self.draw_fullscreen(&mut encoder, "tonemap", &self.tonemap_pipe, &bind, &out_tex.create_view(&Default::default()));
        }

        // Readback (render_draw.rs pattern, at this renderer's size).
        let unpadded = (w * 4) as usize;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize;
        let padded = ((unpadded + align - 1) / align) * align;
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: (padded * h as usize) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: &out_tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(padded as u32), rows_per_image: Some(h) },
            },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        self.queue.submit([encoder.finish()]);
        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(wgpu::PollType::Wait).map_err(|_| RenderError::ReadbackTimeout)?;
        rx.recv().map_err(|_| RenderError::ReadbackTimeout)?.map_err(|e| RenderError::Device(e.to_string()))?;
        let data = slice.get_mapped_range();
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for row in 0..h as usize {
            let start = row * padded;
            rgba.extend_from_slice(&data[start..start + unpadded]);
        }
        drop(data);
        readback.unmap();
        let mut png_bytes = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut png_bytes, w, h);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Eight);
            let mut wr = enc.write_header().map_err(|e| RenderError::Device(e.to_string()))?;
            wr.write_image_data(&rgba).map_err(|e| RenderError::Device(e.to_string()))?;
        }
        Ok(Frame {
            png_bytes,
            rgba,
            adapter_info: self.adapter_info().0.to_string(),
            backend: self.adapter_info().1.to_string(),
            frame_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

fn write_light_records(
    queue: &wgpu::Queue,
    buf: &wgpu::Buffer,
    points: &[PointLight],
    spots: &[SpotLight],
    point_scale: f32,
) {
    let zero = GpuLightRec { pos_range: [0.0; 4], dir_spot: [0.0; 4], color_intensity: [0.0; 4] };
    let mut recs = [zero; 12];
    for (i, l) in points.iter().take(MAX_POINT_LIGHTS as usize).enumerate() {
        let inten = l.intensity * point_scale; // candela
        recs[i] = GpuLightRec {
            pos_range: [l.pos.x, l.pos.y, l.pos.z, l.range],
            dir_spot: [0.0, 0.0, 0.0, 1.0],
            color_intensity: [l.color[0] * inten, l.color[1] * inten, l.color[2] * inten, 0.0],
        };
    }
    for (j, l) in spots.iter().take(MAX_SPOT_LIGHTS as usize).enumerate() {
        let d = l.dir.normalize_or_zero();
        recs[8 + j] = GpuLightRec {
            pos_range: [l.pos.x, l.pos.y, l.pos.z, l.range],
            dir_spot: [d.x, d.y, d.z, l.cos_outer],
            color_intensity: [l.color[0] * l.intensity, l.color[1] * l.intensity, l.color[2] * l.intensity, 0.0],
        };
    }
    queue.write_buffer(buf, 0, bytemuck::cast_slice(&recs));
}
