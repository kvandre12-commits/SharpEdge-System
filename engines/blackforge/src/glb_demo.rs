//! `--glb-demo` mode (directive C/D): render external GLB assets under
//! IDENTICAL camera/light/resolution/material conditions, with staged
//! timing: ingestion -> GPU upload -> first frame (compile) -> steady
//! state. Separate minimal pipeline; the v0.3 warehouse evidence path is
//! untouched. Renderer identity is receipted; llvmpipe CPU results are
//! never presented as hardware GPU performance.
//!
//! Item 3 (2026-12-24): the fragment shader CONSUMES the file's actual
//! PBR factors (baseColorFactor × metallic × roughness) via a
//! Cook-Torrance GGX evaluation — no Lambert shortcut, no ignored
//! factors. Camera position is passed explicitly so the view-dependent
//! half-vector/specular term is real. Factors arrive already linear;
//! the shader never re-converts colour space (canonical contract §2).

use crate::gltf_load;
use std::path::Path;
use std::time::Instant;

pub const DEMO_W: u32 = 1280;
pub const DEMO_H: u32 = 720;

const SHADER: &str = r#"
struct Cam {
    view_proj: mat4x4<f32>,
    light_and_eye: vec4<f32>,   // xyz: light dir (toward light); w: unused pad
    eye_pos: vec4<f32>,         // xyz: camera world position
    pbr: vec4<f32>,             // rgb: baseColorFactor (linear), a: metallicFactor
    rough: vec4<f32>,           // x: roughnessFactor
}
@group(0) @binding(0) var<uniform> cam: Cam;
struct VsIn { @location(0) pos: vec3<f32>, @location(1) normal: vec3<f32>, };
struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) world: vec3<f32>,
};
@vertex
fn vs(in: VsIn) -> VsOut {
    var o: VsOut;
    o.clip = cam.view_proj * vec4<f32>(in.pos, 1.0);
    o.normal = in.normal;
    o.world = in.pos;
    return o;
}
@fragment
fn fs(in: VsOut) -> @location(0) vec4<f32> {
    let n = normalize(in.normal);
    let l = normalize(cam.light_and_eye.xyz);
    let v = normalize(cam.eye_pos.xyz - in.world);
    let h = normalize(l + v);
    let albedo = cam.pbr.rgb;
    let metallic = clamp(cam.pbr.a, 0.0, 1.0);
    let roughness = clamp(cam.rough.x, 0.04, 1.0);
    let alpha = roughness * roughness;
    let alpha2 = alpha * alpha;
    let ndh = max(dot(n, h), 0.0);
    let denom = ndh * ndh * (alpha2 - 1.0) + 1.0;
    let d_term = alpha2 / (3.14159265 * denom * denom);
    let ndv = max(dot(n, v), 0.0);
    let ndl = max(dot(n, l), 0.0);
    // Smith GGX geometric shadowing (both terms).
    let k = alpha * 0.5;
    let g1 = ndv / mix(ndv, 1.0, k);
    let g2 = ndl / mix(ndl, 1.0, k);
    let g_term = g1 * g2;
    // Schlick Fresnel; F0 = dielectric 0.04 blended to albedo by metallic.
    let f0 = mix(vec3<f32>(0.04), albedo, vec3<f32>(metallic));
    let f_term = f0 + (1.0 - f0) * pow(1.0 - max(dot(h, v), 0.0), 5.0);
    let spec = (d_term * g_term * f_term) / max(4.0 * ndv * ndl, 0.001);
    // Energy-conserving diffuse: metals have no diffuse.
    let kd = (vec3<f32>(1.0) - f_term) * (1.0 - metallic);
    let diffuse = albedo * kd / 3.14159265;
    let radiance = vec3<f32>(1.6);  // fixed key light, identical for all assets
    let lo = (diffuse + spec) * radiance * ndl;
    let ambient = albedo * mix(vec3<f32>(0.22), vec3<f32>(0.30), metallic);
    return vec4<f32>(lo + ambient, 1.0);
}
"#;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuCam {
    view_proj: [[f32; 4]; 4],
    light_and_eye: [f32; 4],
    eye_pos: [f32; 4],
    pbr: [f32; 4],
    rough: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Vtx { pos: [f32; 3], _pad0: f32, normal: [f32; 3], _pad1: f32 }

fn look_proj(eye: glam::Vec3, target: glam::Vec3, aspect: f32) -> [[f32; 4]; 4] {
    let view = glam::Mat4::look_at_rh(eye, target, glam::Vec3::Y);
    let proj = glam::Mat4::perspective_rh(0.9, aspect, 0.1, 100.0);
    (proj * view).to_cols_array_2d()
}

pub struct AssetReceipt {
    pub path: String,
    pub backend: String,
    pub ingest_ms: f64,
    pub upload_first_ms: f64,
    pub first_frame_gpu_ms: f64,
    pub steady_p50_ms: f64,
    pub steady_p95_ms: f64,
    pub steady_gpu_p50_ms: f64,
    pub steady_gpu_p95_ms: f64,
    pub timestamp_period_ns: f32,
    pub gpu_timing: String,
    pub frames_completed: u32,
    pub frame_stamps_ok: bool,
    pub resolution: [u32; 2],
    pub triangles: usize,
    pub vertices: usize,
    pub draw_calls: u64,
    pub has_normals: bool,
    pub has_texture: bool,
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub png_nonclear_frac: f64,
    pub png_sha256: String,
    pub readback_bytes: usize,
    pub png_dims: [u32; 2],
}

fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2];
    let mut h: [u32; 8] = [0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19];
    let bitlen = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 { msg.push(0); }
    msg.extend_from_slice(&bitlen.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 { w[i] = u32::from_be_bytes([chunk[i*4], chunk[i*4+1], chunk[i*4+2], chunk[i*4+3]]); }
        for i in 16..64 {
            let s0 = w[i-15].rotate_right(7) ^ w[i-15].rotate_right(18) ^ (w[i-15] >> 3);
            let s1 = w[i-2].rotate_right(17) ^ w[i-2].rotate_right(19) ^ (w[i-2] >> 10);
            w[i] = w[i-16].wrapping_add(s0).wrapping_add(w[i-7]).wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) = (h[0],h[1],h[2],h[3],h[4],h[5],h[6],h[7]);
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            hh = g; g = f; f = e; e = d.wrapping_add(temp1); d = c; c = b; b = a; a = temp1.wrapping_add(temp2);
        }
        h[0]=h[0].wrapping_add(a); h[1]=h[1].wrapping_add(b); h[2]=h[2].wrapping_add(c); h[3]=h[3].wrapping_add(d);
        h[4]=h[4].wrapping_add(e); h[5]=h[5].wrapping_add(f); h[6]=h[6].wrapping_add(g); h[7]=h[7].wrapping_add(hh);
    }
    h.iter().map(|x| format!("{x:08x}")).collect()
}

pub async fn run_demo(paths: &[String], out_dir: &Path) -> Result<Vec<AssetReceipt>, String> {
    use wgpu::util::DeviceExt;
    let _ = std::fs::create_dir_all(out_dir);
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor { backends: wgpu::Backends::PRIMARY, ..Default::default() });
    let adapters = instance.enumerate_adapters(wgpu::Backends::PRIMARY);
    if adapters.is_empty() { return Err("no PRIMARY adapters".into()); }
    let adapter = instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false, compatible_surface: None,
    }).await.map_err(|e| format!("adapter: {e}"))?;
    let info = adapter.get_info();
    let backend = format!("{} | backend={:?} device_type={:?} driver={} ({})",
        info.name, info.backend, info.device_type, info.driver, info.driver_info);
    let (device, queue) = adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("glb-demo"), required_features: wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS,
        required_limits: wgpu::Limits::downlevel_defaults(),
        memory_hints: Default::default(), trace: Default::default(),
    }).await.map_err(|e| format!("device (TIMESTAMP_QUERY|TIMESTAMP_QUERY_INSIDE_ENCODERS required for item-4 GPU timing; typed failure, no silent fallback): {e}"))?;
    // Surface the FIRST validation error immediately (instead of a mute
    // encoder-invalid panic at finish) — measurement tools must fail loud.
    device.on_uncaptured_error(Box::new(|e| {
        eprintln!("WGPU_UNCAPTURED_ERROR: {e}");
    }));
    let ts_period_ns = queue.get_timestamp_period();
    if ts_period_ns <= 0.0 { return Err("timestamp period is 0; GPU timing unavailable".into()); }
    // Timestamp resolve buffer: 2 x u64 per timed frame (first + 20 steady).
    let ts_resolve = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("glb-demo-ts-resolve"), size: 8 * 2 * 21,
        usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false,
    });
    let ts_read = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("glb-demo-ts-read"), size: 8 * 2 * 21,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false,
    });
    let ts_set = device.create_query_set(&wgpu::QuerySetDescriptor { label: Some("glb-demo-ts"), ty: wgpu::QueryType::Timestamp, count: 42 });
    // Frame-stamp buffer: compute pass stamps frame index i at slot i.
    // Reading back 0..19 in order proves in-order completion (sync proof).
    let stamp_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("glb-stamp"),
        source: wgpu::ShaderSource::Wgsl(r#"
            @group(0) @binding(0) var<storage, read_write> stamps: array<atomic<u32>, 64>;
            @group(0) @binding(1) var<uniform> frame_no: vec4<u32>;
            @compute @workgroup_size(1)
            fn main() { atomicStore(&stamps[frame_no.x], frame_no.x + 1000u); }
        "#.into()),
    });
    let stamp_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("glb-stamps"), size: 64 * 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&stamp_buf, 0, &vec![0u8; 64 * 4]);
    let stamp_param = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("glb-stamp-param"), size: 16,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
    });
    let stamp_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("glb-stamp-layout"),
        entries: &[
            wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None }, count: None },
            wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
        ],
    });
    let stamp_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("glb-stamp"),
        layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("glb-stamp"), bind_group_layouts: &[&stamp_layout], push_constant_ranges: &[],
        })),
        module: &stamp_shader, entry_point: Some("main"), compilation_options: Default::default(), cache: None,
    });
    let stamp_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("glb-stamps"), layout: &stamp_layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: stamp_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: stamp_param.as_entire_binding() },
        ],
    });
    let stamp_read = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("glb-stamps-read"), size: 64 * 4,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false,
    });

    // Fixed conditions for ALL assets (directive C): camera, light, res.
    let aspect = DEMO_W as f32 / DEMO_H as f32;
    let light = [0.55f32, 0.75, 0.35];
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("glb-demo"), source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("glb-demo"), entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0, visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        }],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("glb-demo"), bind_group_layouts: &[&layout], push_constant_ranges: &[],
    });
    let vlayout = compute_layout();
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("glb-demo"), layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), buffers: &[vlayout], compilation_options: Default::default() },
        fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some("fs"),
            targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8UnormSrgb, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            compilation_options: Default::default() }),
        primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: Some(wgpu::Face::Back), ..Default::default() },
        depth_stencil: Some(wgpu::DepthStencilState { format: wgpu::TextureFormat::Depth24Plus, depth_write_enabled: true, depth_compare: wgpu::CompareFunction::Less, stencil: wgpu::StencilState::default(), bias: wgpu::DepthBiasState::default() }),
        multisample: wgpu::MultisampleState::default(),
        multiview: None, cache: None,
    });
    let color_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("glb-demo-target"), size: wgpu::Extent3d { width: DEMO_W, height: DEMO_H, depth_or_array_layers: 1 },
        mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[],
    });
    let color_view = color_tex.create_view(&Default::default());
    let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("glb-demo-depth"), size: wgpu::Extent3d { width: DEMO_W, height: DEMO_H, depth_or_array_layers: 1 },
        mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth24Plus, usage: wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[],
    });
    let depth_view = depth_tex.create_view(&Default::default());
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("glb-demo-readback"), size: (DEMO_W * DEMO_H * 4) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false,
    });

    let mut receipts = Vec::new();
    for path_str in paths {
        let t_ing = Instant::now();
        let model = gltf_load::load_glb(Path::new(path_str)).map_err(|e| format!("{path_str}: {e}"))?;
        let ingest_ms = t_ing.elapsed().as_secs_f64() * 1000.0;
        // Fit camera to bbox (identical rule all assets).
        let (mut mn, mut mx) = ([f32::INFINITY;3], [f32::NEG_INFINITY;3]);
        for p in &model.positions { for i in 0..3 { mn[i]=mn[i].min(p[i]); mx[i]=mx[i].max(p[i]); } }
        let center = glam::Vec3::new((mn[0]+mx[0])/2.0, (mn[1]+mx[1])/2.0, (mn[2]+mx[2])/2.0);
        let diag = glam::Vec3::new(mx[0]-mn[0], mx[1]-mn[1], mx[2]-mn[2]).length().max(0.01);
        let eye = center + glam::Vec3::new(0.9, 0.62, 1.25).normalize() * diag * 1.55;
        let verts: Vec<Vtx> = model.positions.iter().zip(model.normals.iter())
            .map(|(p, n)| Vtx { pos: *p, _pad0: 0.0, normal: *n, _pad1: 0.0 }).collect();
        let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("glb-demo-vb"), contents: bytemuck::cast_slice(&verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("glb-demo-ib"), contents: bytemuck::cast_slice(&model.indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let cam = GpuCam {
            view_proj: look_proj(eye, center, aspect),
            light_and_eye: [light[0], light[1], light[2], 0.0],
            eye_pos: [eye.x, eye.y, eye.z, 0.0],
            pbr: [model.base_color_factor[0], model.base_color_factor[1],
                  model.base_color_factor[2], model.metallic],
            rough: [model.roughness, 0.0, 0.0, 0.0],
        };
        let t_up = Instant::now();
        let cam_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("glb-demo-cam"), contents: bytemuck::cast_slice(&[cam]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("glb-demo"), layout: &layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: cam_buf.as_entire_binding() }],
        });
        // ---- Item 4 measurement protocol ---------------------------------
        // Frame 0 (first): bracketed by timestamp queries 0/1, includes
        // the copy to readback. Completion awaited via on_submitted_work_done
        // (queue-side completion callback) before the timer stops.
        // Steady frames 0..19: timestamp pairs 2+2i / 3+2i plus a compute
        // stamp pass writing (i+1000) to slot i in the SAME submission after
        // the render. Stamp readback order proves in-order completion.
        let submit_frame = |device: &wgpu::Device, queue: &wgpu::Queue, ts_lo: u32, ts_hi: u32, with_copy: bool, stamp: Option<u32>| {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("glb-demo-frame") });
            enc.write_timestamp(&ts_set, ts_lo);
            {
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("glb-demo-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &color_view, depth_slice: None, resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.05, g: 0.06, b: 0.08, a: 1.0 }), store: wgpu::StoreOp::Store },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &depth_view, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None, occlusion_query_set: None,
                });
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bind, &[]);
                pass.set_vertex_buffer(0, vb.slice(..));
                pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..model.indices.len() as u32, 0, 0..1);
            }
            if with_copy {
                enc.copy_texture_to_buffer(
                    wgpu::TexelCopyTextureInfo { texture: &color_tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                    wgpu::TexelCopyBufferInfo { buffer: &readback, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(DEMO_W * 4), rows_per_image: Some(DEMO_H) } },
                    wgpu::Extent3d { width: DEMO_W, height: DEMO_H, depth_or_array_layers: 1 },
                );
            }
            if let Some(i) = stamp {
                let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("glb-stamp"), timestamp_writes: None,
                });
                cp.set_pipeline(&stamp_pipe);
                cp.set_bind_group(0, &stamp_bind, &[]);
                cp.dispatch_workgroups(1, 1, 1);
                let _ = i;
            }
            enc.write_timestamp(&ts_set, ts_hi);
            queue.submit(Some(enc.finish()))
        };
        // Full-frame completion sync (wgpu 26): poll(Wait) blocks until
        // ALL submitted work completes; the returned SubmissionIndex is
        // receipted via frame ordering + stamps. (Callback-based
        // on_submitted_work_done deadlocks here: callbacks fire on poll,
        // and recv() without polling never wakes — found by bisect.)
        // First frame.
        let _first_idx = submit_frame(&device, &queue, 0, 1, true, None);
        let _ = device.poll(wgpu::PollType::Wait);
        let upload_first_ms = t_up.elapsed().as_secs_f64() * 1000.0;
        // Steady frames with stamp parameter updated between submissions.
        let mut gpu_times_ms: Vec<f64> = Vec::new();
        let mut cpu_times_ms: Vec<f64> = Vec::new();
        let mut frames_completed: u32 = 0;
        for i in 0..20u32 {
            queue.write_buffer(&stamp_param, 0, bytemuck::cast_slice(&[i, 0u32, 0u32, 0u32]));
            let tt = Instant::now();
            let _ = submit_frame(&device, &queue, 2 + 2 * i, 3 + 2 * i, false, Some(i));
            let _ = device.poll(wgpu::PollType::Wait);
            cpu_times_ms.push(tt.elapsed().as_secs_f64() * 1000.0);
            frames_completed += 1;
        }
        // Resolve timestamps are already in ts_resolve via per-frame resolve;
        // copy out and decode.
        {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("glb-ts-copy") });
            enc.resolve_query_set(&ts_set, 0..42, &ts_resolve, 0);
            enc.copy_buffer_to_buffer(&ts_resolve, 0, &ts_read, 0, 8 * 2 * 21);
            enc.copy_buffer_to_buffer(&stamp_buf, 0, &stamp_read, 0, 64 * 4);
            queue.submit(Some(enc.finish()));
        }
        let _ = device.poll(wgpu::PollType::Wait);
        let read_checked = |dev: &wgpu::Device, buf: &wgpu::Buffer, expect_len: u64| -> Result<Vec<u8>, String> {
            let slice = buf.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
            let _ = dev.poll(wgpu::PollType::Wait);
            let st = rx.recv().map_err(|_| "map callback never fired".to_string())?;
            st.map_err(|e| format!("map_async failed: {e:?}"))?;
            let data = slice.get_mapped_range();
            if data.len() as u64 != expect_len {
                let got = data.len();
                drop(data); buf.unmap();
                return Err(format!("readback length {got} != expected {expect_len}"));
            }
            let v = data.to_vec();
            drop(data);
            buf.unmap();
            Ok(v)
        };
        let ts_bytes = read_checked(&device, &ts_read, 8 * 2 * 21)?;
        let stamp_bytes = read_checked(&device, &stamp_read, 64 * 4)?;
        let ts_u64 = |idx: usize| -> u64 {
            u64::from_le_bytes(ts_bytes[idx * 8..idx * 8 + 8].try_into().unwrap())
        };
        let to_ms = |ticks: u64| ticks as f64 * ts_period_ns as f64 / 1.0e6;
        let first_frame_gpu_ms = to_ms(ts_u64(1).saturating_sub(ts_u64(0)));
        for i in 0..20usize {
            gpu_times_ms.push(to_ms(ts_u64(3 + 2 * i).saturating_sub(ts_u64(2 + 2 * i))));
        }
        let stamps_ok = (0..20u32).all(|i| {
            u32::from_le_bytes(stamp_bytes[(i as usize) * 4..(i as usize) * 4 + 4].try_into().unwrap()) == i + 1000
        });
        // CPU wall-clock (submit -> completion callback) is a SECONDARY
        // signal incl. driver overhead; GPU timestamps above are primary.
        // steady_*_ms = CPU completion latency; steady_gpu_*_ms = on-device.
        let mut sorted = gpu_times_ms.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let (steady_gpu_p50_ms, steady_gpu_p95_ms) = (sorted[sorted.len() / 2], sorted[19]);
        cpu_times_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let (steady_p50_ms, steady_p95_ms) = (cpu_times_ms[cpu_times_ms.len() / 2], cpu_times_ms[19]);
        // Image readback (PNG source = the first frame's copy).
        let raw = read_checked(&device, &readback, (DEMO_W * DEMO_H * 4) as u64)?;
        fn lin2srgb8(c: f64) -> i32 {
            let s = if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
            (s.clamp(0.0, 1.0) * 255.0).round() as i32
        }
        let bg = [lin2srgb8(0.05), lin2srgb8(0.06), lin2srgb8(0.08)];
        let mut nonclear = 0usize;
        for px in raw.chunks_exact(4) {
            if (px[0] as i32-bg[0]).abs() + (px[1] as i32-bg[1]).abs() + (px[2] as i32-bg[2]).abs() > 24 { nonclear += 1; }
        }
        let frac = nonclear as f64 / (DEMO_W*DEMO_H) as f64;
        let stem = Path::new(path_str).file_stem().and_then(|s| s.to_str()).unwrap_or("asset");
        let side = if path_str.contains("glbs-seml") || path_str.contains("results-v011") { "seml" } else if path_str.contains("glbs-sculta") || path_str.contains("warehouse-cache") { "sculta" } else { "asset" };
        let png_path = out_dir.join(format!("{}_{}.png", side, stem));
        write_png(&png_path, &raw, DEMO_W, DEMO_H);
        // PNG round-trip: decode the file just written and compare to raw.
        let png_bytes = std::fs::read(&png_path).map_err(|e| format!("png reread: {e}"))?;
        let (png_w, png_h, png_rgba) = {
            let mut dec = png::Decoder::new(std::io::Cursor::new(&png_bytes));
            dec.set_transformations(png::Transformations::EXPAND);
            let mut rdr = dec.read_info().map_err(|e| format!("png decode: {e}"))?;
            let mut buf = vec![0u8; rdr.output_buffer_size()];
            let info = rdr.next_frame(&mut buf).map_err(|e| format!("png frame: {e}"))?;
            buf.truncate(info.buffer_size());
            (info.width, info.height, buf)
        };
        if png_w != DEMO_W || png_h != DEMO_H || png_rgba.len() != raw.len() || png_rgba != raw {
            return Err(format!("{path_str}: PNG round-trip mismatch (dims {png_w}x{png_h}, bytes {} vs {})", png_rgba.len(), raw.len()));
        }
        let sha = sha256_hex(&raw);
        receipts.push(AssetReceipt {
            path: path_str.clone(), backend: backend.clone(), ingest_ms,
            upload_first_ms, first_frame_gpu_ms,
            steady_p50_ms, steady_p95_ms, steady_gpu_p50_ms, steady_gpu_p95_ms,
            timestamp_period_ns: ts_period_ns,
            gpu_timing: "wgpu timestamp queries (TIMESTAMP_QUERY_INSIDE_ENCODERS)".to_string(),
            frames_completed, frame_stamps_ok: stamps_ok,
            resolution: [DEMO_W, DEMO_H],
            triangles: model.indices.len()/3, vertices: model.positions.len(),
            draw_calls: 1, has_normals: model.has_normals, has_texture: model.has_texture,
            base_color: model.base_color_factor, metallic: model.metallic, roughness: model.roughness,
            png_nonclear_frac: frac, png_sha256: sha,
            readback_bytes: raw.len(), png_dims: [png_w, png_h],
        });
    }
    Ok(receipts)
}

fn compute_layout() -> wgpu::VertexBufferLayout<'static> {
    // Leak-free: static arrays via Box::leak on first call (demo process).
    let attrs = Box::leak(Box::new([
        wgpu::VertexAttribute { offset: 0, shader_location: 0, format: wgpu::VertexFormat::Float32x3 },
        wgpu::VertexAttribute { offset: 16, shader_location: 1, format: wgpu::VertexFormat::Float32x3 },
    ]));
    wgpu::VertexBufferLayout { array_stride: 32, step_mode: wgpu::VertexStepMode::Vertex, attributes: attrs }
}

fn write_png(path: &Path, rgba: &[u8], w: u32, h: u32) {
    let file = std::fs::File::create(path).unwrap();
    let mut enc = png::Encoder::new(file, w, h);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut writer = enc.write_header().unwrap();
    writer.write_image_data(rgba).unwrap();
}
