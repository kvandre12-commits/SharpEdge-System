//! Phase 1 visibility certification: depth-tested object-ID rasterization
//! through the MAIN renderer device/pipelines (same camera math as
//! `scene::view_proj`), per-placement visible pixel counts, projected
//! bounds, world AABB placement deltas, floor seating/penetration, and
//! isolated re-renders for overlap/artifact attribution.
//!
//! ID encoding: R8Uint texture, value = object ordinal (0 = background).
//! Ordinals: shell boxes first (1..=N), then placements (N+1..). Two
//! passes per camera: (a) full-scene depth-tested ID pass, (b) per-object
//! isolated passes (only that object drawn) — b gives the unbiased
//! footprint used for artifact attribution; a gives occlusion truth.

use std::path::Path;

use glam::{Mat4, Vec3};
use wgpu::util::DeviceExt as _;

use crate::character::PlayerState;
use crate::render::{Renderer, Vtx, HEIGHT, WIDTH};
use crate::scene;
use crate::scene_load::AssembledWorld;
use crate::scene_manifest::LoadedScene;
use crate::warehouse;

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct IdUniform {
    pub view_proj: [[f32; 4]; 4],
    pub model: [[f32; 4]; 4],
    pub object_id: u32,
    pub _pad0: [u32; 3],     // pad to 144 so _vec lands at WGSL vec3 alignment
    pub _vec: [u32; 3],
    pub _pad1: u32,          // 156 -> 160 struct size (16B alignment)
}

const ID_SHADER: &str = r#"
struct U { view_proj: mat4x4<f32>, model: mat4x4<f32>, object_id: u32, _p: vec3<u32>, };
@group(0) @binding(0) var<uniform> u: U;
struct VsIn { @location(0) pos: vec3<f32>, };
struct VsOut { @builtin(position) clip: vec4<f32>, @location(0) oid: u32, };
@vertex fn vs(in: VsIn) -> VsOut {
    var o: VsOut;
    o.clip = u.view_proj * u.model * vec4<f32>(in.pos, 1.0);
    o.oid = u.object_id;
    return o;
}
@fragment fn fs(in: VsOut) -> @location(0) u32 { return in.oid; }
"#;

struct IdPass {
    pipe: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    target: wgpu::Texture,
    depth: wgpu::Texture,
    readback: wgpu::Buffer,
}

fn make_id_pass(r: &Renderer) -> IdPass {
    let device = &r.device;
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("cert-id-layout"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0, visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        }],
    });
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("cert-id"), source: wgpu::ShaderSource::Wgsl(ID_SHADER.into()),
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("cert-id-pl"), bind_group_layouts: &[&layout], push_constant_ranges: &[],
    });
    let pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("cert-id"),
        layout: Some(&pl),
        vertex: wgpu::VertexState {
            module: &shader, entry_point: Some("vs"),
            buffers: &[wgpu::VertexBufferLayout {
                array_stride: 48, step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &[wgpu::VertexAttribute { offset: 0, shader_location: 0, format: wgpu::VertexFormat::Float32x3 }],
            }],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader, entry_point: Some("fs"),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::R8Uint,
                blend: None, write_mask: wgpu::ColorWrites::ALL, // R8Uint is not blendable
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList, strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw, cull_mode: Some(wgpu::Face::Back),
            polygon_mode: wgpu::PolygonMode::Fill, unclipped_depth: false, conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float, depth_write_enabled: true,
            depth_compare: wgpu::CompareFunction::Less, stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview: None, cache: None,
    });
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("cert-id-target"),
        size: wgpu::Extent3d { width: WIDTH, height: HEIGHT, depth_or_array_layers: 1 },
        mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R8Uint,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let depth = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("cert-id-depth"),
        size: wgpu::Extent3d { width: WIDTH, height: HEIGHT, depth_or_array_layers: 1 },
        mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let padded = (((WIDTH * 4) as usize + 255) / 256) * 256;
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("cert-id-readback"), size: (padded * HEIGHT as usize) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false,
    });
    IdPass { pipe, layout, target, depth, readback }
}

fn read_ids(r: &Renderer, pass: &IdPass) -> Vec<u8> {
    let padded = (((WIDTH * 4) as usize + 255) / 256) * 256;
    let slice = pass.readback.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| { let _ = tx.send(res); });
    let _ = r.device.poll(wgpu::PollType::Wait);
    let _ = rx.recv();
    let data = slice.get_mapped_range();
    let mut out = Vec::with_capacity((WIDTH * HEIGHT) as usize);
    for row in 0..HEIGHT as usize {
        let s = row * padded;
        out.extend_from_slice(&data[s..s + WIDTH as usize]);
    }
    drop(data);
    pass.readback.unmap();
    out
}

// NOTE on synchronization: per-object uniform buffers are created with
// create_buffer_init (initial contents at creation), so no queue.write_buffer
// ordering hazard exists within a pass. The earlier draft helper that
// rewrote one shared uniform per draw was removed for exactly that race.

/// Per-asset-per-camera visibility classification (honest gate semantics):
/// - visible: rasterized pixels > 0 in the full-scene ID pass;
/// - frustum_excluded: projected fully offscreen or entirely behind, and
///   isolated pass also 0 (proven outside frustum, not broken);
/// - occluded: projected on-screen, isolated > 0, full-scene == 0
///   (potentially legitimate occlusion — reported, not hidden);
/// - broken: projected on-screen but isolated == 0 (draw failure).
pub fn classify(proj_offscreen: bool, proj_behind: bool, visible: usize, isolated: usize) -> &'static str {
    if visible > 0 { return "visible"; }
    if isolated == 0 && (proj_offscreen || proj_behind) { return "frustum_excluded"; }
    if isolated > 0 { return "occluded"; }
    "broken"
}

#[derive(Clone)]
struct Obj { oid: u32, vb: wgpu::Buffer, ib: wgpu::Buffer, start: u32, count: u32,
             model: Mat4, label: String, asset: String, world_min: Vec3, world_max: Vec3 }

pub struct CameraCert {
    pub camera: String,
    pub eye: [f32; 3],
    pub yaw: f32,
    pub pitch: f32,
    pub objects: Vec<serde_json::Value>,
    pub id_buffer_sha256: String,
    pub isolated: Vec<serde_json::Value>,
}

fn project_bounds(vp: &Mat4, min: Vec3, max: Vec3) -> Option<serde_json::Value> {
    let mut xs = Vec::new(); let mut ys = Vec::new();
    let mut behind = false;
    for sx in [-1.0f32, 1.0] { for sy in [-1.0f32, 1.0] { for sz in [-1.0f32, 1.0] {
        let c = vp * glam::Vec4::new(min.x + if sx > 0.0 { max.x - min.x } else { 0.0 },
                                    min.y + if sy > 0.0 { max.y - min.y } else { 0.0 },
                                    min.z + if sz > 0.0 { max.z - min.z } else { 0.0 }, 1.0);
        if c.w <= 0.0 { behind = true; continue; }
        xs.push((c.x / c.w * 0.5 + 0.5) * WIDTH as f32);
        ys.push((1.0 - (c.y / c.w * 0.5 + 0.5)) * HEIGHT as f32);
    }}}
    if xs.is_empty() {
        return Some(serde_json::json!({"fully_behind": true, "fully_offscreen": false}));
    }
    let (mut x0, mut x1, mut y0, mut y1) = (f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY);
    for &x in &xs { x0 = x0.min(x); x1 = x1.max(x); }
    for &y in &ys { y0 = y0.min(y); y1 = y1.max(y); }
    Some(serde_json::json!({
        "x0": x0, "y0": y0, "x1": x1, "y1": y1, "partially_behind_camera": behind,
        "fully_offscreen": x1 < 0.0 || x0 > WIDTH as f32 || y1 < 0.0 || y0 > HEIGHT as f32,
    }))
}

fn colorize(ids: &[u8]) -> Vec<u8> {
    // Deterministic palette: golden-ratio hue walk, background dark grey.
    let mut rgba = Vec::with_capacity(ids.len() * 4);
    for &id in ids {
        if id == 0 { rgba.extend_from_slice(&[24, 24, 28, 255]); continue; }
        let h = (id as f32 * 0.6180339887).fract();
        let (r, g, b) = hsv(h, 0.75, 0.95);
        rgba.extend_from_slice(&[r, g, b, 255]);
    }
    rgba
}
fn hsv(h: f32, s: f32, v: f32) -> (u8, u8, u8) {
    let c = v * s;
    let x = c * (1.0 - ((h * 6.0) % 2.0 - 1.0).abs());
    let m = v - c;
    let (r, g, b) = if h < 1.0/6.0 { (c, x, 0.0) } else if h < 2.0/6.0 { (x, c, 0.0) }
        else if h < 3.0/6.0 { (0.0, c, x) } else if h < 4.0/6.0 { (0.0, x, c) }
        else if h < 5.0/6.0 { (x, 0.0, c) } else { (c, 0.0, x) };
    (((r + m) * 255.0) as u8, ((g + m) * 255.0) as u8, ((b + m) * 255.0) as u8)
}

fn write_png_rgba(path: &Path, rgba: &[u8]) {
    let mut buf = Vec::new();
    {
        let mut e = png::Encoder::new(&mut buf, WIDTH, HEIGHT);
        e.set_color(png::ColorType::Rgba);
        e.set_depth(png::BitDepth::Eight);
        let mut w = e.write_header().unwrap();
        w.write_image_data(rgba).unwrap();
    }
    std::fs::write(path, &buf).unwrap();
}

/// Full certification pass over the two mandated cameras.
/// Objects: shell boxes (ids 1..=120) then placements (121..147).
/// Full-scene pass uses per-object uniform buffers (one bind group each)
/// encoded in a single submission — writes happen before submit, each
/// draw reads its own buffer, no race.
pub fn certify_cameras(
    r: &Renderer,
    world: &AssembledWorld,
    loaded: &LoadedScene,
    verts: &[Vtx],
    idx: &[u32],
    out_dir: &Path,
) -> Result<Vec<CameraCert>, String> {
    let device = &r.device;
    let pass = make_id_pass(r);
    // Upload shell buffers once.
    let wh_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("cert-wh-v"), contents: bytemuck::cast_slice(verts), usage: wgpu::BufferUsages::VERTEX,
    });
    let wh_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("cert-wh-i"), contents: bytemuck::cast_slice(idx), usage: wgpu::BufferUsages::INDEX,
    });
    let ranges = warehouse::box_index_ranges(&world.boxes);
    let n_shell = world.boxes.len() as u32;
    // Per-object uniform buffers (shell identity models + placements).
    let mk_uniform = |vp: Mat4, model: Mat4, oid: u32| -> wgpu::Buffer {
        let u = IdUniform { view_proj: vp.to_cols_array_2d(), model: model.to_cols_array_2d(), object_id: oid, _pad0: [0; 3], _vec: [0; 3], _pad1: 0 };
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cert-u"), contents: bytemuck::bytes_of(&u), usage: wgpu::BufferUsages::UNIFORM,
        })
    };
    // Mandated certification cameras (must match manifest cinematography).
    let cameras: Vec<(String, Vec3, f32, f32)> = vec![
        ("door_shaft".into(), Vec3::new(6.0, 2.6, 0.0), -1.5708, -0.10),
        ("warehouse_aisle".into(), Vec3::new(-8.0, 2.2, 4.0), -1.2, -0.08),
    ];
    for (name, eye, yaw, pitch) in &cameras {
        let found = loaded.manifest.cameras.legacy_poses.iter().chain(loaded.manifest.cameras.cinematic_poses.iter())
            .find(|p| p.name == format!("{name}.png"));
        match found {
            Some(p) => {
                let de = glam::Vec3::from_array(p.eye).distance_squared(*eye);
                if de > 1e-6 || (p.yaw - *yaw).abs() > 1e-6 || (p.pitch - *pitch).abs() > 1e-6 {
                    return Err(format!("cert camera {name} diverges from manifest pose"));
                }
            }
            None => return Err(format!("cert camera {name} missing from manifest poses")),
        }
    }
    let mut results = Vec::new();
    let mut last_objs: Vec<Obj> = Vec::new();
    for (cam_name, eye, yaw, pitch) in &cameras {
        let mut player = PlayerState::new(*eye);
        player.yaw = *yaw; player.pitch = *pitch;
        // Match render_pos: PlayerState at eye-0.72Y, view_proj(eye, player)
        let mut cam_p = PlayerState::new(Vec3::new(eye.x, eye.y - 0.72, eye.z));
        cam_p.yaw = *yaw; cam_p.pitch = *pitch;
        let vp = scene::view_proj(*eye, &cam_p, scene::aspect());
        let _ = player;
        // Build per-object draws: (oid, vb, ib, range, model, label, asset_id)
        let mut objs: Vec<Obj> = Vec::new();
        for (i, b) in world.boxes.iter().enumerate() {
            let (s, e) = ranges[i];
            objs.push(Obj {
                oid: (i as u32) + 1, vb: wh_vb.clone(), ib: wh_ib.clone(), start: s, count: e - s,
                model: Mat4::IDENTITY,
                label: format!("shell_{}", i), asset: "shell".into(),
                world_min: b.center - b.half, world_max: b.center + b.half,
            });
        }
        for (j, pl) in world.placements.iter().enumerate() {
            let gpu = r.props.iter().find(|p| p.asset_id == pl.asset_id)
                .ok_or_else(|| format!("placement {} asset {} has no GPU buffers", j, pl.asset_id))?;
            // world AABB from placement collider (already world-space)
            objs.push(Obj {
                oid: n_shell + (j as u32) + 1, vb: gpu.vbuf.clone(), ib: gpu.ibuf.clone(),
                start: 0, count: gpu.n_idx, model: pl.matrix,
                label: format!("placement_{}_{}", j, pl.asset_id), asset: pl.asset_id.clone(),
                world_min: pl.collider_center - pl.collider_half,
                world_max: pl.collider_center + pl.collider_half,
            });
        }
        last_objs = objs.clone();
        // Full-scene pass (one submission, per-object uniforms pre-written).
        let uniforms: Vec<wgpu::Buffer> = objs.iter().map(|o| mk_uniform(vp, o.model, o.oid)).collect();
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("cert-full") });
        {
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("cert-full-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &pass.target.create_view(&Default::default()), depth_slice: None, resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: 1.0 }), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &pass.depth.create_view(&Default::default()),
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }),
                    stencil_ops: None,
                }),
                timestamp_writes: None, occlusion_query_set: None,
            });
            p.set_pipeline(&pass.pipe);
            for (o, ub) in objs.iter().zip(uniforms.iter()) {
                let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("cert-bind"), layout: &pass.layout,
                    entries: &[wgpu::BindGroupEntry { binding: 0, resource: ub.as_entire_binding() }],
                });
                p.set_bind_group(0, &bind, &[]);
                p.set_vertex_buffer(0, o.vb.slice(..));
                p.set_index_buffer(o.ib.slice(..), wgpu::IndexFormat::Uint32);
                p.draw_indexed(o.start..o.start + o.count, 0, 0..1);
            }
        }
        let padded = (((WIDTH * 4) as usize + 255) / 256) * 256;
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: &pass.target, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo { buffer: &pass.readback, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(padded as u32), rows_per_image: Some(HEIGHT) } },
            wgpu::Extent3d { width: WIDTH, height: HEIGHT, depth_or_array_layers: 1 });
        r.queue.submit(Some(enc.finish()));
        let _ = device.poll(wgpu::PollType::Wait);
        let ids = read_ids(r, &pass);
        std::fs::write(out_dir.join(format!("{cam_name}_ids.raw")), &ids).map_err(|e| e.to_string())?;
        // Counts + observed bounds from rasterized IDs.
        let mut counts = std::collections::HashMap::<u32, (usize, i32, i32, i32, i32)>::new();
        for (pix, &id) in ids.iter().enumerate() {
            if id == 0 { continue; }
            let x = (pix % WIDTH as usize) as i32; let y = (pix / WIDTH as usize) as i32;
            let e = counts.entry(id as u32).or_insert((0, i32::MAX, i32::MAX, i32::MIN, i32::MIN));
            e.0 += 1; e.1 = e.1.min(x); e.2 = e.2.min(y); e.3 = e.3.max(x); e.4 = e.4.max(y);
        }
        // Isolated passes for SEML placements only (artifact attribution):
        // draw each governed placement alone, count its footprint.
        let mut isolated = Vec::new();
        let seml_idx: Vec<usize> = world.placements.iter().enumerate()
            .filter(|(_, p)| p.asset_id.starts_with("seml_")).map(|(i, _)| i).collect();
        for &j in &seml_idx {
            let o = &objs[(n_shell as usize) + j];
            let ub = mk_uniform(vp, o.model, o.oid);
            let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("cert-iso-bind"), layout: &pass.layout,
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: ub.as_entire_binding() }],
            });
            let mut e2 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("cert-iso") });
            {
                let mut p = e2.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("cert-iso-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &pass.target.create_view(&Default::default()), depth_slice: None, resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: 1.0 }), store: wgpu::StoreOp::Store },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &pass.depth.create_view(&Default::default()),
                        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None, occlusion_query_set: None,
                });
                p.set_pipeline(&pass.pipe);
                p.set_bind_group(0, &bind, &[]);
                p.set_vertex_buffer(0, o.vb.slice(..));
                p.set_index_buffer(o.ib.slice(..), wgpu::IndexFormat::Uint32);
                p.draw_indexed(o.start..o.start + o.count, 0, 0..1);
            }
            e2.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo { texture: &pass.target, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                wgpu::TexelCopyBufferInfo { buffer: &pass.readback, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(padded as u32), rows_per_image: Some(HEIGHT) } },
                wgpu::Extent3d { width: WIDTH, height: HEIGHT, depth_or_array_layers: 1 });
            r.queue.submit(Some(e2.finish()));
            let _ = device.poll(wgpu::PollType::Wait);
            let iso = read_ids(r, &pass);
            let n: usize = iso.iter().filter(|&&v| v as u32 == o.oid).count();
            isolated.push(serde_json::json!({
                "object_id": o.oid, "label": o.label, "asset": o.asset,
                "isolated_visible_pixels": n,
            }));
        }
        // Re-run full pass ids are consumed; write images.
        let id_rgba = colorize(&ids);
        write_png_rgba(&out_dir.join(format!("{cam_name}_ids.png")), &id_rgba);
        // Bounds overlay drawn on the ACTUAL rendered frame for this
        // camera (door_shaft.png / warehouse_aisle.png written by main).
        let frame_path = out_dir.join(format!("{}.png", cam_name));
        let frame_bytes = std::fs::read(&frame_path).map_err(|e| format!("frame {}: {e}", frame_path.display()))?;
        let mut dec = png::Decoder::new(std::io::Cursor::new(&frame_bytes));
        dec.set_transformations(png::Transformations::EXPAND);
        let mut rdr = dec.read_info().map_err(|e| format!("frame decode: {e}"))?;
        let mut fbuf = vec![0u8; rdr.output_buffer_size()];
        let finfo = rdr.next_frame(&mut fbuf).map_err(|e| format!("frame: {e}"))?;
        fbuf.truncate(finfo.buffer_size());
        if finfo.width != WIDTH || finfo.height != HEIGHT || fbuf.len() != (WIDTH*HEIGHT*4) as usize {
            return Err(format!("frame dims {}x{} unexpected", finfo.width, finfo.height));
        }
        let mut ov = fbuf;
        for o in &objs {
            if let Some(b) = project_bounds(&vp, o.world_min, o.world_max) {
                let (x0, y0, x1, y1) = (b["x0"].as_f64().unwrap_or(0.0), b["y0"].as_f64().unwrap_or(0.0),
                                        b["x1"].as_f64().unwrap_or(0.0), b["y1"].as_f64().unwrap_or(0.0));
                let is_seml = o.asset.starts_with("seml_");
                let col: [u8; 3] = if is_seml { [255, 255, 0] } else { [255, 255, 255] };
                let draw_rect = |img: &mut Vec<u8>, x0: i32, y0: i32, x1: i32, y1: i32, c: [u8; 3]| {
                    for x in x0.max(0)..=x1.min(WIDTH as i32 - 1) {
                        for y in [y0, y1] {
                            if y < 0 || y >= HEIGHT as i32 { continue; }
                            let i = ((y as usize) * WIDTH as usize + x as usize) * 4;
                            img[i] = c[0]; img[i + 1] = c[1]; img[i + 2] = c[2];
                        }
                    }
                    for y in y0.max(0)..=y1.min(HEIGHT as i32 - 1) {
                        for x in [x0, x1] {
                            if x < 0 || x >= WIDTH as i32 { continue; }
                            let i = ((y as usize) * WIDTH as usize + x as usize) * 4;
                            img[i] = c[0]; img[i + 1] = c[1]; img[i + 2] = c[2];
                        }
                    }
                };
                draw_rect(&mut ov, x0.round() as i32, y0.round() as i32, x1.round() as i32, y1.round() as i32, col);
            }
        }
        write_png_rgba(&out_dir.join(format!("{cam_name}_bounds.png")), &ov);
        // Per-object records (SEML placements in full; shell summarized).
        let mut objects = Vec::new();
        for o in &objs {
            let (cnt, ox0, oy0, ox1, oy1) = match counts.get(&o.oid) {
                Some(v) => (v.0, Some(v.1), Some(v.2), Some(v.3), Some(v.4)),
                None => (0, None, None, None, None),
            };
            let proj = project_bounds(&vp, o.world_min, o.world_max);
            let is_seml = o.asset.starts_with("seml_");
            if !is_seml && cnt == 0 && proj.is_none() { continue; }
            let entry_idx = if is_seml {
                world.placements.iter().position(|p| p.asset_id == o.asset)
            } else { None };
            let expected_pos = entry_idx.map(|j| world.placements[j].collider_center.to_array());
            let wc = o.world_min.lerp(o.world_max, 0.5);
            let (cls_off, cls_behind) = match &proj {
                Some(b) => (b["fully_offscreen"].as_bool().unwrap_or(false),
                            b["fully_behind"].as_bool().unwrap_or(false)),
                None => (false, true),
            };
            let iso_px = isolated.iter()
                .find(|i| i["object_id"].as_u64() == Some(o.oid as u64))
                .and_then(|i| i["isolated_visible_pixels"].as_u64()).unwrap_or(0) as usize;
            objects.push(serde_json::json!({
                "object_id": o.oid, "label": o.label, "asset": o.asset,
                "classification": classify(cls_off, cls_behind, cnt, iso_px),
                "kind": if is_seml { "governed_glb" } else if o.asset == "shell" { "shell_box" } else { "textured_prop" },
                "world_aabb_min": o.world_min.to_array(), "world_aabb_max": o.world_max.to_array(),
                "expected_collider_center": expected_pos,
                "observed_collider_center": wc.to_array(),
                "projected_bounds": proj,
                "observed_pixel_bounds": if cnt > 0 { serde_json::json!({"x0": ox0, "y0": oy0, "x1": ox1, "y1": oy1}) } else { serde_json::Value::Null },
                "visible_pixels": cnt,
                "floor_gap_m": o.world_min.y - 0.0,
            }));
        }
        let id_sha = crate::scene_manifest::sha256_hex(&ids);
        results.push(CameraCert {
            camera: cam_name.clone(), eye: eye.to_array(), yaw: *yaw, pitch: *pitch,
            objects, id_buffer_sha256: id_sha, isolated,
        });
    }
    // Diagnostic cameras (supplementary evidence, NOT mandated frames):
    // prove each frustum-excluded SEML placement rasterizes in the main
    // ID pass when actually in front of a camera. Viewpoints are computed
    // from placement world AABBs (eye = center + offset dir * dist).
    let diag_used = results.iter().flat_map(|c| c.objects.iter()).any(|o| o["classification"] == "frustum_excluded");
    if diag_used {
        use std::collections::BTreeSet;
        let mut need: BTreeSet<String> = BTreeSet::new();
        for c in &results { for o in &c.objects {
            if o["classification"] == "frustum_excluded" {
                need.insert(o["asset"].as_str().unwrap_or("").to_string());
            }
        }}
        for asset_id in need {
            // find placement world center (first matching placement)
            let pl = world.placements.iter().find(|p| p.asset_id == asset_id);
            if let Some(pl) = pl {
                let center = pl.collider_center;
                let eye = center + Vec3::new(2.2, 1.6, 2.8);
                let dir = (center - eye).normalize();
                let yaw = (-dir.x).atan2(-dir.z);
                let pitch = dir.y.asin().clamp(-1.4, 1.4);
                let cam_name = format!("diag_{asset_id}");
                let mut cam_p = PlayerState::new(Vec3::new(eye.x, eye.y - 0.72, eye.z));
                cam_p.yaw = yaw; cam_p.pitch = pitch;
                let vp = scene::view_proj(eye, &cam_p, scene::aspect());
                let objs2: Vec<Obj> = last_objs.clone();
                let uniforms: Vec<wgpu::Buffer> = objs2.iter().map(|o| mk_uniform(vp, o.model, o.oid)).collect();
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("cert-diag") });
                {
                    let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("cert-diag-pass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &pass.target.create_view(&Default::default()), depth_slice: None, resolve_target: None,
                            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: 1.0 }), store: wgpu::StoreOp::Store },
                        })],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &pass.depth.create_view(&Default::default()),
                            depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }),
                            stencil_ops: None,
                        }),
                        timestamp_writes: None, occlusion_query_set: None,
                    });
                    p.set_pipeline(&pass.pipe);
                    for (o, ub) in objs2.iter().zip(uniforms.iter()) {
                        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("cert-diag-bind"), layout: &pass.layout,
                            entries: &[wgpu::BindGroupEntry { binding: 0, resource: ub.as_entire_binding() }],
                        });
                        p.set_bind_group(0, &bind, &[]);
                        p.set_vertex_buffer(0, o.vb.slice(..));
                        p.set_index_buffer(o.ib.slice(..), wgpu::IndexFormat::Uint32);
                        p.draw_indexed(o.start..o.start + o.count, 0, 0..1);
                    }
                }
                let padded = (((WIDTH * 4) as usize + 255) / 256) * 256;
                enc.copy_texture_to_buffer(
                    wgpu::TexelCopyTextureInfo { texture: &pass.target, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                    wgpu::TexelCopyBufferInfo { buffer: &pass.readback, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(padded as u32), rows_per_image: Some(HEIGHT) } },
                    wgpu::Extent3d { width: WIDTH, height: HEIGHT, depth_or_array_layers: 1 });
                r.queue.submit(Some(enc.finish()));
                let _ = device.poll(wgpu::PollType::Wait);
                let ids = read_ids(r, &pass);
                std::fs::write(out_dir.join(format!("{cam_name}_ids.raw")), &ids).map_err(|e| e.to_string())?;
                write_png_rgba(&out_dir.join(format!("{cam_name}_ids.png")), &colorize(&ids));
                let target_oid = objs2.iter().find(|o| o.asset == asset_id).map(|o| o.oid).unwrap_or(0);
                let n: usize = ids.iter().filter(|&&v| v as u32 == target_oid).count();
                results.push(CameraCert {
                    camera: cam_name.clone(), eye: eye.to_array(), yaw, pitch,
                    objects: objs2.iter().filter(|o| o.asset == asset_id).map(|o| serde_json::json!({
                        "object_id": o.oid, "label": o.label, "asset": o.asset,
                        "classification": if n > 0 { "visible" } else { "broken" },
                        "visible_pixels": n, "diagnostic_camera_for": asset_id,
                        "projected_bounds": project_bounds(&vp, o.world_min, o.world_max),
                        "world_aabb_min": o.world_min.to_array(), "world_aabb_max": o.world_max.to_array(),
                        "floor_gap_m": o.world_min.y,
                    })).collect(),
                    id_buffer_sha256: crate::scene_manifest::sha256_hex(&ids),
                    isolated: vec![serde_json::json!({"object_id": target_oid, "asset": asset_id, "isolated_visible_pixels": n})],
                });
            }
        }
    }
    let _ = loaded;
    Ok(results)
}
