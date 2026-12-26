//! Frame-time benchmark (--bench): times the HDR renderer on the
//! BLACK FORGE scene at a fixed shot, reporting CPU wall per frame,
//! readback-inclusive. GPU timestamps are used only when the adapter
//! advertises TIMESTAMP_QUERY. Software adapters are labeled software
//! in every number this tool emits — no hardware claims without
//! adapter evidence.

use glam::Vec3;
use std::time::Instant;

use crate::atlas;
use crate::forge_camera::forge_shot_at;
use crate::forge_world::{build_forge, door_meshes, forge_machinery_meshes};
use crate::render::{warehouse_vertices, PointLight};
use crate::render_hdr::{RendererHdr, SpotLight};
use crate::scene;
use crate::warehouse::{box_index_ranges, tessellate};

pub struct BenchResult {
    pub width: u32,
    pub height: u32,
    pub frames: usize,
    pub mean_ms: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub fps: f64,
    pub adapter: String,
    pub is_software: bool,
    pub triangles: usize,
    pub draw_calls_est: usize,
}

fn percentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() { return 0.0; }
    let i = ((sorted.len() - 1) as f64 * q).round() as usize;
    sorted[i.min(sorted.len() - 1)]
}

pub async fn run_bench(width: u32, height: u32, frames: usize, shot_frame: usize) -> Result<BenchResult, String> {
    let atlas = atlas::build_atlas();
    let mut renderer = RendererHdr::new(&atlas, &[], width, height).await
        .map_err(|e| format!("bench init: {e}"))?;
    let shot = forge_shot_at(shot_frame);
    let pose = crate::forge_camera::forge_machine_pose(shot_frame);
    let mut boxes = build_forge().boxes;
    boxes.extend(door_meshes(shot.door01));
    boxes.extend(forge_machinery_meshes(pose.ram_y, pose.crane_bridge_z, pose.trolley_x, 4.3));
    let (pos, nor, uv, idx) = tessellate(&boxes);
    let verts = warehouse_vertices(&pos, &nor, &uv);
    let ranges = box_index_ranges(&boxes);
    let mut shadow_idx: Vec<u32> = Vec::new();
    for (b, (a, e)) in boxes.iter().zip(ranges.iter()) {
        if b.material == atlas::ROOF || b.material == atlas::LIGHT_PANEL { continue; }
        shadow_idx.extend_from_slice(&idx[*a as usize..*e as usize]);
    }
    let triangles = idx.len() / 3;
    let points: Vec<PointLight> = vec![
        PointLight { pos: Vec3::new(-36.0, 9.5, -11.0), range: 26.0, color: [1.0, 0.93, 0.82], intensity: 2.6 },
        PointLight { pos: Vec3::new(0.0, 10.5, 0.0), range: 30.0, color: [0.85, 0.92, 1.0], intensity: 2.2 },
        PointLight { pos: Vec3::new(38.0, 9.5, 0.0), range: 26.0, color: [1.0, 0.95, 0.88], intensity: 2.0 },
    ];
    let spots: Vec<SpotLight> = vec![
        SpotLight::new(Vec3::new(58.0, 8.5, 0.0), Vec3::new(-0.9, -0.35, 0.0), 30.0, 60.0, [1.0, 0.85, 0.65], 2000.0),
    ];
    renderer.set_lights(&points, &spots);
    let dir = (shot.look - shot.eye).normalize();
    let pitch = dir.y.clamp(-1.0, 1.0).asin();
    let yaw = (-dir.x).atan2(-dir.z);
    let mut cam = crate::character::PlayerState::new(shot.eye - Vec3::Y * 0.72);
    cam.yaw = yaw;
    cam.pitch = pitch;
    let vp = scene::view_proj(shot.eye, &cam, width as f32 / height as f32);
    let light_dir = Vec3::new(0.80, 0.48, 0.12).normalize();
    // Warmup (shader compile + first-upload effects excluded).
    for _ in 0..2 {
        let _ = renderer.render_frame(&verts, &idx, &shadow_idx, &[], vp, light_dir, shot.eye, 0.0, [0.0, 0.0])
            .map_err(|e| format!("bench warmup: {e}"))?;
    }
    let mut times: Vec<f64> = Vec::new();
    for f in 0..frames {
        let t0 = Instant::now();
        let fr = renderer.render_frame(&verts, &idx, &shadow_idx, &[], vp, light_dir, shot.eye, f as f32 / 60.0, [0.0, 0.0])
            .map_err(|e| format!("bench frame {f}: {e}"))?;
        let _ = fr;
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let mut sorted = times.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mean = times.iter().sum::<f64>() / times.len().max(1) as f64;
    let caps = renderer.capabilities().clone();
    Ok(BenchResult {
        width, height, frames,
        mean_ms: mean,
        p50_ms: percentile(&sorted, 0.50),
        p95_ms: percentile(&sorted, 0.95),
        fps: if mean > 0.0 { 1000.0 / mean } else { 0.0 },
        adapter: caps.summary(),
        is_software: caps.is_software,
        triangles,
        // warehouse + shadow + ssao + bright + blurH + blurV + taa + tonemap (+cone/particles when installed)
        draw_calls_est: 8,
    })
}
