//! BLACK FORGE director: assembles the forge world (static shell +
//! animated door/machinery meshes) and renders the deterministic
//! 45 s / 60 fps / 2700-frame cinematic through the HDR pipeline.
//!
//! The shot is a pure function of frame index (forge_camera), machine
//! pose is a pure function of frame index, door pose is a pure function
//! of the shot — so frame f re-rendered after interruption is identical.
//! Frames are written through the same HDR readback the engine uses
//! everywhere (Frame.png_bytes) with tmp+rename checkpointing.
//!
//! Honesty notes: BoxMesh is axis-aligned (forge_world fakes cylinders
//! with stepped boxes). Dynamic meshes are re-tessellated per frame from
//! the door/machinery builders (CPU cost is part of the measured
//! throughput, reported separately via the bench mode).

use glam::{Mat4, Vec3};
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::atlas;
use crate::forge_camera::{dust_seed, dust_size_alpha, forge_machine_pose, forge_shot_at, DUST_COUNT};
use crate::forge_world::{build_forge, door_meshes, forge_machinery_meshes};
use crate::render::{warehouse_vertices, PointLight, Vtx};
use crate::render_hdr::{ParticleInst, RendererHdr, SpotLight, HdrSettings, ConeSettings};
use crate::scene;
use crate::warehouse::{box_index_ranges, tessellate, BoxMesh};

pub const BF_FPS: usize = 60;
pub const BF_DT: f32 = 1.0 / 60.0;
pub const BF_FRAMES: usize = 2700;

/// Jitter pattern for TAA (Halton-ish 4-tap cycle, deterministic).
fn jitter_uv(frame: usize) -> [f32; 2] {
    const J: [[f32; 2]; 4] = [[-0.25, -0.25], [0.25, -0.25], [-0.25, 0.25], [0.25, 0.25]];
    J[frame % 4]
}


fn shadow_subset(boxes: &[BoxMesh], idx: &[u32]) -> Vec<u32> {
    let ranges = box_index_ranges(boxes);
    let mut out = Vec::new();
    for (b, (a, e)) in boxes.iter().zip(ranges.iter()) {
        if b.material == atlas::ROOF || b.material == atlas::LIGHT_PANEL { continue; }
        out.extend_from_slice(&idx[*a as usize..*e as usize]);
    }
    out
}

fn dust_instances(frame: usize, density: f32) -> Vec<ParticleInst> {
    let mut v = Vec::with_capacity(DUST_COUNT);
    for i in 0..DUST_COUNT {
        let s = dust_seed(i);
        let (size, alpha) = dust_size_alpha(s[3]);
        // Slow drift: deterministic sine wobble by frame (no RNG state).
        let t = frame as f32 * BF_DT;
        let drift = Vec3::new(
            (t * 0.11 + s[3] * 6.28).sin() * 0.35,
            (t * 0.07 + s[3] * 12.0).sin() * 0.18,
            (t * 0.09 + s[3] * 9.0).cos() * 0.35,
        );
        v.push(ParticleInst {
            pos_size: [s[0] + drift.x, s[1] + drift.y, s[2] + drift.z, size],
            color_alpha: [1.0, 0.97, 0.92, alpha * density * 0.38],
            misc: [s[3] * 6.283, 0.7, 0.0, 0.0],
        });
    }
    v
}

/// Cone geometry for the main door light shaft: a long low box-cone
/// from the doorway (x=60) angled down into the hall. Caller-built in
/// warehouse Vtx layout (uv.y 0 = lamp end) per render_hdr contract.
fn door_shaft_geometry() -> (Vec<Vtx>, Vec<u32>) {
    // Shaft quad-prism: apex rect at door (x 59..61, y 1..6.5, z -4..4)
    // widening to floor pool (x 34..48). Two side sheets + top sheet.
    let apex = [
        Vec3::new(60.5, 6.2, -4.0), Vec3::new(60.5, 6.2, 4.0),
        Vec3::new(60.5, 1.0, 4.0), Vec3::new(60.5, 1.0, -4.0),
    ];
    let pool = [
        Vec3::new(38.0, 0.15, -7.0), Vec3::new(38.0, 0.15, 7.0),
        Vec3::new(48.0, 0.15, 7.0), Vec3::new(48.0, 0.15, -7.0),
    ];
    let mut pos: Vec<[f32; 3]> = Vec::new();
    let mut nor: Vec<[f32; 3]> = Vec::new();
    let mut uv: Vec<[f32; 4]> = Vec::new();
    let mut idx: Vec<u32> = Vec::new();
    let quad = |a: Vec3, b: Vec3, c: Vec3, d: Vec3, n: Vec3, idx: &mut Vec<u32>, pos: &mut Vec<[f32; 3]>, nor: &mut Vec<[f32; 3]>, uv: &mut Vec<[f32; 4]>| {
        let base = pos.len() as u32;
        for (p, u, v) in [(a, 0.0, 0.0), (b, 1.0, 0.0), (c, 1.0, 1.0), (d, 0.0, 1.0)] {
            pos.push([p.x, p.y, p.z]);
            nor.push([n.x, n.y, n.z]);
            uv.push([u, v, 0.0, 0.0]);
        }
        idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    };
    // left sheet (z- side), right sheet, top sheet
    quad(apex[3], apex[2], pool[2], pool[3], Vec3::new(0.0, 1.0, 0.0), &mut idx, &mut pos, &mut nor, &mut uv);
    quad(apex[2], apex[1], pool[1], pool[2], Vec3::new(0.0, 1.0, 0.0), &mut idx, &mut pos, &mut nor, &mut uv);
    quad(apex[1], apex[0], pool[0], pool[1], Vec3::new(0.0, 1.0, 0.0), &mut idx, &mut pos, &mut nor, &mut uv);
    (warehouse_vertices(&pos, &nor, &uv), idx)
}

pub struct ForgeStats {
    pub frames_rendered_this_run: usize,
    pub frames_skipped_existing: usize,
    pub frames_completed_total: usize,
    pub render_secs: f64,
    pub adapter_info: String,
    pub backend: String,
    pub is_software: bool,
    pub width: u32,
    pub height: u32,
    pub checkpoint_path: PathBuf,
    pub mean_frame_ms: f64,
}

fn write_checkpoint(path: &Path, doc: &serde_json::Value) {
    let tmp = path.with_extension("json.tmp");
    if let Ok(s) = serde_json::to_string_pretty(doc) {
        if std::fs::write(&tmp, s).is_ok() {
            let _ = std::fs::rename(&tmp, path);
        }
    }
}

/// Render frames [0, max_frames) of BLACK FORGE at (width,height).
/// Existing frame files are skipped (interruption recovery).
pub fn run_blackforge(
    frames_dir: &Path,
    checkpoint_path: &Path,
    max_frames: usize,
    width: u32,
    height: u32,
) -> Result<ForgeStats, String> {
    run_blackforge_range(frames_dir, checkpoint_path, 0, max_frames, width, height)
}

/// Range render: frame indices [start_frame, start_frame+count). The
/// shot/machine pose are pure functions of absolute frame index, so
/// ranged renders compose into the full sequence (QA keyframes, or
/// resuming later acts without touching earlier files).
pub fn run_blackforge_range(
    frames_dir: &Path,
    checkpoint_path: &Path,
    start_frame: usize,
    count: usize,
    width: u32,
    height: u32,
) -> Result<ForgeStats, String> {
    let max_frames = start_frame + count;
    let t_all = Instant::now();
    std::fs::create_dir_all(frames_dir).map_err(|e| format!("frames dir: {e}"))?;
    let atlas = atlas::build_atlas();
    let mut renderer = pollster::block_on(RendererHdr::new(&atlas, &[], width, height))
        .map_err(|e| format!("hdr init: {e}"))?;
    // Delivery encode is 4:2:0 friendly: keep renderer internal res as given;
    // settings tuned for the dawn/emergency story.
    renderer.settings = HdrSettings {
        env_intensity: 0.35,
        bloom_threshold: 0.9,
        bloom_strength: 0.5,
        ssao_strength: 0.7,
        saturation: 1.05,
        vignette: 0.3,
        ..HdrSettings::default()
    };
    let (adapter_info, backend, is_software) = {
        let c = renderer.capabilities();
        (c.summary(), c.backend.clone(), c.is_software)
    };

    // Dust + shaft installed once; intensities driven per frame.
    renderer.set_particles(&dust_instances(0, 0.6));
    let (cone_v, cone_i) = door_shaft_geometry();
    renderer.set_cone(&cone_v, &cone_i, ConeSettings {
        axis: Vec3::new(-0.82, -0.38, 0.0),
        height_m: 22.0,
        intensity: 0.0,
        noise_scale: 0.06,
        falloff_pow: 1.6,
        color: [1.0, 0.88, 0.72],
    });
    renderer.particle_alpha = 1.0;

    // Static shell tessellated ONCE (doors/machinery are the only
    // per-frame geometry). Pixel-identical to the full rebuild: same
    // box order (static..., doors..., machinery...), dyn indices offset.
    let static_boxes = build_forge().boxes;
    let (s_pos, s_nor, s_uv, s_idx) = tessellate(&static_boxes);
    let static_verts = warehouse_vertices(&s_pos, &s_nor, &s_uv);
    let static_vcount = static_verts.len() as u32;
    let static_shadow = shadow_subset(&static_boxes, &s_idx);

    let light_dir = Vec3::new(0.80, 0.48, 0.12).normalize();
    let aspect = width as f32 / height as f32;
    let mut rendered = 0usize;
    let mut skipped = 0usize;
    let mut completed = 0usize;
    let mut ms_sum = 0.0f64;
    let t_render = Instant::now();
    for f in start_frame..max_frames {
        let out_path = frames_dir.join(format!("frame_{f:06}.png"));
        if out_path.exists() {
            skipped += 1;
            completed += 1;
            continue;
        }
        let shot = forge_shot_at(f);
        let pose = forge_machine_pose(f);
        let dyn_boxes: Vec<BoxMesh> = {
            let mut d = door_meshes(shot.door01);
            d.extend(forge_machinery_meshes(pose.ram_y, pose.crane_bridge_z, pose.trolley_x, 4.3));
            d
        };
        let (d_pos, d_nor, d_uv, mut d_idx) = tessellate(&dyn_boxes);
        let d_verts = warehouse_vertices(&d_pos, &d_nor, &d_uv);
        let mut verts = static_verts.clone();
        verts.extend_from_slice(&d_verts);
        let mut idx = s_idx.clone();
        idx.extend(d_idx.iter().map(|i| i + static_vcount));
        let dyn_shadow = shadow_subset(&dyn_boxes, &d_idx);
        let mut shadow_idx = static_shadow.clone();
        shadow_idx.extend(dyn_shadow.iter().map(|i| i + static_vcount));
        let _ = &mut d_idx;

        // Lighting story by act: emergency reds + work points early,
        // dawn sun + cool strips late. Intensities are candela after
        // the renderer's point_intensity_scale (25) is applied to raw
        // PointLight.intensity units — tune raw units here.
        let day = shot.dawn01;
        let work = (1.0 - shot.emergency_on * 0.85).clamp(0.12, 1.0) * (0.35 + 0.65 * shot.machine01);
        let points: Vec<PointLight> = vec![
            PointLight { pos: Vec3::new(-36.0, 9.5, -11.0), range: 26.0, color: [1.0, 0.93, 0.82], intensity: 2.6 * work },
            PointLight { pos: Vec3::new(-12.0, 10.5, 0.0), range: 30.0, color: [0.85, 0.92, 1.0], intensity: 2.2 * work },
            PointLight { pos: Vec3::new(14.0, 10.5, 0.0), range: 30.0, color: [0.85, 0.92, 1.0], intensity: 2.2 * work },
            PointLight { pos: Vec3::new(38.0, 9.5, 0.0), range: 26.0, color: [1.0, 0.95, 0.88], intensity: 1.6 * work + 1.8 * day },
            PointLight { pos: Vec3::new(-50.0, 6.0, 8.0), range: 20.0, color: [1.0, 0.25, 0.12], intensity: 3.2 * shot.emergency_on },
            PointLight { pos: Vec3::new(0.0, 10.0, -14.0), range: 24.0, color: [1.0, 0.22, 0.10], intensity: 2.6 * shot.emergency_on },
            PointLight { pos: Vec3::new(44.0, 7.0, 12.0), range: 22.0, color: [1.0, 0.60, 0.30], intensity: 2.0 * (0.25 + 0.75 * shot.machine01) },
            PointLight { pos: Vec3::new(-20.0, 5.0, 14.0), range: 18.0, color: [0.30, 0.85, 1.0], intensity: 0.7 * work },
        ];
        let spots: Vec<SpotLight> = vec![
            SpotLight::new(Vec3::new(-36.0, 10.8, -11.0), Vec3::new(0.0, -1.0, 0.0), 38.0, 30.0, [1.0, 0.95, 0.88], 900.0 * work),
            SpotLight::new(Vec3::new(58.0, 8.5, 0.0), Vec3::new(-0.9, -0.35, 0.0), 30.0, 60.0, [1.0, 0.85, 0.65], 2600.0 * day * shot.door01),
        ];
        renderer.set_lights(&points, &spots);
        renderer.settings.exposure = shot.exposure;
        renderer.settings.fog_density = shot.fog_density;
        renderer.settings.env_intensity = 0.12 + 0.55 * day;
        // Dawn sky: warm the hemisphere sky so the void + fog read as sunrise, not night.
        renderer.settings.hemi_sky = [
            0.50 + 0.55 * day,
            0.52 + 0.30 * day,
            0.55 - 0.18 * day,
        ];
        renderer.settings.bloom_strength = 0.35 + 0.45 * day + 0.25 * shot.emergency_on;
        // Cone intensity via re-install (settings are private in the
        // renderer; set_cone replaces geometry, cheap enough per frame
        // at cinematic cadence — geometry upload is part of measured cost).
        renderer.set_cone(&cone_v, &cone_i, ConeSettings {
            axis: Vec3::new(-0.82, -0.38, 0.0),
            height_m: 22.0,
            intensity: 0.55 * day * shot.door01 + 0.10 * shot.emergency_on,
            noise_scale: 0.06,
            falloff_pow: 1.6,
            color: [1.0, 0.88, 0.72],
        });
        renderer.particle_alpha = 0.25 + 0.75 * shot.dust_density;

        // Camera: eye/look -> PlayerState yaw/pitch via scene::view_proj.
        let dir = (shot.look - shot.eye).normalize();
        let pitch = dir.y.clamp(-1.0, 1.0).asin();
        let yaw = (-dir.x).atan2(-dir.z);
        let mut cam = crate::character::PlayerState::new(shot.eye - Vec3::Y * 0.72);
        cam.yaw = yaw;
        cam.pitch = pitch;
        let vp = scene::view_proj(shot.eye, &cam, aspect);
        let _ = Mat4::IDENTITY;
        let frame = renderer
            .render_frame(&verts, &idx, &shadow_idx, &[], vp, light_dir, shot.eye, f as f32 * BF_DT, jitter_uv(f))
            .map_err(|e| format!("render frame {f}: {e}"))?;
        ms_sum += frame.frame_ms;
        let tmp_path = frames_dir.join(format!("frame_{f:06}.png.tmp"));
        std::fs::write(&tmp_path, &frame.png_bytes).map_err(|e| format!("write frame {f}: {e}"))?;
        std::fs::rename(&tmp_path, &out_path).map_err(|e| format!("rename frame {f}: {e}"))?;
        rendered += 1;
        completed += 1;
        if f % 30 == 0 || f + 1 == max_frames {
            let el = t_render.elapsed().as_secs_f64();
            eprintln!(
                "blackforge frame {f} t={:.1}s eye=({:.1},{:.1},{:.1}) exp={:.2} door={:.2} dawn={:.2} emg={:.2} rend={} skip={} el={:.1}s",
                f as f32 * BF_DT, shot.eye.x, shot.eye.y, shot.eye.z,
                shot.exposure, shot.door01, shot.dawn01, shot.emergency_on,
                rendered, skipped, el
            );
        }
        if completed % 20 == 0 || f + 1 == max_frames {
            let el = t_render.elapsed().as_secs_f64();
            write_checkpoint(checkpoint_path, &serde_json::json!({
                "mode": "blackforge",
                "fps": BF_FPS, "dt_secs": BF_DT,
                "target_frames": max_frames, "start_frame": start_frame,
                "completed_frames": completed,
                "last_frame_index": f,
                "rendered_this_run": rendered,
                "skipped_existing": skipped,
                "elapsed_secs_this_run": el,
                "render_fps_this_run": if el > 0.0 { rendered as f64 / el } else { 0.0 },
                "width": width, "height": height,
                "adapter": adapter_info, "backend": backend, "is_software": is_software,
                "mean_frame_ms_this_run": if rendered > 0 { ms_sum / rendered as f64 } else { 0.0 },
                "complete": completed >= max_frames,
            }));
        }
    }
    let render_secs = t_render.elapsed().as_secs_f64();
    write_checkpoint(checkpoint_path, &serde_json::json!({
        "mode": "blackforge",
        "fps": BF_FPS, "dt_secs": BF_DT,
        "target_frames": max_frames, "start_frame": start_frame,
        "completed_frames": completed,
        "rendered_this_run": rendered,
        "skipped_existing": skipped,
        "elapsed_secs_this_run": render_secs,
        "render_fps_this_run": if render_secs > 0.0 { rendered as f64 / render_secs } else { 0.0 },
        "width": width, "height": height,
        "adapter": adapter_info, "backend": backend, "is_software": is_software,
        "mean_frame_ms_this_run": if rendered > 0 { ms_sum / rendered as f64 } else { 0.0 },
        "complete": completed >= max_frames,
        "wall_clock_secs_total": t_all.elapsed().as_secs_f64(),
    }));
    Ok(ForgeStats {
        frames_rendered_this_run: rendered,
        frames_skipped_existing: skipped,
        frames_completed_total: completed,
        render_secs,
        adapter_info,
        backend,
        is_software,
        width,
        height,
        checkpoint_path: checkpoint_path.to_path_buf(),
        mean_frame_ms: if rendered > 0 { ms_sum / rendered as f64 } else { 0.0 },
    })
}

/// Peak RSS (VmHWM) for receipts/bench parity with main.rs.
pub fn peak_rss_kb() -> u64 {
    if let Ok(s) = std::fs::read_to_string("/proc/self/status") {
        for line in s.lines() {
            if let Some(v) = line.strip_prefix("VmHWM:") {
                return v.split_whitespace().next().and_then(|n| n.parse().ok()).unwrap_or(0);
            }
        }
    }
    0
}
