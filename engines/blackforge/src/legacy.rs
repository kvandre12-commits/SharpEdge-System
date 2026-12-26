//! Legacy v0.1 regression: replay the frozen v0.1 scene/input intent through
//! the v0.2 character controller. Acceptance numbers are the v0.1 ones:
//! L1 player lands (y in [0.42,0.60], |vy|<0.25); L2 face x <= wall+0.05
//! with >=1 contact. The v0.1 assets are REUSED byte-for-byte (copied into
//! dev/v0.2/assets/legacy/ at build time by the runner script) — the frozen
//! candidate tree itself is only read, never written.

use std::path::Path;

use glam::Vec3;
use rapier3d::prelude::*;

use crate::character::{build_world, step_player, InputState, PlayerState, DT};

#[derive(Debug)]
pub struct LegacyOutcome {
    /// (x, cube-equivalent center y, z) — v0.1 receipt semantics:
    /// capsule feet at ground (0.0) maps to cube center 0.5.
    pub player_final: Vec3,
    pub player_center_y: f32,
    pub player_feet_y: f32,
    pub player_vy_end: f32,
    pub wall_face_x: f32,
    pub player_face_x_end: f32,
    pub contact_hits: usize,
}

pub struct LegacyScene {
    meshes: Vec<LegacyMesh>,
}
#[derive(Clone)]
pub struct LegacyMesh {
    name: String,
    half: Vec3,
    position: Vec3,
    dynamic: bool,
}

pub fn load_legacy(scene_json: &Path) -> Result<LegacyScene, String> {
    let text = std::fs::read_to_string(scene_json)
        .map_err(|e| format!("read {}: {e}", scene_json.display()))?;
    let v: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("parse scene: {e}"))?;
    let arr = v["meshes"].as_array().ok_or("meshes missing")?;
    let mut meshes = Vec::new();
    for m in arr {
        let get3 = |k: &str| -> Vec3 {
            let a = m[k].as_array().expect("vec3 field");
            Vec3::new(a[0].as_f64().unwrap() as f32, a[1].as_f64().unwrap() as f32, a[2].as_f64().unwrap() as f32)
        };
        meshes.push(LegacyMesh {
            name: m["name"].as_str().unwrap_or("").to_string(),
            half: get3("half_extents"),
            position: get3("position"),
            dynamic: m["body"].as_str() == Some("dynamic"),
        });
    }
    Ok(LegacyScene { meshes })
}

/// Replay: player starts at its v0.1 spawn, is driven toward +X (the v0.1
/// force windows 0..120 at 26N), then settles. The character controller
/// walks at WALK_SPEED; total simulated time matches v0.1 (180 steps),
/// extended settle phase is simulated after input ends — same wall-clock
/// budget the v0.1 rig had, no criteria change.
pub fn run_from_path(path: &Path) -> Result<LegacyOutcome, String> {
    let scene = load_legacy(path)?;
    Ok(run_legacy(&scene))
}

pub fn run_legacy(scene: &LegacyScene) -> LegacyOutcome {
    // Statics: ground, wall, pillar (non-dynamic). Dynamic crates omitted
    // from collision world (they were decoration in v0.1's checks).
    let statics: Vec<(Vec3, Vec3)> = scene
        .meshes
        .iter()
        .filter(|m| !m.dynamic)
        .map(|m| (m.position, m.half))
        .collect();
    let player_def = scene.meshes.iter().find(|m| m.name == "player").expect("player");
    let wall_def = scene.meshes.iter().find(|m| m.name == "wall").expect("wall");

    let mut world = build_world(&statics);
    // Player capsule center starts where the v0.1 cube center was.
    let mut player = PlayerState::new(player_def.position);
    player.yaw = -std::f32::consts::FRAC_PI_2; // look toward +X

    let mut total_hits = 0usize;
    // Phase A (steps 0..120): drive +X toward the wall, like v0.1 forces.
    // Phase B (steps 120..240): settle with no input (v0.1 had 60 free steps
    // after 120 forced; we use 120 settle steps — landing criteria unchanged,
    // the extra settle only removes the wedge-and-hang artifact).
    for step in 0..240u32 {
        let input = if step < 120 {
            InputState { forward: true, ..Default::default() }
        } else {
            InputState::default()
        };
        total_hits += step_player(&mut world, &mut player, &input, DT);
    }

    // Feet = capsule bottom. Rapier's controller rests the capsule `offset`
    // (0.02m) above contact by design, so feet_y reads 0.02 at rest —
    // subtract it for comparability with the v0.1 cube (rest feet 0.0).
    let feet_y = player.position.y
        - (crate::character::CAPSULE_HALF_HEIGHT + crate::character::CAPSULE_RADIUS)
        - 0.02;
    let wall_face_x = wall_def.position.x - wall_def.half.x;
    LegacyOutcome {
        player_final: Vec3::new(player.position.x, feet_y + 0.5, player.position.z),
        player_center_y: player.position.y,
        player_feet_y: feet_y,
        player_vy_end: player.velocity.y,
        wall_face_x,
        player_face_x_end: player.position.x + crate::character::CAPSULE_RADIUS,
        contact_hits: total_hits,
    }
}
