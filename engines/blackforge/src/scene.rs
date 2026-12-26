//! Shared scene types between headless runs and the interactive window.

use glam::{Mat4, Vec3};

use crate::character::PlayerState;

/// Direction TO the sun. v0.3: east + high, so light shafts through the
/// loading door (east wall, x=+20) into the hall. v0.2 used (0.55,0.85,0.35)
/// (also east-ish, but the door was then a solid wall).
pub const LIGHT_DIR: Vec3 = Vec3::new(0.80, 0.48, 0.12);

pub fn view_proj(eye: Vec3, player: &PlayerState, aspect: f32) -> Mat4 {
    let look = player.look_dir();
    let target = eye + look;
    let view = Mat4::look_at_rh(eye, target, Vec3::Y);
    let proj = Mat4::perspective_rh(70.0f32.to_radians(), aspect, 0.08, 120.0);
    proj * view
}

pub fn aspect() -> f32 {
    crate::render::WIDTH as f32 / crate::render::HEIGHT as f32
}
