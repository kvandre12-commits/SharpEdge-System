//! Hierarchical transforms: articulated assemblies from rotated boxes.
//!
//! Alexandria expansion commission #1 (2026-12-26), building directly on
//! warehouse::BoxMesh.rot. A `Node` carries a local Transform (translation
//! + euler rotation + pivot offset); children inherit the accumulated
//! world matrix. Flattening emits ordinary BoxMeshes whose per-box `rot`
//! carries the composed rotation — so every downstream consumer
//! (tessellate, shadow subsets, physics statics) sees the same world
//! with zero new plumbing. Statics stay CONSERVATIVE: rotated boxes get
//! an AABB from their rotated corners (slightly fat, always safe).
//!
//! Articulation contract: pose functions remain pure functions of frame
//! (joint angles in degrees), exactly like titan_pose_at —
//! `flatten(pose)` is deterministic and range-render safe.

use glam::{Mat4, Quat, Vec3};

use crate::warehouse::BoxMesh;

/// Local transform of one joint/part: position offset from parent origin,
/// euler rotation in degrees (XYZ intrinsic), pivot = point about which
/// this node rotates relative to its parent origin (usually ZERO).
#[derive(Clone, Copy, Debug)]
pub struct Transform {
    pub pos: Vec3,
    pub rot_deg: Vec3,
    pub pivot: Vec3,
}

impl Default for Transform {
    fn default() -> Self {
        Self { pos: Vec3::ZERO, rot_deg: Vec3::ZERO, pivot: Vec3::ZERO }
    }
}

impl Transform {
    pub fn new(pos: Vec3) -> Self {
        Self { pos, ..Default::default() }
    }
    pub fn rotated(pos: Vec3, rot_deg: Vec3) -> Self {
        Self { pos, rot_deg, pivot: Vec3::ZERO }
    }
    pub fn with_pivot(pos: Vec3, rot_deg: Vec3, pivot: Vec3) -> Self {
        Self { pos, rot_deg, pivot }
    }
    /// Local matrix: T(pos) * T(pivot) * R * T(-pivot) — rotation about the
    /// pivot point, then placement in the parent frame.
    pub fn matrix(&self) -> Mat4 {
        let r = self.rot_deg * (std::f32::consts::PI / 180.0);
        let q = Quat::from_euler(glam::EulerRot::XYZ, r.x, r.y, r.z);
        Mat4::from_translation(self.pos)
            * Mat4::from_translation(self.pivot)
            * Mat4::from_quat(q)
            * Mat4::from_translation(-self.pivot)
    }
}

/// One part of an articulated assembly: local geometry (boxes in node
/// space, axis-aligned) + local transform + children.
#[derive(Clone, Debug)]
pub struct Node {
    pub transform: Transform,
    pub boxes: Vec<BoxMesh>,
    pub children: Vec<Node>,
}

impl Node {
    pub fn leaf(transform: Transform, boxes: Vec<BoxMesh>) -> Self {
        Self { transform, boxes, children: Vec::new() }
    }
    pub fn joint(transform: Transform, children: Vec<Node>) -> Self {
        Self { transform, boxes: Vec::new(), children }
    }

    /// Flatten to world-space BoxMeshes (rot composed per box).
    pub fn flatten(&self) -> Vec<BoxMesh> {
        let mut out = Vec::new();
        self.flatten_into(Mat4::IDENTITY, Quat::IDENTITY, &mut out);
        out
    }

    fn flatten_into(&self, parent: Mat4, parent_rot: Quat, out: &mut Vec<BoxMesh>) {
        let world = parent * self.transform.matrix();
        let r = self.transform.rot_deg * (std::f32::consts::PI / 180.0);
        let my_rot = parent_rot * Quat::from_euler(glam::EulerRot::XYZ, r.x, r.y, r.z);
        for b in &self.boxes {
            let center = world.transform_point3(b.center);
            let rot = my_rot * b.rot;
            out.push(BoxMesh { center, half: b.half, material: b.material, uv_scale: b.uv_scale, rot });
        }
        for ch in &self.children {
            ch.flatten_into(world, my_rot, out);
        }
    }

    /// Conservative AABB statics for the flattened assembly (rotated
    /// corners -> axis-aligned bounds). Returned as (center, half) pairs
    /// matching ForgeWorld.statics shape.
    pub fn statics(&self) -> Vec<(Vec3, Vec3)> {
        self.flatten().iter().map(|b| (b.center, aabb_half(b))).collect()
    }
}

/// Axis-aligned half-extents of a (possibly rotated) box: transform the 8
/// corners, take componentwise max distance from centre.
pub fn aabb_half(b: &BoxMesh) -> Vec3 {
    let mut m = Vec3::ZERO;
    for sx in [-1.0f32, 1.0] {
        for sy in [-1.0f32, 1.0] {
            for sz in [-1.0f32, 1.0] {
                let c = b.rot * Vec3::new(b.half.x * sx, b.half.y * sy, b.half.z * sz);
                m = m.max(c.abs());
            }
        }
    }
    m
}

/// Convenience: a single rotated part as a one-node assembly (the common
/// case for static dressing: diagonal braces, angled fins, tilted panels).
pub fn part(center: Vec3, half: Vec3, material: u32, uv: f32, rot_deg: Vec3) -> Vec<BoxMesh> {
    vec![BoxMesh::rotated(center, half, material, uv, rot_deg)]
}
