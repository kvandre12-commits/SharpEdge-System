//! Procedural industrial warehouse: batched textured boxes (own geometry).
//! Every visual box also emits a physics static box — one source of truth.

use glam::{Mat4, Quat, Vec3};

use crate::atlas;

#[derive(Clone, Debug)]
pub struct BoxMesh {
    pub center: Vec3,
    pub half: Vec3,
    pub material: u32,
    /// UV scale so textures keep world density on big faces.
    pub uv_scale: f32,
    /// Rotation about the box centre (identity = axis-aligned legacy).
    /// Alexandria expansion 2026-12-26: rotated geometry + hierarchical
    /// transforms build on this single field; all construction sites
    /// default to IDENTITY so existing content is byte-identical.
    pub rot: Quat,
}

impl BoxMesh {
    pub fn new(center: Vec3, half: Vec3, material: u32, uv_scale: f32) -> Self {
        Self { center, half, material, uv_scale, rot: Quat::IDENTITY }
    }
    /// Rotated constructor (euler degrees XYZ intrinsic via glam).
    pub fn rotated(center: Vec3, half: Vec3, material: u32, uv_scale: f32, euler_deg: Vec3) -> Self {
        let r = euler_deg * (std::f32::consts::PI / 180.0);
        Self {
            center, half, material, uv_scale,
            rot: Quat::from_euler(glam::EulerRot::XYZ, r.x, r.y, r.z),
        }
    }
    /// World matrix: translation * rotation (scale lives in `half`).
    pub fn world_matrix(&self) -> Mat4 {
        Mat4::from_translation(self.center) * Mat4::from_quat(self.rot)
    }
}

#[derive(Clone, Debug)]
pub struct Warehouse {
    pub boxes: Vec<BoxMesh>,
    pub statics: Vec<(Vec3, Vec3)>, // (center, half) for Rapier
}

impl Warehouse {
    fn push(&mut self, center: Vec3, half: Vec3, material: u32, uv_scale: f32) {
        self.boxes.push(BoxMesh::new(center, half, material, uv_scale));
        self.statics.push((center, half));
    }
}

pub fn build_warehouse() -> Warehouse {
    let mut w = Warehouse { boxes: Vec::new(), statics: Vec::new() };

    // Floor slab 40x32, top at y=0.
    w.push(Vec3::new(0.0, -0.5, 0.0), Vec3::new(20.0, 0.5, 16.0), atlas::CONCRETE, 0.25);
    // Perimeter walls, height 6.
    let wall_h = 3.0; // half
    w.push(Vec3::new(0.0, wall_h, -16.0), Vec3::new(20.0, wall_h, 0.3), atlas::WALL_PANEL, 0.2);
    w.push(Vec3::new(0.0, wall_h, 16.0), Vec3::new(20.0, wall_h, 0.3), atlas::WALL_PANEL, 0.2);
    w.push(Vec3::new(-20.0, wall_h, 0.0), Vec3::new(0.3, wall_h, 16.0), atlas::WALL_PANEL, 0.2);
    // East wall with a real doorway opening (z in [-2.5,2.5], y in [0,4.2]):
    // two side segments + header. (Segment below y=0 is the floor.)
    w.push(Vec3::new(20.0, wall_h, -9.25), Vec3::new(0.3, wall_h, 6.75), atlas::WALL_PANEL, 0.2);
    w.push(Vec3::new(20.0, wall_h, 9.25), Vec3::new(0.3, wall_h, 6.75), atlas::WALL_PANEL, 0.2);
    w.push(Vec3::new(20.0, 5.1, 0.0), Vec3::new(0.3, 0.9, 2.5), atlas::WALL_PANEL, 0.2);
    // Roof slab at y=6 (visual+static). Directional light comes from above,
    // so the roof would shadow the whole interior: light panels below the
    // roof are emissive fixtures, and roof boxes are excluded from the
    // shadow cast list in the renderer (documented there).
    w.push(Vec3::new(0.0, 6.3, 0.0), Vec3::new(20.0, 0.3, 16.0), atlas::ROOF, 0.15);
    // Ceiling light panels (emissive): 3x3 grid under the roof.
    for lx in [-12.0f32, 0.0, 12.0] {
        for lz in [-8.0f32, 0.0, 8.0] {
            w.push(Vec3::new(lx, 5.95, lz), Vec3::new(1.6, 0.06, 0.7), atlas::LIGHT_PANEL, 0.3);
        }
    }
    // Roll-up door on the back wall (visual slats via metal texture).
    w.push(Vec3::new(-8.0, 1.6, -15.65), Vec3::new(2.2, 1.6, 0.08), atlas::METAL, 0.5);
    // ---- v0.3 additions ----
    // Loading door (east wall x=+20): REAL opening. The back wall segment
    // above the door header exists; the doorway itself is open (sliding
    // door panel parked to the side) so the directional sun casts a shaft.
    // Doorway: z in [-2.5, 2.5], y in [0, 4.2] (header pushed with east wall).
    // Parked sliding door panel (half-open look): covers z in [2.5, 7.5].
    w.push(Vec3::new(19.55, 2.1, 5.0), Vec3::new(0.08, 2.1, 2.5), atlas::METAL, 0.45);
    // Door frame posts.
    w.push(Vec3::new(19.8, 2.1, -2.6), Vec3::new(0.25, 2.1, 0.18), atlas::DARK_STEEL, 0.4);
    w.push(Vec3::new(19.8, 2.1, 2.6), Vec3::new(0.25, 2.1, 0.18), atlas::DARK_STEEL, 0.4);
    // Exterior light spill plane just outside the door (bright apron so the
    // opening reads as daylight, not a hole to black).
    w.push(Vec3::new(27.0, -0.2, 0.0), Vec3::new(7.0, 0.2, 6.0), atlas::CONCRETE, 0.2);
    // Sky-glow backdrop: emissive panel far outside the door so the opening
    // frames bright daylight (sun side) instead of void.
    w.push(Vec3::new(34.0, 3.0, 0.0), Vec3::new(0.2, 4.5, 7.0), atlas::LIGHT_PANEL, 0.25);
    // Crane runway rails along both long walls (y=5.4) + end stops.
    for sx in [-19.4f32, 19.4] {
        w.push(Vec3::new(sx, 5.45, 0.0), Vec3::new(0.18, 0.15, 15.5), atlas::DARK_STEEL, 0.4);
    }
    // Beveled trim: angled corner guards on columns (rotated look via
    // stacked inset boxes reads as chamfer at glancing angles).
    for x in [-15.0f32, -5.0, 5.0, 15.0] {
        for z in [-11.0f32, 0.0, 11.0] {
            w.push(Vec3::new(x, 1.32, z), Vec3::new(0.40, 0.12, 0.40), atlas::METAL, 0.5);
        }
    }
    // Safety line markings on floor (thin yellow strips along aisles).
    for z in [-4.2f32, 4.2] {
        w.push(Vec3::new(0.0, 0.011, z), Vec3::new(17.0, 0.011, 0.09), atlas::SAFETY_YELLOW, 0.3);
    }
    // Signage band: dark panel + yellow header strip on back wall.
    w.push(Vec3::new(6.0, 3.4, -15.68), Vec3::new(3.2, 0.9, 0.05), atlas::DARK_STEEL, 0.3);
    w.push(Vec3::new(6.0, 4.05, -15.68), Vec3::new(3.2, 0.2, 0.05), atlas::SAFETY_YELLOW, 0.3);
    // Columns grid.
    for x in [-15.0f32, -5.0, 5.0, 15.0] {
        for z in [-11.0f32, 0.0, 11.0] {
            w.push(Vec3::new(x, 3.0, z), Vec3::new(0.35, 3.0, 0.35), atlas::DARK_STEEL, 0.5);
            // safety-yellow base band
            w.push(Vec3::new(x, 0.6, z), Vec3::new(0.42, 0.6, 0.42), atlas::SAFETY_YELLOW, 0.5);
        }
    }
    // Shelving racks: uprights + 3 shelf boards + crates on shelves.
    for rack_x in [-12.0f32, -6.0, 6.0, 12.0] {
        for level in 0..3 {
            let y = 0.9 + level as f32 * 1.4;
            w.push(
                Vec3::new(rack_x, y, -8.0),
                Vec3::new(2.4, 0.06, 0.55),
                atlas::METAL,
                0.4,
            );
        }
        for dx in [-2.3f32, 2.3] {
            w.push(
                Vec3::new(rack_x + dx, 2.1, -8.0),
                Vec3::new(0.08, 2.1, 0.55),
                atlas::DARK_STEEL,
                0.4,
            );
        }
        // Stored crates on the middle shelf.
        for i in 0..3 {
            let cx = rack_x - 1.4 + i as f32 * 1.4;
            w.push(Vec3::new(cx, 2.75, -8.0), Vec3::new(0.55, 0.45, 0.45), atlas::WOOD, 0.6);
        }
    }
    // Pallet stacks + loose crates in the center aisle.
    let crate_spots: [(f32, f32, f32); 8] = [
        (-2.0, 0.5, 2.0), (-2.0, 1.5, 2.0), (-0.8, 0.5, 2.1),
        (3.0, 0.5, 5.0), (3.0, 1.5, 5.0), (4.2, 0.5, 4.8),
        (0.5, 0.5, -3.0), (0.5, 1.5, -3.0),
    ];
    for (x, y, z) in crate_spots {
        w.push(Vec3::new(x, y, z), Vec3::new(0.6, 0.5, 0.6), atlas::WOOD, 0.6);
        w.push(Vec3::new(x, y - 0.42, z), Vec3::new(0.62, 0.08, 0.62), atlas::METAL, 0.5);
    }
    // Forklift-ish block vehicle (abstract industrial prop).
    w.push(Vec3::new(9.0, 0.55, 3.0), Vec3::new(1.1, 0.55, 0.65), atlas::SAFETY_YELLOW, 0.5);
    w.push(Vec3::new(8.6, 1.35, 3.0), Vec3::new(0.5, 0.5, 0.58), atlas::GLASSISH, 0.4);
    w.push(Vec3::new(10.15, 1.0, 3.0), Vec3::new(0.06, 1.0, 0.55), atlas::DARK_STEEL, 0.4);
    // Barrels.
    for (x, z) in [(-16.0f32, 6.0f32), (-15.2, 6.4), (16.0, -6.0), (15.2, -5.6)] {
        w.push(Vec3::new(x, 0.55, z), Vec3::new(0.32, 0.55, 0.32), atlas::METAL, 0.5);
    }
    w
}

/// Expand boxes to (positions, normals, uvs-via-material, indices) pools.
/// UVs are per-face 0..1 within the material tile, scaled by uv_scale*size
/// in the shader via world-space triplanar-lite: we bake tile UV here using
/// face size so texel density is roughly uniform.
/// Per-box index ranges (start..end into the index buffer) parallel to
/// `boxes`, so renderers can exclude selected boxes (roof, light panels)
/// from shadow casting without a second tessellation.
pub fn box_index_ranges(boxes: &[BoxMesh]) -> Vec<(u32, u32)> {
    let per_box = 36u32; // 6 faces * 6 indices
    boxes
        .iter()
        .enumerate()
        .map(|(i, _)| ((i as u32) * per_box, (i as u32 + 1) * per_box))
        .collect()
}

pub fn tessellate(boxes: &[BoxMesh]) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<[f32; 4]>, Vec<u32>) {
    let mut pos: Vec<[f32; 3]> = Vec::new();
    let mut nor: Vec<[f32; 3]> = Vec::new();
    let mut uv: Vec<[f32; 4]> = Vec::new(); // per-vertex (u_repeat, v_repeat, tile_u0, tile_v0); tile size via uniform stride in shader
    let mut idx: Vec<u32> = Vec::new();
    for b in boxes {
        let c = b.center;
        let h = b.half;
        let rect = atlas::tile_uv(b.material);
        let s = b.uv_scale;
        // (normal, corners, axis_u, axis_v) — uvs = dot(world_pos, axis)*scale so
        // each face's texture axes align with the face (no diagonal shear).
        let faces: [([f32; 3], [[f32; 3]; 4], [f32; 3], [f32; 3]); 6] = [
            ([1., 0., 0.], [[h.x, -h.y, -h.z], [h.x, h.y, -h.z], [h.x, h.y, h.z], [h.x, -h.y, h.z]], [0., 0., 1.], [0., 1., 0.]),
            ([-1., 0., 0.], [[-h.x, -h.y, h.z], [-h.x, h.y, h.z], [-h.x, h.y, -h.z], [-h.x, -h.y, -h.z]], [0., 0., -1.], [0., 1., 0.]),
            ([0., 1., 0.], [[-h.x, h.y, -h.z], [-h.x, h.y, h.z], [h.x, h.y, h.z], [h.x, h.y, -h.z]], [1., 0., 0.], [0., 0., 1.]),
            ([0., -1., 0.], [[-h.x, -h.y, h.z], [-h.x, -h.y, -h.z], [h.x, -h.y, -h.z], [h.x, -h.y, h.z]], [1., 0., 0.], [0., 0., -1.]),
            ([0., 0., 1.], [[-h.x, -h.y, h.z], [h.x, -h.y, h.z], [h.x, h.y, h.z], [-h.x, h.y, h.z]], [1., 0., 0.], [0., 1., 0.]),
            ([0., 0., -1.], [[h.x, -h.y, -h.z], [-h.x, -h.y, -h.z], [-h.x, h.y, -h.z], [h.x, h.y, -h.z]], [-1., 0., 0.], [0., 1., 0.]),
        ];
        let rot = b.rot;
        let is_identity = rot == Quat::IDENTITY;
        for (n, corners, au, av) in faces {
            let base = pos.len() as u32;
            let wn = if is_identity { n } else {
                let v = rot * Vec3::from(n);
                [v.x, v.y, v.z]
            };
            for corner in corners {
                let local = Vec3::from(corner);
                // UVs from unrotated local+center (density preserved under rotation).
                let lp = [c.x + corner[0], c.y + corner[1], c.z + corner[2]];
                let uu = (lp[0] * au[0] + lp[1] * au[1] + lp[2] * au[2]) * s;
                let vv = (lp[0] * av[0] + lp[1] * av[1] + lp[2] * av[2]) * s;
                let wp = if is_identity { local } else { rot * local } + c;
                pos.push([wp.x, wp.y, wp.z]);
                nor.push(wn);
                uv.push([uu, vv, rect[0], rect[1]]);
            }
            idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }
    (pos, nor, uv, idx)
}
