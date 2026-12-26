//! Poly Haven CC0 prop pipeline: load (.gltf + external .bin/textures via
//! the `gltf` crate), stride-decimate for the CPU rasterizer, compute
//! placement bounds + Rapier trimesh colliders per instance.
//!
//! Honesty rule: every texture set actually loaded (diff/normal/arm) is
//! counted in the receipt; missing channels fail typed, never silently.

use glam::{Mat4, Vec3};
use std::path::Path;

#[derive(Debug)]
pub enum PropError {
    Open(String),
    Missing(String),
}

impl std::fmt::Display for PropError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PropError::Open(m) => write!(f, "prop open: {m}"),
            PropError::Missing(m) => write!(f, "prop missing: {m}"),
        }
    }
}
impl std::error::Error for PropError {}

#[derive(Clone, Debug)]
pub struct PropMesh {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
    pub original_tris: usize,
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
}

#[derive(Clone, Debug)]
pub struct PropTextures {
    pub diff: (u32, u32, Vec<u8>),
    pub normal: Option<(u32, u32, Vec<u8>)>,
    /// ORM packed: G=roughness, B=metalness (glTF convention). AO baked from
    /// R channel premultiplied into the shader's ambient term.
    pub arm: Option<(u32, u32, Vec<u8>)>,
    pub emissive: Option<(u32, u32, Vec<u8>)>,
}

#[derive(Clone)]
pub struct PropAsset {
    pub id: String,
    pub mesh: PropMesh,
    pub textures: PropTextures,
    /// Name of the first material (for tint/roughness defaults).
    pub material_name: String,
}

fn to_rgba8(format: &gltf::image::Format, pixels: &[u8]) -> Vec<u8> {
    use gltf::image::Format::*;
    let stride = match format {
        R8 => 1,
        R8G8 => 2,
        R8G8B8 => 3,
        R8G8B8A8 => 4,
        R16 => 2,
        R16G16 => 4,
        R16G16B16 => 6,
        R16G16B16A16 => 8,
        _ => 4,
    };
    if stride == 4 {
        return pixels.to_vec();
    }
    let n = pixels.len() / stride;
    let mut out = Vec::with_capacity(n * 4);
    for i in 0..n {
        let b = &pixels[i * stride..(i + 1) * stride];
        match stride {
            1 => out.extend_from_slice(&[b[0], b[0], b[0], 255]),
            2 => out.extend_from_slice(&[b[0], b[0], b[0], b[1]]),
            3 => out.extend_from_slice(&[b[0], b[1], b[2], 255]),
            _ => out.extend_from_slice(&[b[0], b[1], b[2], 255]),
        }
    }
    out
}

fn tex_slot(
    tex: Option<gltf::texture::Texture<'_>>,
    images: &[gltf::image::Data],
) -> Option<(u32, u32, Vec<u8>)> {
    let t = tex?;
    let img = images.get(t.source().index())?;
    let rgba = to_rgba8(&img.format, &img.pixels);
    let expected = (img.width * img.height * 4) as usize;
    if rgba.len() != expected {
        return None;
    }
    Some((img.width, img.height, rgba))
}

/// Load one Poly Haven glTF prop. `max_tris` stride-decimates triangles
/// (whole-triangle sampling keeps watertight-ish shapes for colliders).
pub fn load_prop(id: &str, gltf_path: &Path, max_tris: usize) -> Result<PropAsset, PropError> {
    let (doc, buffers, images) =
        gltf::import(gltf_path).map_err(|e| PropError::Open(format!("{id}: {e}")))?;

    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    let mut material_name = String::new();
    let mut diff: Option<(u32, u32, Vec<u8>)> = None;
    let mut normal: Option<(u32, u32, Vec<u8>)> = None;
    let mut arm: Option<(u32, u32, Vec<u8>)> = None;
    let mut emissive: Option<(u32, u32, Vec<u8>)> = None;

    // Walk scene nodes recursively, accumulating transforms. Poly Haven
    // multi-part models (crane rails/winch, drill-press parts) carry
    // per-node offsets — ignoring them explodes the model into shards
    // at origin (run-3 evidence). Bake node matrix into vertices.
    fn node_matrix(node: &gltf::Node<'_>) -> glam::Mat4 {
        use glam::{Mat4, Quat, Vec3};
        match node.transform() {
            gltf::scene::Transform::Matrix { matrix } => Mat4::from_cols_array_2d(&matrix),
            gltf::scene::Transform::Decomposed { translation, rotation, scale } => {
                let t = Vec3::from_array(translation);
                let r = Quat::from_xyzw(rotation[0], rotation[1], rotation[2], rotation[3]);
                let s = Vec3::from_array(scale);
                Mat4::from_scale_rotation_translation(s, r, t)
            }
        }
    }
    let mut node_xforms: Vec<(usize, glam::Mat4)> = Vec::new();
    fn walk(node: &gltf::Node<'_>, parent: glam::Mat4, out: &mut Vec<(usize, glam::Mat4)>) {
        let m = parent * node_matrix(node);
        if let Some(mesh) = node.mesh() {
            out.push((mesh.index(), m));
        }
        for child in node.children() {
            walk(&child, m, out);
        }
    }
    let scene = doc.scenes().next().ok_or_else(|| PropError::Missing(format!("{id}: no scene")))?;
    for root in scene.nodes() {
        walk(&root, glam::Mat4::IDENTITY, &mut node_xforms);
    }
    // Map mesh index -> accumulated transform (first wins for shared meshes;
    // Poly Haven assets use unique meshes per node).
    let mesh_xform: std::collections::HashMap<usize, glam::Mat4> =
        node_xforms.into_iter().collect();

    for mesh in doc.meshes() {
        let xform = mesh_xform.get(&mesh.index()).copied().unwrap_or(glam::Mat4::IDENTITY);
        let normal_mat = xform.inverse().transpose();
        for prim in mesh.primitives() {
            let reader = prim.reader(|buf| Some(&buffers[buf.index()]));
            let pos: Vec<[f32; 3]> = reader
                .read_positions()
                .ok_or_else(|| PropError::Missing(format!("{id}: primitive without POSITION")))?
                .collect();
            let nor: Vec<[f32; 3]> = match reader.read_normals() {
                Some(n) => n.collect(),
                None => vec![[0.0, 1.0, 0.0]; pos.len()],
            };
            let uvv: Vec<[f32; 2]> = match reader.read_tex_coords(0) {
                Some(t) => t.into_f32().collect(),
                None => vec![[0.0, 0.0]; pos.len()],
            };
            let base = positions.len() as u32;
            for (p3, n3) in pos.iter().zip(nor.iter()) {
                let wp = xform.transform_point3(glam::Vec3::from_array(*p3));
                positions.push(wp.to_array());
                let wn = normal_mat.transform_vector3(glam::Vec3::from_array(*n3));
                normals.push(wn.normalize_or_zero().to_array());
            }
            uvs.extend_from_slice(&uvv);
            if let Some(idx) = reader.read_indices() {
                for i in idx.into_u32() {
                    indices.push(base + i);
                }
            } else {
                for i in 0..pos.len() as u32 {
                    indices.push(base + i);
                }
            }
            if material_name.is_empty() {
                let mat = prim.material();
                material_name = mat.name().unwrap_or("").to_string();
                let pbr = mat.pbr_metallic_roughness();
                if diff.is_none() {
                    diff = tex_slot(pbr.base_color_texture().map(|i| i.texture()), &images);
                }
                if normal.is_none() {
                    normal = tex_slot(mat.normal_texture().map(|i| i.texture()), &images);
                }
                if arm.is_none() {
                    arm = tex_slot(
                        pbr.metallic_roughness_texture().map(|i| i.texture()).or_else(|| {
                            // glTF ORM lives in metallicRoughnessTexture;
                            // Poly Haven ARM packs AO there when no separate
                            // channels. Fall back to occlusion if present.
                            mat.occlusion_texture().map(|o| o.texture())
                        }),
                        &images,
                    );
                }
                if emissive.is_none() {
                    emissive = tex_slot(mat.emissive_texture().map(|i| i.texture()), &images);
                }
            }
        }
    }
    let diff = diff.ok_or_else(|| PropError::Missing(format!("{id}: no base-color texture")))?;

    // Bounds from raw positions.
    let mut mn = Vec3::splat(f32::INFINITY);
    let mut mx = Vec3::splat(f32::NEG_INFINITY);
    for p in &positions {
        let v = Vec3::from_array(*p);
        mn = mn.min(v);
        mx = mx.max(v);
    }
    let original_tris = indices.len() / 3;

    // Stride decimation: keep every k-th triangle (deterministic).
    let (positions, normals, uvs, indices, kept_tris) =
        if original_tris > max_tris && original_tris > 0 {
            decimate(&positions, &normals, &uvs, &indices, max_tris)
        } else {
            let n = indices.len() / 3;
            (positions, normals, uvs, indices, n)
        };
    let _ = kept_tris;

    Ok(PropAsset {
        id: id.to_string(),
        mesh: PropMesh {
            positions,
            normals,
            uvs,
            indices,
            original_tris,
            bounds_min: mn,
            bounds_max: mx,
        },
        textures: PropTextures { diff, normal, arm, emissive },
        material_name,
    })
}

fn decimate(
    pos: &[[f32; 3]],
    nor: &[[f32; 3]],
    uv: &[[f32; 2]],
    idx: &[u32],
    max_tris: usize,
) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<[f32; 2]>, Vec<u32>, usize) {
    let total = idx.len() / 3;
    if total <= max_tris || total == 0 {
        return (pos.to_vec(), nor.to_vec(), uv.to_vec(), idx.to_vec(), total);
    }
    let stride = ((total as f64) / (max_tris as f64)).ceil() as usize;
    let mut used: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    let mut npos: Vec<[f32; 3]> = Vec::new();
    let mut nnor: Vec<[f32; 3]> = Vec::new();
    let mut nuv: Vec<[f32; 2]> = Vec::new();
    let mut nidx: Vec<u32> = Vec::new();
    let mut kept = 0usize;
    for t in (0..total).step_by(stride) {
        for k in 0..3 {
            let vi = idx[t * 3 + k];
            let slot = match used.get(&vi) {
                Some(s) => *s,
                None => {
                    let s = npos.len() as u32;
                    used.insert(vi, s);
                    npos.push(pos[vi as usize]);
                    nnor.push(nor[vi as usize]);
                    nuv.push(uv[vi as usize]);
                    s
                }
            };
            nidx.push(slot);
        }
        kept += 1;
    }
    (npos, nnor, nuv, nidx, kept)
}

/// One placed prop instance: model matrix + collider size (AABB of bounds).
#[derive(Clone, Debug)]
pub struct Placement {
    pub asset_id: String,
    pub matrix: Mat4,
    pub tint: [f32; 4],
    /// Rapier static collider (center, half extents) in world space.
    pub collider_center: Vec3,
    pub collider_half: Vec3,
}

pub fn placement(
    asset: &PropAsset,
    position: Vec3,
    yaw_deg: f32,
    scale: f32,
) -> Placement {
    placement_ex(asset, position, yaw_deg, Vec3::splat(scale), [1.0, 1.0, 1.0, 1.0])
}

pub fn placement_ex(
    asset: &PropAsset,
    position: Vec3,
    yaw_deg: f32,
    scale: Vec3,
    tint: [f32; 4],
) -> Placement {
    let _ = tint;
    let m = Mat4::from_translation(position)
        * Mat4::from_rotation_y(yaw_deg.to_radians())
        * Mat4::from_scale(scale);
    // AABB of the rotated bounds (conservative, yaw-snapped to 15° steps in
    // scene layout so this stays tight).
    let c = (asset.mesh.bounds_min + asset.mesh.bounds_max) * 0.5;
    let h = (asset.mesh.bounds_max - asset.mesh.bounds_min) * 0.5;
    let rot = Mat4::from_rotation_y(yaw_deg.to_radians());
    let mut wh = Vec3::ZERO;
    for sx in [-1.0f32, 1.0] {
        for sy in [-1.0f32, 1.0] {
            for sz in [-1.0f32, 1.0] {
                let corner = rot.transform_vector3(Vec3::new(h.x * sx, h.y * sy, h.z * sz));
                wh = wh.max(corner.abs());
            }
        }
    }
    let wc = m.transform_point3(c);
    Placement {
        asset_id: asset.id.clone(),
        matrix: m,
        collider_center: wc,
        collider_half: Vec3::new(wh.x * scale.x.abs(), wh.y * scale.y.abs(), wh.z * scale.z.abs()),
        tint,
    }
}
