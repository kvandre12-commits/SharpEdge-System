//! glTF/GLB import via the `gltf` crate: geometry + PBR material params +
//! embedded texture decode (image crate).
//!
//! v0.3-candidate (--glb ingestion, directive C): validation is
//! FEATURE-SPECIFIC. Meshes+positions are required; textures are OPTIONAL
//! (untextured PBR materials are valid when factors are sufficient);
//! missing normals are computed flat (per-face) instead of the old blanket
//! [0,1,0] fill. `has_normals`/`has_texture` report what the file carried.
//! The frozen v0.2 baseline (blanket NoTextures rejection) is untouched.

use std::path::Path;

#[derive(Debug)]
pub enum GltfError {
    Open(String),
    NoMeshes,
    /// Feature-specific: a texture-bearing path was requested but the
    /// material carries no base-color texture. Untextured PBR is valid;
    /// callers that only need factors must not treat this as fatal.
    NoTextures,
    NoPositions,
}

impl std::fmt::Display for GltfError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GltfError::Open(m) => write!(f, "gltf open: {m}"),
            GltfError::NoMeshes => write!(f, "gltf: no meshes"),
            GltfError::NoTextures => write!(f, "gltf: no textures (feature absent; untextured PBR remains valid)"),
        GltfError::NoPositions => write!(f, "gltf: no POSITION data"),
        }
    }
}
impl std::error::Error for GltfError {}

pub struct GltfModel {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
    pub base_color_factor: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    /// Decoded base-color texture RGBA (if the material has one).
    pub texture_rgba: Option<(u32, u32, Vec<u8>)>,
    pub mesh_count: usize,
    /// True iff the file carried a NORMAL accessor (vs computed flat).
    pub has_normals: bool,
    /// True iff a base-color texture was present and decoded.
    pub has_texture: bool,
}

pub fn load_glb(path: &Path) -> Result<GltfModel, GltfError> {
    let (doc, buffers, images) =
        gltf::import(path).map_err(|e| GltfError::Open(e.to_string()))?;

    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    let mut mesh_count = 0usize;
    let mut base_color_factor = [1.0f32; 4];
    let mut metallic = 0.0f32;
    let mut roughness = 1.0f32;
    let mut texture_rgba: Option<(u32, u32, Vec<u8>)> = None;
    let mut has_normals = false;
    let mut normals_computed = false;

    for mesh in doc.meshes() {
        mesh_count += 1;
        for prim in mesh.primitives() {
            let reader = prim.reader(|buf| Some(&buffers[buf.index()]));
            let pos: Vec<[f32; 3]> = reader
                .read_positions()
                .ok_or_else(|| GltfError::Open("primitive without POSITION".into()))?
                .collect();
            let nor: Vec<[f32; 3]> = match reader.read_normals() {
                Some(n) => { has_normals = true; n.collect() }
                None => vec![[0.0, 1.0, 0.0]; pos.len()], // placeholder; replaced by flat computation below
            };
            let uvv: Vec<[f32; 2]> = match reader.read_tex_coords(0) {
                Some(t) => t.into_f32().collect(),
                None => vec![[0.0, 0.0]; pos.len()],
            };
            let base = positions.len() as u32;
            positions.extend_from_slice(&pos);
            normals.extend_from_slice(&nor);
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
            // First textured PBR material wins (samples are single-material).
            let mat = prim.material();
            let pbr = mat.pbr_metallic_roughness();
            base_color_factor = pbr.base_color_factor();
            metallic = pbr.metallic_factor();
            roughness = pbr.roughness_factor();
            if texture_rgba.is_none() {
                if let Some(tex) = pbr.base_color_texture() {
                    let source = tex.texture().source();
                    if let Some(img) = images.get(source.index()) {
                        let w = img.width;
                        let h = img.height;
                        let rgba = to_rgba8(&img.format, &img.pixels);
                        if rgba.len() == (w * h * 4) as usize {
                            texture_rgba = Some((w, h, rgba));
                        }
                    }
                }
            }
        }
    }
    if mesh_count == 0 {
        return Err(GltfError::NoMeshes);
    }
    if positions.is_empty() {
        return Err(GltfError::NoPositions);
    }
    // Feature-specific validation (directive C): textures are optional.
    // Untextured PBR models load fine on material factors alone.
    let has_texture = texture_rgba.is_some();
    if !has_normals {
        normals = flat_normals(&positions, &indices);
        normals_computed = true;
    }
    let _ = normals_computed;
    Ok(GltfModel {
        positions,
        normals,
        uvs,
        indices,
        base_color_factor,
        metallic,
        roughness,
        texture_rgba,
        mesh_count,
        has_normals,
        has_texture,
    })
}

/// Normalize any glTF decoded image format to RGBA8 for GPU upload.
/// (BoxTextured's PNG decodes as R8G8B8; uploading it as RGBA silently
/// overruns the source buffer — caught by wgpu validation, fixed here.)
fn to_rgba8(format: &gltf::image::Format, pixels: &[u8]) -> Vec<u8> {
    use gltf::image::Format::*;
    let (channels, stride): (usize, usize) = match format {
        R8 => (1, 1),
        R8G8 => (2, 2),
        R8G8B8 => (3, 3),
        R8G8B8A8 => (4, 4),
        R16 => (2, 2),
        R16G16 => (4, 4),
        R16G16B16 => (6, 6),
        R16G16B16A16 => (8, 8),
        _ => (4, 4),
    };
    if channels == 4 && stride == 4 {
        return pixels.to_vec();
    }
    let n = pixels.len() / stride.max(1);
    let mut out = Vec::with_capacity(n * 4);
    for i in 0..n {
        let b = &pixels[i * stride..(i + 1) * stride];
        match channels {
            1 => out.extend_from_slice(&[b[0], b[0], b[0], 255]),
            2 => out.extend_from_slice(&[b[0], b[0], b[0], b[1]]),
            3 => out.extend_from_slice(&[b[0], b[1], b[2], 255]),
            _ => out.extend_from_slice(&pixels[i * 4..i * 4 + 4]),
        }
    }
    out
}

/// Flat (per-face) normals for meshes without a NORMAL accessor.
/// Welded by exact position; each face contributes its geometric normal
/// to its three corners; result normalised. Orientation follows winding.
fn flat_normals(positions: &[[f32; 3]], indices: &[u32]) -> Vec<[f32; 3]> {
    let mut out = vec![[0.0f32; 3]; positions.len()];
    for tri in indices.chunks_exact(3) {
        let (a, b, c) = (positions[tri[0] as usize], positions[tri[1] as usize], positions[tri[2] as usize]);
        let u = [b[0]-a[0], b[1]-a[1], b[2]-a[2]];
        let v = [c[0]-a[0], c[1]-a[1], c[2]-a[2]];
        let n = [u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0]];
        let l = (n[0]*n[0]+n[1]*n[1]+n[2]*n[2]).sqrt();
        if l <= 0.0 { continue; }
        let n = [n[0]/l, n[1]/l, n[2]/l];
        for &i in tri { out[i as usize] = n; }
    }
    // Untouched vertices (degenerate) get +Y.
    for n in out.iter_mut() { if n == &[0.0, 0.0, 0.0] { *n = [0.0, 1.0, 0.0]; } }
    out
}
