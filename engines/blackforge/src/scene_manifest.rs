//! Governed scene manifest: the world is DATA (`assets/scene.json`),
//! not code. This module is the single ingestion boundary:
//!
//! - schema gate: only `sharpedge-scene/v1` loads; unknown versions fail typed;
//! - path containment: every asset path must resolve inside the asset root
//!   (no absolute paths, no `..`, no symlink components escaping root);
//! - hash pinning: every file of every asset carries sha256+bytes in the
//!   manifest; mismatch fails typed before any decode;
//! - size ceilings: per-file and total asset bytes capped;
//! - triangle ceilings: enforced after geometry decode (per-asset budget);
//! - deterministic receipts: load report lists ids, hashes, tris, colliders.
//!
//! Governance mirrors the adapter lanes (sculta/seml): never trust the
//! manifest blindly, verify every artifact it names.

use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};

use glam::{Mat4, Vec3};
use serde::Deserialize;

#[derive(Debug)]
pub enum SceneError {
    Io(String),
    Parse(String),
    Schema(String),
    Containment(String),
    HashMismatch { file: String, expected: String, actual: String },
    SizeCap { file: String, size: u64, cap: u64 },
    TriangleCap { asset: String, tris: usize, cap: usize },
    MissingField(String),
    BadValue(String),
    UnpinnedDependency { asset: String, uri: String },
    UnsupportedFeature { asset: String, feature: String },
}

impl std::fmt::Display for SceneError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SceneError::Io(m) => write!(f, "scene io: {m}"),
            SceneError::Parse(m) => write!(f, "scene parse: {m}"),
            SceneError::Schema(m) => write!(f, "scene schema: {m}"),
            SceneError::Containment(m) => write!(f, "scene containment: {m}"),
            SceneError::HashMismatch { file, expected, actual } =>
                write!(f, "hash mismatch {file}: expected {expected} actual {actual}"),
            SceneError::SizeCap { file, size, cap } =>
                write!(f, "size cap {file}: {size} > {cap}"),
            SceneError::TriangleCap { asset, tris, cap } =>
                write!(f, "triangle cap {asset}: {tris} > {cap}"),
            SceneError::MissingField(m) => write!(f, "scene missing field: {m}"),
            SceneError::BadValue(m) => write!(f, "scene bad value: {m}"),
            SceneError::UnpinnedDependency { asset, uri } =>
                write!(f, "unpinned dependency {asset}: {uri}"),
            SceneError::UnsupportedFeature { asset, feature } =>
                write!(f, "unsupported glTF feature {asset}: {feature}"),
        }
    }
}
impl std::error::Error for SceneError {}

type SResult<T> = Result<T, SceneError>;

// ---------- raw manifest shapes (deny unknown top-level schema) ----------

#[derive(Debug, Deserialize)]
pub struct Manifest {
    pub schema: String,
    pub version: String,
    pub renderer: RendererCfg,
    pub lights: LightsCfg,
    pub player: PlayerCfg,
    pub shell_boxes: Vec<ShellBox>,
    pub assets: Vec<AssetEntry>,
    pub placements: Vec<PlacementEntry>,
    pub cameras: CamerasCfg,
    pub governance: GovernanceCfg,
}

#[derive(Debug, Deserialize)]
pub struct RendererCfg {
    pub width: u32,
    pub height: u32,
    pub msaa_samples: u32,
    pub shadow_size: u32,
}

#[derive(Debug, Deserialize)]
pub struct PointLightCfg {
    pub pos: [f32; 3],
    pub range: f32,
    pub color: [f32; 3],
    pub intensity: f32,
}

#[derive(Debug, Deserialize)]
pub struct LightsCfg {
    pub direction: [f32; 3],
    pub exposure: f32,
    pub fog_density: f32,
    pub point_lights: Vec<PointLightCfg>,
}

#[derive(Debug, Deserialize)]
pub struct PlayerCfg {
    pub spawn: [f32; 3],
    pub yaw: f32,
    pub tour_start: [f32; 3],
    pub tour_yaw: f32,
    pub bump_start: [f32; 3],
}

#[derive(Debug, Deserialize, Clone)]
pub struct ShellBox {
    pub center: [f32; 3],
    pub half: [f32; 3],
    pub material: u32,
    pub uv_scale: f32,
}

#[derive(Debug, Deserialize, Clone)]
pub struct FilePin {
    pub sha256: String,
    pub bytes: u64,
}

#[derive(Debug, Deserialize, Clone)]
pub struct AssetEntry {
    pub id: String,
    pub kind: String, // "textured_gltf" | "untextured_glb"
    pub path: String,
    pub max_tris: usize,
    pub files: BTreeMap<String, FilePin>,
}

#[derive(Debug, Deserialize, Clone)]
pub struct PlacementEntry {
    pub asset: String,
    pub position: [f32; 3],
    pub yaw_deg: f32,
    pub scale: Vec<f32>,
    pub tint: [f32; 4],
    pub collider: String, // "aabb" | "none"
}

#[derive(Debug, Deserialize)]
pub struct PoseCfg {
    pub name: String,
    pub eye: [f32; 3],
    pub yaw: f32,
    pub pitch: f32,
}

#[derive(Debug, Deserialize)]
pub struct CamerasCfg {
    pub legacy_poses: Vec<PoseCfg>,
    pub cinematic_poses: Vec<PoseCfg>,
}

#[derive(Debug, Deserialize)]
pub struct GovernanceCfg {
    pub asset_root: String,
    pub max_asset_bytes: u64,
    pub manifest_sha256: Option<String>,
}

// ---------- small self-contained SHA-256 (same impl family as engine) ---

pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2,
    ];
    let mut h: [u32; 8] = [0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19];
    let bitlen = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 { msg.push(0); }
    msg.extend_from_slice(&bitlen.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([chunk[i * 4], chunk[i * 4 + 1], chunk[i * 4 + 2], chunk[i * 4 + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
            (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g; g = f; f = e; e = d.wrapping_add(t1); d = c; c = b; b = a; a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a); h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c); h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e); h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g); h[7] = h[7].wrapping_add(hh);
    }
    h.iter().map(|x| format!("{x:08x}")).collect()
}

// ---------- containment ----------

/// Resolve `rel` inside `root`; reject absolute, `..`, and any symlink
/// component that would escape. Returns canonical path inside root.
pub fn contained(root: &Path, rel: &str) -> SResult<PathBuf> {
    if rel.is_empty() || rel.contains('\0') {
        return Err(SceneError::Containment(format!("empty/NUL path {rel:?}")));
    }
    let p = Path::new(rel);
    if p.is_absolute() {
        return Err(SceneError::Containment(format!("absolute path rejected: {rel}")));
    }
    for c in p.components() {
        match c {
            Component::Normal(_) | Component::CurDir => {}
            _ => return Err(SceneError::Containment(format!("unsafe component in {rel}"))),
        }
    }
    let root_abs = root.canonicalize().map_err(|e| SceneError::Io(format!("asset root: {e}")))?;
    // Walk existing prefix for symlink escapes (same posture as adapters).
    let mut cur = root_abs.join(p);
    while !cur.exists() {
        cur = cur.parent().map(|x| x.to_path_buf()).ok_or_else(|| SceneError::Containment(rel.into()))?;
    }
    let mut v = cur.clone();
    loop {
        if v.is_symlink() {
            // symlink inside root is tolerated only if its target stays inside
            match v.canonicalize() {
                Ok(real) if real.starts_with(&root_abs) => {}
                _ => return Err(SceneError::Containment(format!("symlink escapes root: {rel}"))),
            }
        }
        if v == root_abs || !v.pop() { break; }
    }
    let joined = root_abs.join(p);
    Ok(joined)
}

fn verify_pin(root: &Path, rel: &str, pin: &FilePin, cap: u64) -> SResult<PathBuf> {
    let path = contained(root, rel)?;
    let meta = std::fs::metadata(&path).map_err(|e| SceneError::Io(format!("{rel}: {e}")))?;
    if meta.len() > cap {
        return Err(SceneError::SizeCap { file: rel.into(), size: meta.len(), cap });
    }
    if meta.len() != pin.bytes {
        return Err(SceneError::HashMismatch {
            file: rel.into(),
            expected: format!("{} bytes", pin.bytes),
            actual: format!("{} bytes", meta.len()),
        });
    }
    let data = std::fs::read(&path).map_err(|e| SceneError::Io(format!("{rel}: {e}")))?;
    let actual = sha256_hex(&data);
    if actual != pin.sha256 {
        return Err(SceneError::HashMismatch { file: rel.into(), expected: pin.sha256.clone(), actual });
    }
    Ok(path)
}

// ---------- loaded world ----------

#[derive(Debug, Clone)]
pub struct LoadedAsset {
    pub id: String,
    pub kind: String,
    pub tris: usize,
    pub sha256_main: String,
    /// Declared-but-not-consumed glTF extensions (allowlisted, disclosed).
    pub tolerated_extensions: Vec<String>,
}

pub struct LoadedScene {
    pub manifest: Manifest,
    pub assets_root: PathBuf,
    pub asset_paths: BTreeMap<String, PathBuf>, // id -> main file (verified)
    pub report: Vec<LoadedAsset>,
    pub total_asset_bytes: u64,
}

fn url_decode(s: &str) -> String {
    let b = s.as_bytes(); let mut out = Vec::with_capacity(b.len()); let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            let h = std::str::from_utf8(&b[i+1..i+3]).unwrap_or("");
            if let Ok(v) = u8::from_str_radix(h, 16) { out.push(v); i += 3; continue; }
        }
        out.push(b[i]); i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Fail-closed dependency closure + feature gate over a gltf JSON document,
/// BEFORE the `gltf` crate decodes anything. Every external buffer/image
/// URI must already be pinned in the asset's `files` map (relative,
/// contained, known extension); data URIs are allowed (embedded).
/// Unsupported extensions/features fail typed.
fn preflight_gltf(asset_id: &str, main_path: &Path, entry: &AssetEntry) -> SResult<Vec<String>> {
    let text = std::fs::read_to_string(main_path)
        .map_err(|e| SceneError::Io(format!("{asset_id} preflight read: {e}")))?;
    let doc: serde_json::Value = serde_json::from_str(&text)
        .map_err(|e| SceneError::Parse(format!("{asset_id} preflight parse: {e}")))?;
    // Allowlist = declared extensions this engine knowingly does not
    // consume (receipted in the load report + KNOWN-LIMITATIONS).
    // Anything that would CHANGE consumed geometry/material data
    // (compression, draco, quantisation...) is NOT here and fails closed.
    const ALLOWED_UNCONSUMED: [&str; 2] = ["KHR_materials_transmission", "KHR_materials_emissive_strength"];
    let mut tolerated: Vec<String> = Vec::new();
    for ext in doc.get("extensionsUsed").and_then(|v| v.as_array()).cloned().unwrap_or_default() {
        let name = ext.as_str().unwrap_or("");
        if name.is_empty() { continue; }
        if ALLOWED_UNCONSUMED.contains(&name) {
            tolerated.push(name.to_string());
        } else {
            return Err(SceneError::UnsupportedFeature { asset: asset_id.into(), feature: name.into() });
        }
    }
    let mut check_uri = |uri: &str, what: &str| -> SResult<()> {
        if uri.starts_with("data:") { return Ok(()); }
        if uri.contains("://") || uri.starts_with('/') {
            return Err(SceneError::UnpinnedDependency { asset: asset_id.into(), uri: format!("{what}:{uri}") });
        }
        let dec = url_decode(uri);
        let leaf_ok = dec.rsplit('.').next().map(|e| matches!(e.to_ascii_lowercase().as_str(), "bin" | "glb" | "jpg" | "jpeg" | "png" | "webp")).unwrap_or(false);
        if !leaf_ok {
            return Err(SceneError::UnsupportedFeature { asset: asset_id.into(), feature: format!("{what} extension: {dec}") });
        }
        // pinned? match against files keys by suffix (models-relative keys)
        let pinned = entry.files.keys().any(|k| {
            let kk = url_decode(k);
            kk == dec || kk.ends_with(&format!("/{dec}")) || dec.ends_with(&format!("/{kk}"))
        });
        if !pinned {
            return Err(SceneError::UnpinnedDependency { asset: asset_id.into(), uri: format!("{what}:{dec}") });
        }
        Ok(())
    };
    for buf in doc.get("buffers").and_then(|v| v.as_array()).cloned().unwrap_or_default() {
        if let Some(u) = buf.get("uri").and_then(|v| v.as_str()) { check_uri(u, "buffer")?; }
    }
    for img in doc.get("images").and_then(|v| v.as_array()).cloned().unwrap_or_default() {
        if let Some(u) = img.get("uri").and_then(|v| v.as_str()) { check_uri(u, "image")?; }
    }
    Ok(tolerated)
}

pub fn load_manifest(scene_json: &Path) -> SResult<LoadedScene> {
    let text = std::fs::read_to_string(scene_json)
        .map_err(|e| SceneError::Io(format!("read {}: {e}", scene_json.display())))?;
    let m: Manifest = serde_json::from_str(&text).map_err(|e| SceneError::Parse(e.to_string()))?;
    if m.schema != "sharpedge-scene/v1" {
        return Err(SceneError::Schema(format!("unsupported schema {:?}", m.schema)));
    }
    if m.renderer.width == 0 || m.renderer.height == 0 {
        return Err(SceneError::BadValue("renderer dimensions must be > 0".into()));
    }
    // Manifest self-hash (tamper evidence): canonical compact sorted JSON
    // with the hash field nulled must reproduce governance.manifest_sha256.
    {
        let declared = m.governance.manifest_sha256.clone()
            .ok_or_else(|| SceneError::MissingField("governance.manifest_sha256".into()))?;
        let actual = LoadedScene::canonical_manifest_sha256(&text)?;
        if actual != declared {
            return Err(SceneError::HashMismatch {
                file: "scene.json (manifest self-hash)".into(), expected: declared, actual,
            });
        }
    }
    if m.lights.point_lights.len() > 6 {
        return Err(SceneError::BadValue(format!("point_lights {} > shader cap 6", m.lights.point_lights.len())));
    }
    // Asset root resolution: `asset_root` is project-relative. Manifests
    // conventionally live at <root>/scene.json (anchor = parent dir) or
    // at project root (anchor = manifest dir). Try manifest dir first,
    // then its parent; first existing contained root wins.
    let scene_dir = scene_json.parent().unwrap_or(Path::new("."));
    let root_rel = m.governance.asset_root.clone();
    let root = if scene_dir.join(&root_rel).exists() {
        contained(scene_dir, &root_rel)?
    } else if let Some(parent) = scene_dir.parent() {
        let parent = if parent.as_os_str().is_empty() { Path::new(".") } else { parent };
        if parent.join(&root_rel).exists() {
            contained(parent, &root_rel)?
        } else {
            return Err(SceneError::Io(format!("asset root {root_rel:?} not found near {}", scene_json.display())));
        }
    } else {
        return Err(SceneError::Io(format!("asset root {root_rel:?} not found near {}", scene_json.display())));
    };
    let cap = m.governance.max_asset_bytes;

    let mut asset_paths = BTreeMap::new();
    let mut report = Vec::new();
    let mut total: u64 = 0;
    for entry in &m.assets {
        if entry.kind != "textured_gltf" && entry.kind != "untextured_glb" {
            return Err(SceneError::BadValue(format!("asset {} kind {:?}", entry.id, entry.kind)));
        }
        let mut main_sha = String::new();
        for (rel, pin) in &entry.files {
            // files keys are asset-root-relative for governed GLBs and
            // models-relative for textured props; normalize both:
            // textured entries store paths relative to models/ subdir files
            // map uses bare names + textures/... — resolve under root/models
            // when the root-relative candidate does not exist.
            let cand = format!("models/{rel}");
            let resolved_rel = if root.join(rel).exists() { rel.clone() } else { cand };
            let path = verify_pin(&root, &resolved_rel, pin, cap)?;
            total += pin.bytes;
            if total > cap {
                return Err(SceneError::SizeCap { file: entry.id.clone(), size: total, cap });
            }
            if rel == &entry.path || resolved_rel.ends_with(&entry.path) { main_sha = pin.sha256.clone(); }
            let _ = path;
        }
        // main file for loaders
        let main_rel = if entry.kind == "textured_gltf" {
            format!("models/{}", entry.path.rsplit('/').next().unwrap_or(&entry.path))
        } else { entry.path.clone() };
        let main_path = contained(&root, &main_rel)?;
        // Fail-closed dependency closure BEFORE any decode (textured gltf
        // carries the external-URI risk; GLB is self-contained but still
        // preflighted for extension/feature discipline when JSON-parseable
        // is not applicable — GLB JSON chunk is handled by the loader).
        let mut tolerated: Vec<String> = Vec::new();
        if entry.kind == "textured_gltf" {
            tolerated = preflight_gltf(&entry.id, &main_path, entry)?;
        }
        asset_paths.insert(entry.id.clone(), main_path);
        report.push(LoadedAsset { id: entry.id.clone(), kind: entry.kind.clone(), tris: 0, sha256_main: main_sha, tolerated_extensions: tolerated });
    }
    // Placements reference known assets only.
    for pl in &m.placements {
        if !asset_paths.contains_key(&pl.asset) {
            return Err(SceneError::BadValue(format!("placement references unknown asset {:?}", pl.asset)));
        }
        if pl.collider != "aabb" && pl.collider != "none" {
            return Err(SceneError::BadValue(format!("placement collider {:?}", pl.collider)));
        }
        if pl.scale.len() != 3 {
            return Err(SceneError::BadValue(format!("placement scale len {} for {}", pl.scale.len(), pl.asset)));
        }
    }
    Ok(LoadedScene { manifest: m, assets_root: root, asset_paths, report, total_asset_bytes: total })
}

impl LoadedScene {
    pub fn check_tri_cap(&self, asset_id: &str, tris: usize) -> SResult<()> {
        let cap = self.manifest.assets.iter().find(|a| a.id == asset_id)
            .map(|a| a.max_tris).unwrap_or(0);
        if tris > cap {
            return Err(SceneError::TriangleCap { asset: asset_id.into(), tris, cap });
        }
        Ok(())
    }
    /// Canonical manifest hash (byte-exact recipe, language-independent):
    /// SHA-256 of the raw manifest bytes with the 64-char hex value of
    /// `governance.manifest_sha256` replaced by 64 zeros. (A JSON
    /// re-serialization recipe was tried first and diverged between
    /// Python and serde float formatting — byte replacement cannot drift.)
    pub fn canonical_manifest_sha256(raw_text: &str) -> SResult<String> {
        let v: serde_json::Value = serde_json::from_str(raw_text)
            .map_err(|e| SceneError::Parse(e.to_string()))?;
        let declared = v.get("governance").and_then(|g| g.get("manifest_sha256"))
            .and_then(|x| x.as_str())
            .ok_or_else(|| SceneError::MissingField("governance.manifest_sha256".into()))?;
        if declared.len() != 64 || !declared.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(SceneError::BadValue("manifest_sha256 must be 64 hex chars".into()));
        }
        let zeros = "0".repeat(64);
        let canon = raw_text.replacen(declared, &zeros, 1);
        Ok(sha256_hex(canon.as_bytes()))
    }

    pub fn verify_manifest_hash(&self, raw_text: &str) -> SResult<()> {
        let declared = self.manifest.governance.manifest_sha256.as_deref()
            .ok_or_else(|| SceneError::MissingField("governance.manifest_sha256".into()))?;
        let declared_owned = declared.to_string();
        let declared = declared_owned.as_str();
        let actual = Self::canonical_manifest_sha256(raw_text)?;
        if actual != declared {
            return Err(SceneError::HashMismatch {
                file: "scene.json (manifest self-hash)".into(),
                expected: declared.to_string(), actual,
            });
        }
        Ok(())
    }

    pub fn light_dir(&self) -> Vec3 { Vec3::from_array(self.manifest.lights.direction) }
    pub fn shell_statics(&self) -> Vec<(Vec3, Vec3)> {
        self.manifest.shell_boxes.iter()
            .map(|b| (Vec3::from_array(b.center), Vec3::from_array(b.half)))
            .collect()
    }
    pub fn placement_matrix(pl: &PlacementEntry) -> Mat4 {
        Mat4::from_translation(Vec3::from_array(pl.position))
            * Mat4::from_rotation_y(pl.yaw_deg.to_radians())
            * Mat4::from_scale(Vec3::new(pl.scale[0], pl.scale[1], pl.scale[2]))
    }
}
