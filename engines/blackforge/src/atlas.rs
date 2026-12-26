//! Procedural PBR texture atlas (own generated assets, no third-party art).
//!
//! 4x4 tiles of 256px in a 1024x1024 RGBA atlas. Each tile gets a base-color
//! pattern + matching roughness/metalness packed into G/B channels:
//! R=base luminance is carried by the shader's albedo texture; here we bake
//! color directly and store roughness in A of a second atlas is overkill —
//! so each tile is (baseColor rgb, roughness in a). Metalness per-material
//! scalar in the instance data. Deterministic LCG noise — no RNG deps.

pub const TILE: u32 = 256;
pub const GRID: u32 = 4;
pub const SIZE: u32 = TILE * GRID;

/// Material ids in the atlas.
pub const CONCRETE: u32 = 0;
pub const METAL: u32 = 1;
pub const WOOD: u32 = 2;
pub const WALL_PANEL: u32 = 3;
pub const SAFETY_YELLOW: u32 = 4;
pub const DARK_STEEL: u32 = 5;
pub const ROOF: u32 = 6;
pub const GLASSISH: u32 = 7;
pub const LIGHT_PANEL: u32 = 8;
pub const REACTOR_CORE: u32 = 9; // Art Director: shaped cyan emissive (HEART)

pub struct Atlas {
    /// RGBA8, a = roughness*255.
    pub rgba: Vec<u8>,
    /// Tangent-space normal map (RGB), derived from tile luminance gradient.
    pub normal_rgba: Vec<u8>,
    /// ORM packed: R=AO (1.0 mostly; crevices baked per tile), G=roughness, B=metalness.
    pub orm_rgba: Vec<u8>,
    /// Per-tile (roughness, metalness) defaults.
    pub params: [(f32, f32); 9],
}

fn tile_ao(mat: u32, x: u32, y: u32) -> f32 {
    // Cheap cavity terms: panel seams, wood grain valleys, metal ribs darken AO.
    let n = fbm(x, y);
    match mat {
        WALL_PANEL => {
            if x % 128 < 6 || y % 128 < 6 { 0.55 } else { 0.92 + n * 0.08 }
        }
        METAL => if y % 32 < 5 { 0.6 } else { 0.95 },
        WOOD => 0.8 + n * 0.2,
        CONCRETE => 0.85 + n * 0.15,
        _ => 0.9 + n * 0.1,
    }
}

fn hash2(x: u32, y: u32) -> u32 {
    let mut h = x.wrapping_mul(0x9E3779B1) ^ y.wrapping_mul(0x85EBCA6B);
    h ^= h >> 13;
    h.wrapping_mul(0xC2B2AE35)
}

fn noise(x: u32, y: u32) -> f32 {
    (hash2(x, y) % 10000) as f32 / 10000.0
}

fn fbm(x: u32, y: u32) -> f32 {
    let mut v = 0.0;
    let mut amp = 0.55;
    let mut fx = x;
    let mut fy = y;
    for _ in 0..4 {
        v += noise(fx, fy) * amp;
        fx *= 2;
        fy *= 2;
        amp *= 0.5;
    }
    (v * 1.6).min(1.0)
}

fn tile_pixel(mat: u32, x: u32, y: u32) -> (f32, f32, f32, f32) {
    let n = fbm(x, y);
    let n2 = fbm(x / 3 + 91, y / 3 + 47);
    match mat {
        CONCRETE => {
            let g = 0.42 + n * 0.16;
            (g, g * 1.01, g * 0.98, 0.92)
        }
        METAL => {
            let ribs = if y % 32 < 3 { 0.55 } else { 1.0 };
            let g = (0.52 + n * 0.12) * ribs;
            (g, g, g * 1.04, 0.45)
        }
        WOOD => {
            let grain = ((y as f32) * 0.35).sin() * 0.5 + 0.5;
            let r = 0.48 + grain * 0.14 + n2 * 0.08;
            (r, r * 0.62, r * 0.34, 0.8)
        }
        WALL_PANEL => {
            let seam = x % 128 < 2 || y % 128 < 2;
            let base = if seam { 0.30 } else { 0.62 + n * 0.10 };
            (base * 0.95, base, base * 1.03, 0.65)
        }
        SAFETY_YELLOW => {
            let worn = n2 > 0.82;
            if worn { (0.35, 0.33, 0.30, 0.85) } else { (0.85, 0.62, 0.10, 0.6) }
        }
        DARK_STEEL => {
            let g = 0.22 + n * 0.08;
            (g, g, g * 1.05, 0.5)
        }
        ROOF => {
            let g = 0.28 + n * 0.10;
            (g, g * 1.02, g * 1.08, 0.85)
        }
        GLASSISH => {
            // Tinted, low roughness (opaque pass)
            (0.35, 0.45, 0.52, 0.15)
        }
        REACTOR_CORE => {
            // THE HEART tile: saturated cyan emissive cell (Art Director).
            (0.30, 0.92, 1.05, 0.15)
        }
        _ => {
            // LIGHT_PANEL: near-white emissive ceiling fixture
            (0.92, 0.95, 1.0, 0.25)
        }
    }
}

pub fn build_atlas() -> Atlas {
    let mut rgba = vec![0u8; (SIZE * SIZE * 4) as usize];
    for ty in 0..GRID {
        for tx in 0..GRID {
            let mat = ty * GRID + tx;
            if mat > REACTOR_CORE {
                continue;
            }
            for y in 0..TILE {
                for x in 0..TILE {
                    let (r, g, b, a) = tile_pixel(mat, x, y);
                    let px = (((ty * TILE + y) * SIZE + (tx * TILE + x)) * 4) as usize;
                    rgba[px] = (r.clamp(0.0, 1.0) * 255.0) as u8;
                    rgba[px + 1] = (g.clamp(0.0, 1.0) * 255.0) as u8;
                    rgba[px + 2] = (b.clamp(0.0, 1.0) * 255.0) as u8;
                    rgba[px + 3] = (a.clamp(0.0, 1.0) * 255.0) as u8;
                }
            }
        }
    }
    // Normal map from luminance gradient + ORM from params/ao.
    let mut normal_rgba = vec![0u8; (SIZE * SIZE * 4) as usize];
    let mut orm_rgba = vec![0u8; (SIZE * SIZE * 4) as usize];
    let lum = |x: u32, y: u32, rgba: &[u8]| -> f32 {
        let i = (((y % SIZE) * SIZE + (x % SIZE)) * 4) as usize;
        rgba[i] as f32 / 255.0
    };
    let params_arr: [(f32, f32); 10] = [
        (0.92, 0.0), (0.45, 0.9), (0.8, 0.0), (0.65, 0.4), (0.6, 0.1),
        (0.5, 0.85), (0.85, 0.3), (0.15, 0.9), (0.25, 0.0), (0.3, 0.2),
    ];
    for ty in 0..GRID {
        for tx in 0..GRID {
            let mat = ty * GRID + tx;
            if mat > REACTOR_CORE { continue; }
            let (rough, metal) = params_arr[mat as usize];
            for y in 0..TILE {
                for x in 0..TILE {
                    let gx = (tx * TILE + x) as u32;
                    let gy = (ty * TILE + y) as u32;
                    let hl = lum(gx.saturating_sub(1), gy, &rgba);
                    let hr = lum(gx + 1, gy, &rgba);
                    let hu = lum(gx, gy.saturating_sub(1), &rgba);
                    let hd = lum(gx, gy + 1, &rgba);
                    let strength = 2.0;
                    let nx = (hl - hr) * strength;
                    let ny = (hd - hu) * strength;
                    let inv = 1.0 / (nx * nx + ny * ny + 1.0f32).sqrt();
                    let i = ((gy * SIZE + gx) * 4) as usize;
                    normal_rgba[i] = ((nx * inv * 0.5 + 0.5) * 255.0) as u8;
                    normal_rgba[i + 1] = ((ny * inv * 0.5 + 0.5) * 255.0) as u8;
                    normal_rgba[i + 2] = ((inv * 0.5 + 0.5) * 255.0) as u8;
                    normal_rgba[i + 3] = 255;
                    let ao = tile_ao(mat, x, y);
                    orm_rgba[i] = (ao.clamp(0.0, 1.0) * 255.0) as u8;
                    orm_rgba[i + 1] = (rough * 255.0) as u8;
                    orm_rgba[i + 2] = (metal * 255.0) as u8;
                    orm_rgba[i + 3] = 255;
                }
            }
        }
    }
    Atlas {
        rgba,
        normal_rgba,
        orm_rgba,
        params: [
            (0.92, 0.0),
            (0.45, 0.9),
            (0.8, 0.0),
            (0.65, 0.4),
            (0.6, 0.1),
            (0.5, 0.85),
            (0.85, 0.3),
            (0.15, 0.9),
            (0.25, 0.0),
        ],
    }
}

/// CPU box-downsampled mip chain for an RGBA8 image (level 0 = input).
/// Used instead of GPU blits: deterministic, no extra pipeline state.
pub fn mip_chain(rgba: &[u8], mut w: u32, mut h: u32) -> Vec<(u32, u32, Vec<u8>)> {
    let mut levels = vec![(w, h, rgba.to_vec())];
    loop {
        if w <= 1 && h <= 1 {
            break;
        }
        let (lw, lh, src) = levels.last().unwrap().clone();
        let (nw, nh) = ((lw / 2).max(1), (lh / 2).max(1));
        let mut dst = vec![0u8; (nw * nh * 4) as usize];
        for y in 0..nh {
            for x in 0..nw {
                let mut acc = [0u32; 4];
                let mut cnt = 0u32;
                for dy in 0..2 {
                    for dx in 0..2 {
                        let sx = x * 2 + dx;
                        let sy = y * 2 + dy;
                        if sx < lw && sy < lh {
                            let i = ((sy * lw + sx) * 4) as usize;
                            for c in 0..4 {
                                acc[c] += src[i + c] as u32;
                            }
                            cnt += 1;
                        }
                    }
                }
                let o = ((y * nw + x) * 4) as usize;
                for c in 0..4 {
                    dst[o + c] = (acc[c] / cnt.max(1)) as u8;
                }
            }
        }
        levels.push((nw, nh, dst));
        w = nw;
        h = nh;
        if levels.len() >= 5 {
            break;
        }
    }
    levels
}

/// UV rect for a material tile (0.5px inset avoids bleed).
pub fn tile_uv(mat: u32) -> [f32; 4] {
    let tx = (mat % GRID) as f32;
    let ty = (mat / GRID) as f32;
    let inset = 1.0 / SIZE as f32;
    let tw = TILE as f32 / SIZE as f32;
    [tx * tw + inset, ty * tw + inset, (tx + 1.0) * tw - inset, (ty + 1.0) * tw - inset]
}
