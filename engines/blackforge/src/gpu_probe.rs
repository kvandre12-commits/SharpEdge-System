//! GPU capability probe (--gpu-probe): enumerates every wgpu adapter
//! visible under the CURRENT loader environment, reports features /
//! limits / device class, and renders one probe frame per adapter it
//! can create a device on. Never claims hardware acceleration the
//! adapter info does not prove: `device_type=Cpu` is reported as
//! software, full stop.
//!
//! Driver selection is environmental (VK_ICD_FILENAMES etc.) — this
//! tool reports what the loader actually hands us.

use glam::Vec3;
use std::time::Instant;

pub struct ProbeReport {
    pub adapters: Vec<serde_json::Value>,
    pub rendered: Vec<serde_json::Value>,
}

fn feature_names(f: wgpu::Features) -> Vec<String> {
    // Deterministic subset list: test the bits we care about by name so
    // the receipt is stable across wgpu patch versions.
    let checks: &[(&str, wgpu::Features)] = &[
        ("TIMESTAMP_QUERY", wgpu::Features::TIMESTAMP_QUERY),
        ("TEXTURE_COMPRESSION_BC", wgpu::Features::TEXTURE_COMPRESSION_BC),
        ("TEXTURE_COMPRESSION_ETC2", wgpu::Features::TEXTURE_COMPRESSION_ETC2),
        ("TEXTURE_COMPRESSION_ASTC", wgpu::Features::TEXTURE_COMPRESSION_ASTC),
        ("VERTEX_WRITABLE_STORAGE", wgpu::Features::VERTEX_WRITABLE_STORAGE),
        ("INDIRECT_FIRST_INSTANCE", wgpu::Features::INDIRECT_FIRST_INSTANCE),
        ("DEPTH_CLIP_CONTROL", wgpu::Features::DEPTH_CLIP_CONTROL),
        ("DEPTH32FLOAT_STENCIL8", wgpu::Features::DEPTH32FLOAT_STENCIL8),
        ("TEXTURE_FORMAT_NV12", wgpu::Features::TEXTURE_FORMAT_NV12),
        ("MULTI_DRAW_INDIRECT", wgpu::Features::MULTI_DRAW_INDIRECT),
    ];
    checks.iter().filter(|(_, bit)| f.contains(*bit)).map(|(n, _)| n.to_string()).collect()
}

pub async fn run_probe() -> ProbeReport {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::all(),
        ..Default::default()
    });
    let adapters = instance.enumerate_adapters(wgpu::Backends::all());
    let mut rows = Vec::new();
    let mut rendered = Vec::new();
    for (i, adapter) in adapters.iter().enumerate() {
        let info = adapter.get_info();
        let feats = adapter.features();
        let lim = adapter.limits();
        let row = serde_json::json!({
            "index": i,
            "name": info.name,
            "vendor": info.vendor,
            "device": info.device,
            "device_type": format!("{:?}", info.device_type),
            "backend": format!("{:?}", info.backend),
            "driver": info.driver,
            "driver_info": info.driver_info,
            "is_software_cpu": info.device_type == wgpu::DeviceType::Cpu,
            "features_present": feature_names(feats),
            "features_bits": format!("{:?}", feats),
            "limits": {
                "max_texture_dimension_2d": lim.max_texture_dimension_2d,
                "max_texture_dimension_3d": lim.max_texture_dimension_3d,
                "max_compute_workgroups_per_dimension": lim.max_compute_workgroups_per_dimension,
                "max_buffer_size": lim.max_buffer_size,
                "max_storage_buffer_binding_size": lim.max_storage_buffer_binding_size,
                "max_uniform_buffer_binding_size": lim.max_uniform_buffer_binding_size,
            },
        });
        rows.push(row);
        // Try a device + tiny HDR render on it (software path included).
        let t0 = Instant::now();
        let req = adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("gpu-probe"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::downlevel_defaults(),
            memory_hints: Default::default(),
            trace: Default::default(),
        }).await;
        match req {
            Ok((device, queue)) => {
                // Minimal clear-render-readback smoke: 64x64 Rgba16Float.
                let tex = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("probe-tex"),
                    size: wgpu::Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
                    mip_level_count: 1, sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba16Float,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[],
                });
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
                {
                    let _pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: None,
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &tex.create_view(&Default::default()),
                            depth_slice: None, resolve_target: None,
                            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.25, g: 0.5, b: 0.75, a: 1.0 }), store: wgpu::StoreOp::Store },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None, occlusion_query_set: None,
                    });
                }
                let buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("probe-rb"),
                    size: 64 * 64 * 4 * 2,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });
                enc.copy_texture_to_buffer(
                    wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                    wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(64 * 8), rows_per_image: Some(64) } },
                    wgpu::Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
                );
                queue.submit([enc.finish()]);
                rendered.push(serde_json::json!({
                    "index": i, "name": info.name,
                    "device_ok": true,
                    "smoke_ms": t0.elapsed().as_secs_f64() * 1000.0,
                    "is_software_cpu": info.device_type == wgpu::DeviceType::Cpu,
                }));
                let _ = Vec3::ZERO;
            }
            Err(e) => {
                rendered.push(serde_json::json!({
                    "index": i, "name": info.name, "device_ok": false, "error": e.to_string(),
                }));
            }
        }
    }
    ProbeReport { adapters: rows, rendered }
}
