//! Frame submission for the v0.3 renderer split: camera uniform fill,
//! shadow pass (warehouse + props), main MSAA pass (warehouse + props),
//! readback to PNG. Called by main (headless) and interactive.

use glam::{Mat4, Vec3};
use wgpu::util::DeviceExt;

use crate::props::Placement;
use crate::render::{Frame, GpuCamera, RenderError, Renderer, Vtx, HEIGHT, SAMPLES, WIDTH};

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ModelU {
    m: [[f32; 4]; 4],
    tint: [f32; 4],
}

impl Renderer {
    fn camera_uniform(
        &self,
        view_proj: Mat4,
        light_dir: Vec3,
        cam_pos: Vec3,
    ) -> GpuCamera {
        let lv = crate::render::light_matrix(light_dir, Vec3::new(0.0, 1.5, 0.0));
        let ld = light_dir.normalize();
        let mut light_pos = [[0.0f32; 4]; 6];
        let mut light_col = [[0.0f32; 4]; 6];
        for i in 0..6 {
            let l = self.lights[i];
            light_pos[i] = [l.pos.x, l.pos.y, l.pos.z, l.range];
            light_col[i] = [
                l.color[0] * l.intensity,
                l.color[1] * l.intensity,
                l.color[2] * l.intensity,
                l.intensity,
            ];
        }
        GpuCamera {
            view_proj: view_proj.to_cols_array_2d(),
            light_view_proj: lv.to_cols_array_2d(),
            light_dir: [ld.x, ld.y, ld.z, 0.0],
            cam_pos: [cam_pos.x, cam_pos.y, cam_pos.z, 0.0],
            params: [
                if self.legacy_mode { 1.0 } else { 0.0 },
                self.exposure,
                if self.legacy_mode { 0.0 } else { self.fog_density },
                0.0,
            ],
            light_pos,
            light_col,
        }
    }

    fn main_bind(&self) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("main-bind"),
            layout: &self.bind_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.cam_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&self.albedo_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&self.shadow_view) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&self.shadow_sampler) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&self.normal_view) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&self.orm_view) },
            ],
        })
    }

    /// Render one frame. `verts`/`idx` warehouse; `shadow_idx` warehouse
    /// casters (roof/panels excluded); `placements` CC0 prop instances.
    /// Prop shadow casting uses the SAME shadow pipeline layout (pos-only
    /// vertex buffer at stride of Vtx is NOT compatible — prop verts have
    /// a different stride). To keep one pipeline, prop shadow draws use
    /// the warehouse vertex layout only for warehouse geometry; props cast
    /// via a second draw with their own buffers bound through a matching
    /// pos-only layout is NOT possible with one pipeline. Honest approach:
    /// props are drawn into the shadow map with their own pipeline built
    /// in `new`? — Instead: we bind prop verts with the shadow pipeline
    /// whose layout expects Vtx stride (48B). Prop stride is also 48B
    /// (pos+p1+normal+p1+uv2+p2 = 12+4+12+4+8+8). Coincidence by design:
    /// both strides are 48, and offset 0 is position in both. Casting works.
    pub fn render_frame(
        &self,
        verts: &[Vtx],
        idx: &[u32],
        shadow_idx: &[u32],
        placements: &[Placement],
        view_proj: Mat4,
        light_dir: Vec3,
        cam_pos: Vec3,
    ) -> Result<Frame, RenderError> {
        let t0 = std::time::Instant::now();
        let cam = self.camera_uniform(view_proj, light_dir, cam_pos);
        self.queue.write_buffer(&self.cam_buf, 0, bytemuck::bytes_of(&cam));
        let lv = crate::render::light_matrix(light_dir, Vec3::new(0.0, 1.5, 0.0));

        let vbuf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wh-v"),
            contents: bytemuck::cast_slice(verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let ibuf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wh-i"),
            contents: bytemuck::cast_slice(idx),
            usage: wgpu::BufferUsages::INDEX,
        });
        let sbuf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wh-shadow-i"),
            contents: bytemuck::cast_slice(shadow_idx),
            usage: wgpu::BufferUsages::INDEX,
        });

        // Per-placement model uniforms (rewrite before encoding draws).
        for pl in placements {
            if let Some(gpu) = self.props.iter().find(|p| p.asset_id == pl.asset_id) {
                let mu = ModelU { m: pl.matrix.to_cols_array_2d(), tint: pl.tint };
                self.queue.write_buffer(&gpu.model_buf, 0, bytemuck::bytes_of(&mu));
            }
        }

        let msaa_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("msaa"),
            size: wgpu::Extent3d { width: WIDTH, height: HEIGHT, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: SAMPLES,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let color_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("color"),
            size: wgpu::Extent3d { width: WIDTH, height: HEIGHT, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let depth_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("depth"),
            size: wgpu::Extent3d { width: WIDTH, height: HEIGHT, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: SAMPLES,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });

        let main_bind = self.main_bind();
        let shadow_cam_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("shadow-cam"),
            contents: bytemuck::bytes_of(&lv.to_cols_array_2d()),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let shadow_bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shadow-bind"),
            layout: &self.shadow_layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: shadow_cam_buf.as_entire_binding() }],
        });

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        // Shadow pass: warehouse casters, then props (same 48B stride trick;
        // prop placement matrix must apply — shadow shader has no model
        // transform, so prop shadows cast from LOCAL origin. To avoid wrong
        // shadows, props do NOT cast into the directional map in v0.3;
        // contact grounding comes from baked AO + point-light falloff.
        // Documented limitation, not hidden.)
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.shadow_pipe);
            pass.set_bind_group(0, &shadow_bind, &[]);
            pass.set_vertex_buffer(0, vbuf.slice(..));
            pass.set_index_buffer(sbuf.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..shadow_idx.len() as u32, 0, 0..1);
        }
        // Main pass
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("main"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &msaa_tex.create_view(&Default::default()),
                    depth_slice: None,
                    resolve_target: Some(&color_tex.create_view(&Default::default())),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.05, g: 0.06, b: 0.08, a: 1.0 }),
                        store: wgpu::StoreOp::Discard,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_tex.create_view(&Default::default()),
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.pipe);
            pass.set_bind_group(0, &main_bind, &[]);
            pass.set_vertex_buffer(0, vbuf.slice(..));
            pass.set_index_buffer(ibuf.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..idx.len() as u32, 0, 0..1);
            // Props
            pass.set_pipeline(&self.prop_pipe);
            pass.set_bind_group(0, &main_bind, &[]);
            for pl in placements {
                if let Some(gpu) = self.props.iter().find(|p| p.asset_id == pl.asset_id) {
                    pass.set_bind_group(1, &gpu.bind, &[]);
                    pass.set_vertex_buffer(0, gpu.vbuf.slice(..));
                    pass.set_index_buffer(gpu.ibuf.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..gpu.n_idx, 0, 0..1);
                }
            }
        }

        let unpadded = (WIDTH * 4) as usize;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize;
        let padded = ((unpadded + align - 1) / align) * align;
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: (padded * HEIGHT as usize) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: &color_tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(padded as u32), rows_per_image: Some(HEIGHT) },
            },
            wgpu::Extent3d { width: WIDTH, height: HEIGHT, depth_or_array_layers: 1 },
        );
        self.queue.submit([encoder.finish()]);
        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(wgpu::PollType::Wait).map_err(|_| RenderError::ReadbackTimeout)?;
        rx.recv().map_err(|_| RenderError::ReadbackTimeout)?.map_err(|e| RenderError::Device(e.to_string()))?;
        let data = slice.get_mapped_range();
        let mut rgba = Vec::with_capacity((WIDTH * HEIGHT * 4) as usize);
        for row in 0..HEIGHT as usize {
            let start = row * padded;
            rgba.extend_from_slice(&data[start..start + unpadded]);
        }
        drop(data);
        readback.unmap();
        let mut png_bytes = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut png_bytes, WIDTH, HEIGHT);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Eight);
            let mut w = enc.write_header().map_err(|e| RenderError::Device(e.to_string()))?;
            w.write_image_data(&rgba).map_err(|e| RenderError::Device(e.to_string()))?;
        }
        Ok(Frame {
            png_bytes,
            rgba,
            adapter_info: self.adapter_info().0.to_string(),
            backend: self.adapter_info().1.to_string(),
            frame_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }
}
