//! The preview on the GPU: it uploads each decoded frame, and one shader stitches it and makes the view.

use crate::preview::Frame;
use crate::reframe::View;
use crate::source::LensMap;
use anyhow::{Result, anyhow, bail};
use eframe::egui_glow::ShaderVersion;
use eframe::glow::{self, HasContext, PixelUnpackData};
use std::sync::Arc;

const VERTEX: &str = "
out vec2 at;
void main() {
    // One triangle that covers the picture.
    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    at = vec2(p.x, 1.0 - p.y);
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
";

/// What the picture shows.
#[derive(Clone)]
pub struct Scene {
    pub frame: Arc<Frame>,
    /// `None` for a source that is already equirectangular.
    pub lens_map: Option<Arc<LensMap>>,
    pub full_range: bool,
    /// The camera and the aspect ratio of a flat view. `None`: the full 360 picture.
    pub view: Option<(View, f32)>,
}

pub struct Renderer {
    program: glow::Program,
    vertices: glow::VertexArray,
    luma: Texture,
    chroma: Texture,
    map: Texture,
    weight: Texture,
    /// What the textures hold. The values are kept, thus their addresses stay unique.
    frame: Option<Arc<Frame>>,
    lens_map: Option<Arc<LensMap>>,
}

struct Texture {
    name: glow::Texture,
    size: (usize, usize),
}

/// (internal format, format, type)
type Format = (u32, u32, u32);
const R8: Format = (glow::R8, glow::RED, glow::UNSIGNED_BYTE);
const RG8: Format = (glow::RG8, glow::RG, glow::UNSIGNED_BYTE);
const RGBA32F: Format = (glow::RGBA32F, glow::RGBA, glow::FLOAT);

impl Texture {
    /// # Safety
    /// As all calls of `gl`: its context is current.
    unsafe fn new(gl: &glow::Context, filter: u32) -> Result<Self> {
        unsafe {
            let name = gl.create_texture().map_err(|e| anyhow!(e))?;
            gl.bind_texture(glow::TEXTURE_2D, Some(name));
            for (parameter, value) in [
                (glow::TEXTURE_MIN_FILTER, filter),
                (glow::TEXTURE_MAG_FILTER, filter),
                (glow::TEXTURE_WRAP_S, glow::REPEAT),
                (glow::TEXTURE_WRAP_T, glow::CLAMP_TO_EDGE),
            ] {
                gl.tex_parameter_i32(glow::TEXTURE_2D, parameter, value as i32);
            }
            Ok(Texture { name, size: (0, 0) })
        }
    }

    /// # Safety
    /// As [`Texture::new`]. `data` has `size` pixels of `format`.
    unsafe fn upload(&mut self, gl: &glow::Context, size: (usize, usize), format: Format, data: &[u8]) {
        let (w, h) = (size.0 as i32, size.1 as i32);
        let (internal, layout, kind) = format;
        unsafe {
            gl.bind_texture(glow::TEXTURE_2D, Some(self.name));
            gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);
            if self.size != size {
                let none = PixelUnpackData::Slice(None);
                gl.tex_image_2d(glow::TEXTURE_2D, 0, internal as i32, w, h, 0, layout, kind, none);
                self.size = size;
            }
            let data = PixelUnpackData::Slice(Some(data));
            gl.tex_sub_image_2d(glow::TEXTURE_2D, 0, 0, 0, w, h, layout, kind, data);
        }
    }
}

impl Renderer {
    pub fn new(gl: &glow::Context) -> Result<Self> {
        // SAFETY: eframe calls this with its context current, as all functions of this type.
        unsafe {
            let program = gl.create_program().map_err(|e| anyhow!(e))?;
            let version = ShaderVersion::get(gl).version_declaration();
            for (kind, text) in [(glow::VERTEX_SHADER, VERTEX), (glow::FRAGMENT_SHADER, include_str!("shader.glsl"))] {
                let shader = gl.create_shader(kind).map_err(|e| anyhow!(e))?;
                gl.shader_source(shader, &format!("{version}\nprecision highp float;\nprecision highp int;\nprecision highp sampler2D;\n{text}"));
                gl.compile_shader(shader);
                if !gl.get_shader_compile_status(shader) {
                    bail!("the preview shader does not compile: {}", gl.get_shader_info_log(shader));
                }
                gl.attach_shader(program, shader);
                // The program keeps it.
                gl.delete_shader(shader);
            }
            gl.link_program(program);
            if !gl.get_program_link_status(program) {
                bail!("the preview shader does not link: {}", gl.get_program_info_log(program));
            }
            Ok(Renderer {
                program,
                vertices: gl.create_vertex_array().map_err(|e| anyhow!(e))?,
                luma: Texture::new(gl, glow::LINEAR)?,
                chroma: Texture::new(gl, glow::LINEAR)?,
                map: Texture::new(gl, glow::NEAREST)?,
                weight: Texture::new(gl, glow::LINEAR)?,
                frame: None,
                lens_map: None,
            })
        }
    }

    /// Fills the current viewport.
    pub fn paint(&mut self, gl: &glow::Context, scene: &Scene) {
        let same = |old: &Option<Arc<Frame>>| old.as_ref().is_some_and(|old| Arc::ptr_eq(old, &scene.frame));
        // SAFETY: the context is current. The sizes of the data are checked before each upload.
        unsafe {
            if !same(&self.frame) {
                let frame = &scene.frame;
                let (w, h) = frame.size;
                assert_eq!(frame.nv12.len(), w * h * 3 / 2);
                let (luma, chroma) = frame.nv12.split_at(w * h);
                self.luma.upload(gl, (w, h), R8, luma);
                self.chroma.upload(gl, (w / 2, h / 2), RG8, chroma);
                self.frame = Some(frame.clone());
            }
            if let Some(map) = &scene.lens_map
                && !self.lens_map.as_ref().is_some_and(|old| Arc::ptr_eq(old, map))
            {
                let positions: Vec<u8> = map.positions.iter().flatten().flat_map(|v| v.to_ne_bytes()).collect();
                assert_eq!(positions.len(), LensMap::WIDTH * LensMap::HEIGHT * 16);
                assert_eq!(map.weights.len(), LensMap::WIDTH * LensMap::HEIGHT);
                let size = (LensMap::WIDTH, LensMap::HEIGHT);
                self.map.upload(gl, size, RGBA32F, &positions);
                self.weight.upload(gl, size, R8, &map.weights);
                self.lens_map = Some(map.clone());
            }

            gl.use_program(Some(self.program));
            let uniform = |name: &str| gl.get_uniform_location(self.program, name);
            let textures =
                [("luma", &self.luma), ("chroma", &self.chroma), ("lens_map", &self.map), ("lens_weight", &self.weight)];
            for (unit, (name, texture)) in textures.into_iter().enumerate() {
                gl.active_texture(glow::TEXTURE0 + unit as u32);
                gl.bind_texture(glow::TEXTURE_2D, Some(texture.name));
                gl.uniform_1_i32(uniform(name).as_ref(), unit as i32);
            }
            gl.uniform_1_i32(uniform("full_range").as_ref(), scene.full_range as i32);
            gl.uniform_1_i32(uniform("flat_view").as_ref(), scene.view.is_some() as i32);
            if let Some((view, aspect)) = &scene.view {
                gl.uniform_matrix_3_f32_slice(uniform("view").as_ref(), false, &view.matrix(*aspect));
                gl.uniform_2_f32(uniform("panini").as_ref(), view.natural, view.edge());
            }
            let rotation = scene.frame.rotation.filter(|_| scene.lens_map.is_some());
            gl.uniform_1_i32(uniform("lenses").as_ref(), rotation.is_some() as i32);
            if let Some(rotation) = &rotation {
                gl.uniform_matrix_3_f32_slice(uniform("rotation").as_ref(), false, rotation);
            }
            gl.disable(glow::BLEND);
            gl.bind_vertex_array(Some(self.vertices));
            gl.draw_arrays(glow::TRIANGLES, 0, 3);
            gl.bind_vertex_array(None);
            gl.enable(glow::BLEND);
            gl.active_texture(glow::TEXTURE0);
        }
    }

    pub fn destroy(&self, gl: &glow::Context) {
        // SAFETY: the context is current, and nothing uses the objects after this.
        unsafe {
            gl.delete_program(self.program);
            gl.delete_vertex_array(self.vertices);
            for texture in [&self.luma, &self.chroma, &self.map, &self.weight] {
                gl.delete_texture(texture.name);
            }
        }
    }
}
