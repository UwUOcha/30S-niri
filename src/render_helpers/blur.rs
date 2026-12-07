use std::cmp::max;
use std::iter::{once, zip};
use std::rc::Rc;

use anyhow::{ensure, Context as _};
use smithay::backend::allocator::Fourcc;
use smithay::backend::renderer::gles::{ffi, link_program, GlesError, GlesRenderer, GlesTexture};
use smithay::backend::renderer::{ContextId, Renderer as _, Texture as _};
use smithay::gpu_span_location;
use smithay::utils::{Buffer, Rectangle, Scale, Size};

use crate::render_helpers::shaders::Shaders;

const BLUR_VERTICES: [f32; 12] = [
    0.0, 0.0, //
    0.0, 1.0, //
    1.0, 1.0, //
    0.0, 0.0, //
    1.0, 1.0, //
    1.0, 0.0, //
];

#[derive(Debug)]
pub struct Blur {
    program: BlurProgram,
    /// Context ID of the renderer that created the program and the textures.
    renderer_context_id: ContextId<GlesTexture>,
    /// Source texture size the cached pyramid textures were allocated for.
    source_size: Size<i32, Buffer>,
    /// Lowest mip level stored in `textures` (`0` for full-res output, `1` when upsampling stops
    /// at level >= 1 and level 0 is never allocated).
    base_level: usize,
    /// Pyramid textures for levels `base_level..=passes`, large to small.
    ///
    /// Created lazily and stored here to avoid recreating blur textures frequently.
    textures: Vec<GlesTexture>,
}

#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct BlurOptions {
    pub passes: u8,
    pub offset: f64,
}

impl BlurOptions {
    /// Normalizes `(passes, offset)` so each Dual Kawase pass stays within Nyquist-safe
    /// tap spacing (`offset <= 1.5`), preventing comb-filter holes, ghosting, and shimmering
    /// on high-frequency geometry while preserving the exact Gaussian-equivalent blur variance
    /// (`sigma^2 ~ offset^2 * (4^passes - 1)`).
    pub fn effective(self) -> (usize, f32) {
        let mut passes = self.passes.clamp(1, 31) as usize;
        let mut offset = self.offset.max(0.0) as f32;

        while offset > 1.5 && passes < 6 {
            let prev_span = ((1u64 << (2 * passes)) - 1) as f64;
            let next_span = ((1u64 << (2 * (passes + 1))) - 1) as f64;
            offset = (offset as f64 * (prev_span / next_span).sqrt()) as f32;
            passes += 1;
        }

        (passes, offset)
    }

    /// Gaussian-equivalent standard deviation in source pixels for this Dual Kawase blur.
    pub fn sigma(self) -> f64 {
        let (passes, offset) = self.effective();
        let span = ((1u64 << (2 * passes.min(12))) - 1) as f64;
        // Per-axis variance per pass: down = 0.5 * o^2, up = (4/3) * o^2 -> (11/6) * o^2;
        // geometric sum over 4^k gives (11/18) * o^2 * (4^passes - 1).
        (offset as f64) * ((11.0 / 18.0) * span).sqrt()
    }

    /// Physical pixel halo margin around a blurred region so edge pixels blur surrounding
    /// wallpaper/surfaces instead of snapping on `CLAMP_TO_EDGE`.
    pub fn halo_margin(self) -> i32 {
        // 2.5 * sigma covers ~98.8% of one-sided Gaussian tail energy; cap to avoid
        // full-screen capture overhead on extreme blur configs.
        (self.sigma() * 2.5).ceil().clamp(0.0, 192.0) as i32
    }

    /// World-space pixel alignment grid (`2^passes`, capped at 64 px) so the downsample
    /// pyramid stays phase-locked to the stationary output pixel grid while windows pan.
    pub fn alignment_grid(self) -> i32 {
        let (passes, _) = self.effective();
        1i32 << passes.min(6)
    }

    /// Mip level at which the upsample pyramid terminates.
    ///
    /// Light blurs (`eff_passes < 4`) upsample to level 0 (full resolution) to keep subtle
    /// blurs sharp. Heavy blurs (`eff_passes >= 4`) have negligible energy above half-res
    /// (or quarter-res for `eff_passes >= 6`), so terminating early avoids allocating and
    /// writing the largest mip level(s) while hardware bilinear filtering reconstructs the
    /// smooth field cleanly.
    pub fn output_level(self) -> usize {
        let (passes, _) = self.effective();
        if passes >= 6 {
            2
        } else if passes >= 4 {
            1
        } else {
            0
        }
    }

    /// Lowest mip level that must be allocated in `Blur::textures`.
    ///
    /// Downsampling reads level 0 directly from the caller's source texture, so level 0 is
    /// only needed when `output_level() == 0`.
    pub fn base_level(self) -> usize {
        usize::from(self.output_level() > 0)
    }
}

/// Computes the pixel dimensions of mip `level` derived from `source`.
pub fn mip_size(source: Size<i32, Buffer>, level: usize) -> Size<i32, Buffer> {
    let mut w = source.w;
    let mut h = source.h;
    for _ in 0..level {
        w = max(1, w / 2);
        h = max(1, h / 2);
    }
    Size::new(w, h)
}

/// Computes the mip sizes that `Blur::prepare_textures` allocates for `source` and `options`.
pub fn pyramid_allocation_sizes(
    source: Size<i32, Buffer>,
    options: BlurOptions,
) -> Vec<Size<i32, Buffer>> {
    let (passes, _) = options.effective();
    let base_level = options.base_level();
    let mut sizes = Vec::with_capacity(passes + 1 - base_level);
    let mut w = source.w;
    let mut h = source.h;
    for level in 0..=passes {
        if level >= base_level {
            sizes.push(Size::new(w, h));
        }
        w = max(1, w / 2);
        h = max(1, h / 2);
    }
    sizes
}

/// Maps a source rectangle in `from_size` buffer coordinates into `to_size` buffer coordinates
/// while preserving identical normalized UV coordinates `[0, 1]`.
pub fn scale_buffer_rect(
    rect: Rectangle<f64, Buffer>,
    from_size: Size<i32, Buffer>,
    to_size: Size<i32, Buffer>,
) -> Rectangle<f64, Buffer> {
    if from_size == to_size {
        return rect;
    }
    let scale = Scale::from((
        to_size.w as f64 / from_size.w.max(1) as f64,
        to_size.h as f64 / from_size.h.max(1) as f64,
    ));
    rect.upscale(scale)
}

impl From<niri_config::Blur> for BlurOptions {
    fn from(config: niri_config::Blur) -> Self {
        Self {
            passes: config.passes,
            offset: config.offset,
        }
    }
}

#[derive(Debug, Clone)]
pub struct BlurProgram(Rc<BlurProgramInner>);

#[derive(Debug)]
struct BlurProgramInner {
    down: BlurProgramInternal,
    up: BlurProgramInternal,
    fbo: ffi::types::GLuint,
    vbo: ffi::types::GLuint,
}

#[derive(Debug)]
struct BlurProgramInternal {
    program: ffi::types::GLuint,
    uniform_tex: ffi::types::GLint,
    uniform_half_pixel: ffi::types::GLint,
    uniform_offset: ffi::types::GLint,
    attrib_vert: ffi::types::GLint,
}

unsafe fn compile_program(gl: &ffi::Gles2, src: &str) -> Result<BlurProgramInternal, GlesError> {
    let program = unsafe { link_program(gl, include_str!("shaders/blur.vert"), src)? };

    let vert = c"vert";
    let tex = c"tex";
    let half_pixel = c"half_pixel";
    let offset = c"offset";

    Ok(BlurProgramInternal {
        program,
        uniform_tex: gl.GetUniformLocation(program, tex.as_ptr()),
        uniform_half_pixel: gl.GetUniformLocation(program, half_pixel.as_ptr()),
        uniform_offset: gl.GetUniformLocation(program, offset.as_ptr()),
        attrib_vert: gl.GetAttribLocation(program, vert.as_ptr()),
    })
}

impl BlurProgram {
    pub fn compile(renderer: &mut GlesRenderer) -> anyhow::Result<Self> {
        renderer
            .with_context(move |gl| unsafe {
                let down = compile_program(gl, include_str!("shaders/blur_down.frag"))
                    .context("error compiling blur_down shader")?;
                let up = compile_program(gl, include_str!("shaders/blur_up.frag"))
                    .context("error compiling blur_up shader")?;
                let mut fbo = 0;
                gl.GenFramebuffers(1, &mut fbo);

                let mut vbo = 0;
                gl.GenBuffers(1, &mut vbo);
                let mut prev_vbo = 0i32;
                gl.GetIntegerv(ffi::ARRAY_BUFFER_BINDING, &mut prev_vbo);
                gl.BindBuffer(ffi::ARRAY_BUFFER, vbo);
                gl.BufferData(
                    ffi::ARRAY_BUFFER,
                    std::mem::size_of_val(&BLUR_VERTICES) as isize,
                    BLUR_VERTICES.as_ptr().cast(),
                    ffi::STATIC_DRAW,
                );
                gl.BindBuffer(ffi::ARRAY_BUFFER, prev_vbo as u32);

                Ok(Self(Rc::new(BlurProgramInner { down, up, fbo, vbo })))
            })
            .context("error making GL context current")?
    }

    pub fn destroy(self, renderer: &mut GlesRenderer) -> Result<(), GlesError> {
        renderer.with_context(move |gl| unsafe {
            gl.DeleteBuffers(1, &self.0.vbo);
            gl.DeleteFramebuffers(1, &self.0.fbo);
            gl.DeleteProgram(self.0.down.program);
            gl.DeleteProgram(self.0.up.program);
        })
    }
}

impl Blur {
    pub fn new(renderer: &mut GlesRenderer) -> Option<Self> {
        let program = Shaders::get(renderer).blur.clone()?;
        Some(Self {
            program,
            renderer_context_id: renderer.context_id(),
            source_size: Size::default(),
            base_level: 0,
            textures: Vec::new(),
        })
    }

    pub fn context_id(&self) -> ContextId<GlesTexture> {
        self.renderer_context_id.clone()
    }

    pub fn prepare_textures(
        &mut self,
        mut create_texture: impl FnMut(Fourcc, Size<i32, Buffer>) -> Result<GlesTexture, GlesError>,
        source: &GlesTexture,
        options: BlurOptions,
    ) -> anyhow::Result<()> {
        let _span = tracy_client::span!("Blur::prepare_textures");

        let (passes, _) = options.effective();
        let base_level = options.base_level();
        let needed_len = passes + 1 - base_level;
        let size = source.size();
        let target_format = source.format().unwrap_or(Fourcc::Abgr8888);

        if !self.textures.is_empty() {
            if self.source_size != size {
                trace!(
                    "recreating textures: source size changed from {} × {} to {} × {}",
                    self.source_size.w,
                    self.source_size.h,
                    size.w,
                    size.h
                );
                self.textures.clear();
            } else if self.base_level != base_level {
                trace!(
                    "recreating textures: base level changed from {} to {}",
                    self.base_level,
                    base_level
                );
                self.textures.clear();
            } else if self.textures[0].format() != Some(target_format) {
                trace!(
                    "recreating textures: format changed from {:?} to {:?}",
                    self.textures[0].format(),
                    target_format
                );
                self.textures.clear();
            } else if self.textures.iter_mut().any(|tex| !tex.is_unique_reference()) {
                debug!("recreating textures: not unique");
                self.textures.clear();
            }
        }

        self.source_size = size;
        self.base_level = base_level;

        // Create any missing textures for levels `base_level..=passes`.
        let mut w = size.w;
        let mut h = size.h;
        for level in 0..=passes {
            let level_size = Size::new(w, h);
            w = max(1, w / 2);
            h = max(1, h / 2);

            if level < base_level {
                continue;
            }

            let idx = level - base_level;
            if self.textures.len() > idx {
                // This texture already exists.
                continue;
            }

            let texture: GlesTexture =
                create_texture(target_format, level_size).context("error creating texture")?;
            self.textures.push(texture);
        }

        // Drop any no longer needed textures.
        self.textures.drain(needed_len..);

        Ok(())
    }

    pub fn render(
        &mut self,
        renderer: &mut GlesRenderer,
        source: &GlesTexture,
        options: BlurOptions,
    ) -> anyhow::Result<GlesTexture> {
        let _span = tracy_client::span!("Blur::render");
        trace!("rendering blur");

        ensure!(
            renderer.context_id() == self.renderer_context_id,
            "wrong renderer"
        );

        let (passes, eff_offset) = options.effective();
        let output_level = options.output_level();
        let base_level = options.base_level();
        let expected_len = passes + 1 - base_level;
        let output_idx = output_level - base_level;
        let size = source.size();

        ensure!(
            self.source_size == size && self.base_level == base_level,
            "blur textures not prepared for source size {size:?} / base_level {base_level}"
        );

        ensure!(
            self.textures.len() == expected_len,
            "wrong textures len: expected {expected_len}, got {}",
            self.textures.len()
        );

        let expected_output_size = mip_size(size, output_level);
        let output = &mut self.textures[output_idx];
        ensure!(
            output.size() == expected_output_size,
            "wrong output texture size: expected {expected_output_size:?}, got {:?}",
            output.size()
        );

        ensure!(
            output.is_unique_reference(),
            "output texture has a non-unique reference"
        );

        renderer.with_profiled_context(gpu_span_location!("Blur::render"), |gl| unsafe {
            gl.Disable(ffi::BLEND);
            gl.Disable(ffi::SCISSOR_TEST);

            gl.ActiveTexture(ffi::TEXTURE0);

            gl.BindFramebuffer(ffi::FRAMEBUFFER, self.program.0.fbo);

            let mut prev_vbo = 0i32;
            gl.GetIntegerv(ffi::ARRAY_BUFFER_BINDING, &mut prev_vbo);
            gl.BindBuffer(ffi::ARRAY_BUFFER, self.program.0.vbo);

            let program = &self.program.0.down;
            gl.UseProgram(program.program);
            gl.Uniform1i(program.uniform_tex, 0);
            gl.Uniform1f(program.uniform_offset, eff_offset);

            gl.EnableVertexAttribArray(program.attrib_vert as u32);
            gl.VertexAttribPointer(
                program.attrib_vert as u32,
                2,
                ffi::FLOAT,
                ffi::FALSE,
                0,
                std::ptr::null(),
            );

            let down_targets = &self.textures[1 - base_level..];
            let src = once(source).chain(down_targets);
            let dst = down_targets;
            for (src, dst) in zip(src, dst) {
                let dst_size = dst.size();
                let w = dst_size.w;
                let h = dst_size.h;
                gl.Viewport(0, 0, w, h);

                // During downsampling, half_pixel is half of the destination pixel.
                gl.Uniform2f(program.uniform_half_pixel, 0.5 / w as f32, 0.5 / h as f32);

                let src = src.tex_id();
                let dst = dst.tex_id();

                trace!("drawing down {src} to {dst}");
                gl.FramebufferTexture2D(
                    ffi::FRAMEBUFFER,
                    ffi::COLOR_ATTACHMENT0,
                    ffi::TEXTURE_2D,
                    dst,
                    0,
                );

                gl.BindTexture(ffi::TEXTURE_2D, src);
                gl.TexParameteri(ffi::TEXTURE_2D, ffi::TEXTURE_MIN_FILTER, ffi::LINEAR as i32);
                gl.TexParameteri(ffi::TEXTURE_2D, ffi::TEXTURE_MAG_FILTER, ffi::LINEAR as i32);
                gl.TexParameteri(
                    ffi::TEXTURE_2D,
                    ffi::TEXTURE_WRAP_S,
                    ffi::CLAMP_TO_EDGE as i32,
                );
                gl.TexParameteri(
                    ffi::TEXTURE_2D,
                    ffi::TEXTURE_WRAP_T,
                    ffi::CLAMP_TO_EDGE as i32,
                );

                gl.DrawArrays(ffi::TRIANGLES, 0, 6);
            }

            gl.DisableVertexAttribArray(program.attrib_vert as u32);

            // Up
            let program = &self.program.0.up;
            gl.UseProgram(program.program);
            gl.Uniform1i(program.uniform_tex, 0);
            gl.Uniform1f(program.uniform_offset, eff_offset);

            gl.EnableVertexAttribArray(program.attrib_vert as u32);
            gl.VertexAttribPointer(
                program.attrib_vert as u32,
                2,
                ffi::FLOAT,
                ffi::FALSE,
                0,
                std::ptr::null(),
            );

            let up_chain = &self.textures[output_idx..];
            let src = up_chain.iter().rev();
            let dst = up_chain.iter().rev().skip(1);
            for (src, dst) in zip(src, dst) {
                let dst_size = dst.size();
                let w = dst_size.w;
                let h = dst_size.h;
                gl.Viewport(0, 0, w, h);

                // During upsampling, half_pixel is half of the source pixel.
                let src_size = src.size();
                let src_w = src_size.w as f32;
                let src_h = src_size.h as f32;
                gl.Uniform2f(program.uniform_half_pixel, 0.5 / src_w, 0.5 / src_h);

                let src = src.tex_id();
                let dst = dst.tex_id();

                trace!("drawing up {src} to {dst}");
                gl.FramebufferTexture2D(
                    ffi::FRAMEBUFFER,
                    ffi::COLOR_ATTACHMENT0,
                    ffi::TEXTURE_2D,
                    dst,
                    0,
                );

                gl.BindTexture(ffi::TEXTURE_2D, src);
                gl.TexParameteri(ffi::TEXTURE_2D, ffi::TEXTURE_MIN_FILTER, ffi::LINEAR as i32);
                gl.TexParameteri(ffi::TEXTURE_2D, ffi::TEXTURE_MAG_FILTER, ffi::LINEAR as i32);
                gl.TexParameteri(
                    ffi::TEXTURE_2D,
                    ffi::TEXTURE_WRAP_S,
                    ffi::CLAMP_TO_EDGE as i32,
                );
                gl.TexParameteri(
                    ffi::TEXTURE_2D,
                    ffi::TEXTURE_WRAP_T,
                    ffi::CLAMP_TO_EDGE as i32,
                );

                gl.DrawArrays(ffi::TRIANGLES, 0, 6);
            }

            gl.DisableVertexAttribArray(program.attrib_vert as u32);
            gl.BindBuffer(ffi::ARRAY_BUFFER, prev_vbo as u32);

            gl.FramebufferTexture2D(
                ffi::FRAMEBUFFER,
                ffi::COLOR_ATTACHMENT0,
                ffi::TEXTURE_2D,
                0,
                0,
            );
            gl.BindFramebuffer(ffi::FRAMEBUFFER, 0);
        })?;

        Ok(self.textures[output_idx].clone())
    }
}

#[cfg(test)]
mod tests {
    use smithay::utils::Point;

    use super::*;

    #[test]
    fn effective_and_output_level_tiers() {
        let light = BlurOptions {
            passes: 2,
            offset: 1.5,
        };
        assert_eq!(light.effective(), (2, 1.5));
        assert_eq!(light.output_level(), 0);
        assert_eq!(light.base_level(), 0);

        let light3 = BlurOptions {
            passes: 3,
            offset: 1.2,
        };
        assert_eq!(light3.effective(), (3, 1.2));
        assert_eq!(light3.output_level(), 0);
        assert_eq!(light3.base_level(), 0);

        // passes=2, offset=4.0 expands to eff_passes=4 -> stops at mip 1 (half-res).
        let medium = BlurOptions {
            passes: 2,
            offset: 4.0,
        };
        let (eff_p, eff_o) = medium.effective();
        assert_eq!(eff_p, 4);
        assert!(eff_o <= 1.5 && eff_o > 0.9);
        assert_eq!(medium.output_level(), 1);
        assert_eq!(medium.base_level(), 1);

        // passes=3, offset=4.0 expands to eff_passes=5 -> stops at mip 1 (half-res).
        let med_heavy = BlurOptions {
            passes: 3,
            offset: 4.0,
        };
        assert_eq!(med_heavy.effective().0, 5);
        assert_eq!(med_heavy.output_level(), 1);
        assert_eq!(med_heavy.base_level(), 1);

        // passes=3, offset=8.0 expands to eff_passes=6 -> stops at mip 2 (quarter-res).
        let heavy = BlurOptions {
            passes: 3,
            offset: 8.0,
        };
        let (eff_p, eff_o) = heavy.effective();
        assert_eq!(eff_p, 6);
        assert!((eff_o - 0.992).abs() < 0.01);
        assert_eq!(heavy.output_level(), 2);
        assert_eq!(heavy.base_level(), 1);
    }

    #[test]
    fn pyramid_allocation_skips_level_0_for_heavy_blur() {
        let src = Size::<i32, Buffer>::from((1920, 1080));

        // Light blur allocates level 0..=3 (4 textures, starting with 1920x1080).
        let light = BlurOptions {
            passes: 3,
            offset: 1.5,
        };
        let sizes = pyramid_allocation_sizes(src, light);
        assert_eq!(
            sizes,
            vec![
                Size::from((1920, 1080)),
                Size::from((960, 540)),
                Size::from((480, 270)),
                Size::from((240, 135)),
            ]
        );

        // Heavy blur (eff_passes=6, output_level=2) skips level 0: allocates levels 1..=6.
        let heavy = BlurOptions {
            passes: 3,
            offset: 8.0,
        };
        let sizes = pyramid_allocation_sizes(src, heavy);
        assert_eq!(sizes.len(), 6);
        assert_eq!(sizes[0], Size::from((960, 540)));
        assert_eq!(sizes[1], Size::from((480, 270)));
        assert_eq!(sizes[heavy.output_level() - heavy.base_level()], mip_size(src, 2));
        assert_eq!(sizes[5], Size::from((30, 16)));
    }

    #[test]
    fn mip_size_clamps_to_at_least_1() {
        let tiny = Size::<i32, Buffer>::from((3, 1));
        assert_eq!(mip_size(tiny, 0), Size::from((3, 1)));
        assert_eq!(mip_size(tiny, 1), Size::from((1, 1)));
        assert_eq!(mip_size(tiny, 6), Size::from((1, 1)));
    }

    #[test]
    fn scale_buffer_rect_preserves_normalized_uv() {
        let from = Size::<i32, Buffer>::from((1280, 720));
        let to_half = Size::<i32, Buffer>::from((640, 360));
        let to_quarter = Size::<i32, Buffer>::from((320, 180));
        let rect = Rectangle::<f64, Buffer>::new(Point::from((128.0, 72.0)), Size::from((640.0, 360.0)));

        assert_eq!(scale_buffer_rect(rect, from, from), rect);

        let half = scale_buffer_rect(rect, from, to_half);
        assert!((half.loc.x / to_half.w as f64 - rect.loc.x / from.w as f64).abs() < 1e-12);
        assert!((half.loc.y / to_half.h as f64 - rect.loc.y / from.h as f64).abs() < 1e-12);
        assert!((half.size.w / to_half.w as f64 - rect.size.w / from.w as f64).abs() < 1e-12);
        assert!((half.size.h / to_half.h as f64 - rect.size.h / from.h as f64).abs() < 1e-12);

        let quarter = scale_buffer_rect(rect, from, to_quarter);
        assert!((quarter.loc.x / to_quarter.w as f64 - rect.loc.x / from.w as f64).abs() < 1e-12);
        assert!((quarter.loc.y / to_quarter.h as f64 - rect.loc.y / from.h as f64).abs() < 1e-12);
        assert!((quarter.size.w / to_quarter.w as f64 - rect.size.w / from.w as f64).abs() < 1e-12);
        assert!((quarter.size.h / to_quarter.h as f64 - rect.size.h / from.h as f64).abs() < 1e-12);

        // Odd dimensions also preserve exact normalized UV mapping.
        let odd_from = Size::<i32, Buffer>::from((1366, 768));
        let odd_to = mip_size(odd_from, 2);
        let odd_scaled = scale_buffer_rect(rect, odd_from, odd_to);
        assert!((odd_scaled.loc.x / odd_to.w as f64 - rect.loc.x / odd_from.w as f64).abs() < 1e-12);
        assert!((odd_scaled.size.w / odd_to.w as f64 - rect.size.w / odd_from.w as f64).abs() < 1e-12);
    }
}
