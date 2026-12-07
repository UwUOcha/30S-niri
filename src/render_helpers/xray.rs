use std::array;
use std::cell::RefCell;
use std::rc::Rc;

use glam::{Mat3, Vec2};
use niri_config::CornerRadius;
use smithay::backend::allocator::Fourcc;
use smithay::backend::renderer::element::{Element, Id, RenderElement};
use smithay::backend::renderer::gles::{
    GlesError, GlesFrame, GlesRenderer, GlesTexProgram, Uniform,
};
use smithay::backend::renderer::utils::{CommitCounter, OpaqueRegions};
use smithay::backend::renderer::{Color32F, Texture as _};
use smithay::utils::user_data::UserDataMap;
use smithay::utils::{Buffer, Logical, Physical, Point, Rectangle, Scale, Size, Transform};

use crate::backend::tty::{TtyFrame, TtyRenderer, TtyRendererError};
use crate::color::OutputColorState;
use crate::render_helpers::background_effect::{PostprocessParams, RenderParams};
use crate::render_helpers::blur::scale_buffer_rect;
use crate::render_helpers::clipped_surface::ClippedSurfaceRenderElement;
use crate::render_helpers::color_pipeline::LinearSceneKey;
use crate::render_helpers::effect_buffer::EffectBuffer;
use crate::render_helpers::renderer::AsGlesFrame as _;
use crate::render_helpers::shaders::{mat3_uniform, Shaders};
use crate::render_helpers::{RenderCtx, RenderTarget};
use crate::utils::region::TransformedRegion;

#[derive(Debug)]
pub struct Xray {
    // The buffers are per-render-target to avoid constant rerendering when screencasting.
    pub background: [Rc<RefCell<EffectBuffer>>; RenderTarget::COUNT],
    pub backdrop: [Rc<RefCell<EffectBuffer>>; RenderTarget::COUNT],
    pub backdrop_color: Color32F,
    pub workspaces: Vec<(Rectangle<f64, Logical>, Color32F)>,
}

/// Position for drawing xray background.
#[derive(Debug, Clone, Copy)]
pub struct XrayPos {
    /// Position of geometry relative to the backdrop in zoomed coordinates.
    ///
    /// Should be upscaled by `zoom` to get position in backdrop coordinates.
    pub pos_in_backdrop: Point<f64, Logical>,

    /// Zoom factor between backdrop coordinates and geometry.
    pub zoom: f64,
}

impl XrayPos {
    pub fn new(pos_in_backdrop: Point<f64, Logical>, zoom: f64) -> Self {
        Self {
            pos_in_backdrop: pos_in_backdrop.downscale(zoom),
            zoom,
        }
    }

    pub fn offset(mut self, offset: Point<f64, Logical>) -> Self {
        self.pos_in_backdrop += offset;
        self
    }
}

impl Default for XrayPos {
    fn default() -> Self {
        Self {
            pos_in_backdrop: Point::new(0., 0.),
            zoom: 1.,
        }
    }
}

#[derive(Debug)]
pub struct XrayElement {
    buffer: Rc<RefCell<EffectBuffer>>,
    id: Id,
    color_key: Option<LinearSceneKey>,
    geometry: Rectangle<f64, Logical>,
    clip_geo: Rectangle<f64, Logical>,
    clip_corner_radius: CornerRadius,
    src: Rectangle<f64, Buffer>,
    subregion: Option<TransformedRegion>,
    input_to_clip_geo: Mat3,
    clip_geo_size: Vec2,
    corner_radius: CornerRadius,
    scale: f32,
    blur: bool,
    postprocess: PostprocessParams,
    bg_color: Color32F,
    program: Option<GlesTexProgram>,
}

impl Xray {
    pub fn new() -> Self {
        Self {
            background: array::from_fn(|_| Rc::new(RefCell::new(EffectBuffer::new()))),
            backdrop: array::from_fn(|_| Rc::new(RefCell::new(EffectBuffer::new()))),
            backdrop_color: Color32F::TRANSPARENT,
            workspaces: Vec::new(),
        }
    }

    pub fn render(
        &self,
        ctx: RenderCtx<GlesRenderer>,
        params: RenderParams,
        xray_pos: XrayPos,
        blur: bool,
        postprocess: PostprocessParams,
        push: &mut dyn FnMut(XrayElement),
    ) {
        let program = Shaders::get(ctx.renderer).postprocess_and_clip.clone();

        let zoom = xray_pos.zoom;
        let pos_in_backdrop = xray_pos.pos_in_backdrop.upscale(zoom);

        let (clip_geo, corner_radius) = params
            .clip
            .unwrap_or((params.geometry, CornerRadius::default()));

        let clip_offset = clip_geo.loc - params.geometry.loc;
        let clip_pos_in_backdrop = pos_in_backdrop + clip_offset.upscale(zoom);

        let geo_in_backdrop = Rectangle::new(pos_in_backdrop, params.geometry.size.upscale(zoom));

        let mut backdrop = self.backdrop[ctx.target as usize].borrow_mut();
        let backdrop_geo = Rectangle::from_size(backdrop.logical_size());
        let intersection_with_backdrop = backdrop_geo.intersection(geo_in_backdrop);

        let mut skip_backdrop = intersection_with_backdrop.is_none();

        let color_key = LinearSceneKey::from_renderer(ctx.renderer);
        let mut background = self.background[ctx.target as usize].borrow_mut();
        let bg_has_elements = background.has_elements();
        let needs_background =
            bg_has_elements || self.workspaces.iter().any(|(_, c)| c.a() > 0.0);
        if needs_background {
            let prev = background.commit_for(&color_key);
            if background.prepare(ctx.renderer, blur) {
                if background.commit_for(&color_key) != prev {
                    trace!("background damaged");
                }

                let clip_geo_size = Vec2::new(clip_geo.size.w as f32, clip_geo.size.h as f32);
                let buf_size = background.logical_size();

                for (ws_geo, bg_color) in &self.workspaces {
                    if !bg_has_elements && bg_color.a() == 0.0 {
                        continue;
                    }

                    // If the background color is opaque, check if the workspace fully covers the
                    // element. In this case, we will skip the backdrop element since it's fully
                    // covered.
                    //
                    // FIXME: also implement some way to check if the background elements are fully
                    // covered in opaque regions, and not just the niri background color is opaque
                    let crop = if bg_color.is_opaque() && ws_geo.contains_rect(geo_in_backdrop) {
                        skip_backdrop = true;
                        // No need to intersect, we know it's fully covered.
                        Some(geo_in_backdrop)
                    } else {
                        ws_geo.intersection(geo_in_backdrop)
                    };

                    let Some(crop) = crop else {
                        continue;
                    };

                    // If crop contains the intersection with backdrop, then the workspace fully
                    // covers the backdrop, so we can skip the backdrop.
                    //
                    // This can happen when the overview is closed (so workspaces align left/right with
                    // the backdrop) and the window is peeking out off screen to the side. In this
                    // case, this off-screen part is on top of nothing, neither workspace nor backdrop,
                    // but since the window doesn't fully cover the workspace, the check above doesn't
                    // skip the backdrop.
                    if bg_color.is_opaque()
                        && intersection_with_backdrop
                            .is_some_and(|backdrop| crop.contains_rect(backdrop))
                    {
                        skip_backdrop = true;
                    }

                    // This can be different from zoom for surfaces that do not scale with
                    // workspaces, e.g. layer-shell top and overlay layer.
                    let ws_zoom = ws_geo.size / buf_size;

                    let src = Rectangle::new(crop.loc - ws_geo.loc, crop.size).downscale(ws_zoom);
                    let src = src.to_buffer(background.scale(), Transform::Normal, &buf_size);

                    let buf_size = Vec2::new(buf_size.w as f32, buf_size.h as f32);
                    let pos_against_buf = (clip_pos_in_backdrop - ws_geo.loc).downscale(ws_zoom);
                    let pos_against_buf =
                        Vec2::new(pos_against_buf.x as f32, pos_against_buf.y as f32);
                    let ws_zoom_vec = Vec2::new(ws_zoom.x as f32, ws_zoom.y as f32);
                    let input_to_clip_geo = Mat3::from_scale(ws_zoom_vec / zoom as f32)
                        * Mat3::from_scale(buf_size / clip_geo_size)
                        * Mat3::from_translation(-pos_against_buf / buf_size);

                    let mut geometry =
                        Rectangle::new(crop.loc - geo_in_backdrop.loc, crop.size).downscale(zoom);
                    geometry.loc += params.geometry.loc;

                    let elem = XrayElement {
                        buffer: self.background[ctx.target as usize].clone(),
                        id: background.id_for(&color_key),
                        color_key: color_key.clone(),
                        geometry,
                        clip_geo,
                        clip_corner_radius: corner_radius,
                        src,
                        subregion: params.subregion.clone(),
                        input_to_clip_geo,
                        clip_geo_size,
                        corner_radius,
                        scale: params.scale as f32,
                        blur,
                        postprocess,
                        bg_color: *bg_color,
                        program: program.clone(),
                    };
                    push(elem);
                }
            }
        }

        // If the backdrop is fully covered by opaque background, or has neither elements nor a
        // visible backdrop color, we can skip it.
        if skip_backdrop || (!backdrop.has_elements() && self.backdrop_color.a() == 0.0) {
            return;
        }

        let prev = backdrop.commit_for(&color_key);
        if backdrop.prepare(ctx.renderer, blur) {
            if backdrop.commit_for(&color_key) != prev {
                trace!("backdrop damaged");
            }

            let buf_size = backdrop.logical_size();
            let src = geo_in_backdrop.to_buffer(backdrop.scale(), Transform::Normal, &buf_size);

            let mut clip_geo_in_backdrop = Rectangle::new(clip_offset, clip_geo.size).upscale(zoom);
            clip_geo_in_backdrop.loc += geo_in_backdrop.loc;

            let clip_pos_in_backdrop = Vec2::new(
                clip_geo_in_backdrop.loc.x as f32,
                clip_geo_in_backdrop.loc.y as f32,
            );
            let clip_geo_size = Vec2::new(
                clip_geo_in_backdrop.size.w as f32,
                clip_geo_in_backdrop.size.h as f32,
            );

            let buf_size = Vec2::new(buf_size.w as f32, buf_size.h as f32);
            let input_to_clip_geo = Mat3::from_scale(buf_size / clip_geo_size)
                * Mat3::from_translation(-clip_pos_in_backdrop / buf_size);

            let elem = XrayElement {
                buffer: self.backdrop[ctx.target as usize].clone(),
                id: backdrop.id_for(&color_key),
                color_key,
                geometry: params.geometry,
                clip_geo,
                clip_corner_radius: corner_radius,
                src,
                subregion: params.subregion.clone(),
                input_to_clip_geo,
                clip_geo_size,
                corner_radius: corner_radius.scaled_by(zoom as f32),
                scale: params.scale as f32,
                blur,
                postprocess,
                bg_color: self.backdrop_color,
                program: program.clone(),
            };
            push(elem);
        }
    }
}

impl XrayElement {
    fn compute_uniforms(
        &self,
        output_color: Option<&OutputColorState>,
        linear_input: bool,
        linear_output: bool,
    ) -> [Uniform<'static>; 14] {
        let bg_color = match output_color {
            Some(out) => out.srgb_color_to_linear_scene(self.bg_color),
            None => self.bg_color,
        };
        let sdr_eotf = output_color.map_or(0.0f32, OutputColorState::sdr_eotf_shader_flag);
        [
            Uniform::new("niri_scale", self.scale),
            Uniform::new("geo_size", <[f32; 2]>::from(self.clip_geo_size)),
            Uniform::new("corner_radius", <[f32; 4]>::from(self.corner_radius)),
            mat3_uniform("input_to_geo", self.input_to_clip_geo),
            Uniform::new("noise", self.postprocess.noise),
            Uniform::new("saturation", self.postprocess.saturation),
            Uniform::new("brightness", self.postprocess.brightness),
            Uniform::new("contrast", self.postprocess.contrast),
            Uniform::new("vibrancy", self.postprocess.vibrancy),
            Uniform::new("vibrancy_darkness", self.postprocess.vibrancy_darkness),
            Uniform::new("niri_linear_input", if linear_input { 1.0f32 } else { 0.0 }),
            Uniform::new(
                "niri_linear_output",
                if linear_output { 1.0f32 } else { 0.0 },
            ),
            Uniform::new("niri_sdr_eotf", sdr_eotf),
            Uniform::new("bg_color", bg_color.components()),
        ]
    }
}

impl Element for XrayElement {
    fn id(&self) -> &Id {
        &self.id
    }

    fn current_commit(&self) -> CommitCounter {
        self.buffer.borrow().commit_for(&self.color_key)
    }

    fn src(&self) -> Rectangle<f64, Buffer> {
        self.src
    }

    fn geometry(&self, scale: Scale<f64>) -> Rectangle<i32, Physical> {
        self.geometry.to_physical_precise_round(scale)
    }

    fn opaque_regions(&self, scale: Scale<f64>) -> OpaqueRegions<i32, Physical> {
        compute_xray_opaque_regions(
            self.bg_color,
            self.program.is_some(),
            self.subregion.is_some(),
            self.geometry,
            self.clip_geo,
            self.clip_corner_radius,
            scale,
        )
    }
}

fn compute_xray_opaque_regions(
    bg_color: Color32F,
    has_program: bool,
    has_subregion: bool,
    geometry: Rectangle<f64, Logical>,
    clip_geo: Rectangle<f64, Logical>,
    clip_corner_radius: CornerRadius,
    scale: Scale<f64>,
) -> OpaqueRegions<i32, Physical> {
    if !bg_color.is_opaque() || !has_program || has_subregion {
        return OpaqueRegions::default();
    }

    let elem_geo = geometry.to_physical_precise_round(scale);
    let mut clip = clip_geo.to_physical_precise_round(scale);
    clip.loc -= elem_geo.loc;

    let Some(rect) = Rectangle::from_size(elem_geo.size).intersection(clip) else {
        return OpaqueRegions::default();
    };

    if clip_corner_radius == CornerRadius::default() {
        OpaqueRegions::from_slice(&[rect])
    } else {
        let corners = ClippedSurfaceRenderElement::<GlesRenderer>::rounded_corners(
            clip_geo,
            clip_corner_radius,
        );
        let corners = corners.into_iter().map(|rect| {
            let mut rect = rect.to_physical_precise_up(scale);
            rect.loc -= elem_geo.loc;
            rect
        });
        OpaqueRegions::from_slice(&Rectangle::subtract_rects_many([rect], corners))
    }
}

impl RenderElement<GlesRenderer> for XrayElement {
    fn draw(
        &self,
        frame: &mut GlesFrame<'_, '_>,
        src: Rectangle<f64, Buffer>,
        dst: Rectangle<i32, Physical>,
        damage: &[Rectangle<i32, Physical>],
        _opaque_regions: &[Rectangle<i32, Physical>],
        _cache: Option<&UserDataMap>,
    ) -> Result<(), GlesError> {
        let mut buffer = self.buffer.borrow_mut();
        let full_size = buffer.buffer_size();
        let texture = match buffer.render(frame, self.blur) {
            Ok(x) => x,
            Err(err) => {
                warn!("error rendering effect buffer: {err:?}");
                return Ok(());
            }
        };

        // FIXME: avoid reallocating a fresh Vec here somehow.
        let mut filtered_damage = Vec::new();
        let damage = if let Some(subregion) = &self.subregion {
            let src_to_geo = self.geometry.size / self.src.size;

            // Compute crop in geometry coordinates.
            let mut crop = src;
            crop.loc -= self.src.loc;
            crop = crop.upscale(src_to_geo);
            let mut crop = crop.to_logical(1., Transform::Normal, &Size::default());

            // Then convert to subregion coordinates.
            crop.loc += self.geometry.loc;

            subregion.filter_damage(crop, dst, damage, &mut filtered_damage);

            if filtered_damage.is_empty() {
                return Ok(());
            }
            &filtered_damage[..]
        } else {
            damage
        };

        let linear_input = texture.format() == Some(Fourcc::Abgr16161616f);
        let linear_output = frame.is_color_pipeline_active();
        let output_color = frame
            .color_context()
            .and_then(|c| c.downcast_ref::<OutputColorState>());
        let uniforms = self
            .program
            .is_some()
            .then(|| self.compute_uniforms(output_color, linear_input, linear_output));
        let uniforms = uniforms.as_ref().map_or(&[][..], |x| &x[..]);

        let draw_src = scale_buffer_rect(src, full_size, texture.size());
        frame.render_texture_from_to(
            &texture,
            draw_src,
            dst,
            damage,
            // FIXME: opaque regions need to be filtered like damage.
            &[],
            Transform::Normal,
            1.,
            self.program.as_ref(),
            uniforms,
        )
    }
}

impl<'render> RenderElement<TtyRenderer<'render>> for XrayElement {
    fn draw(
        &self,
        frame: &mut TtyFrame<'_, '_, '_>,
        src: Rectangle<f64, Buffer>,
        dst: Rectangle<i32, Physical>,
        damage: &[Rectangle<i32, Physical>],
        opaque_regions: &[Rectangle<i32, Physical>],
        cache: Option<&UserDataMap>,
    ) -> Result<(), TtyRendererError<'render>> {
        let gles_frame = frame.as_gles_frame();
        RenderElement::<GlesRenderer>::draw(
            &self,
            gles_frame,
            src,
            dst,
            damage,
            opaque_regions,
            cache,
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xray_opaque_regions_respect_bg_color_corners_and_subregion() {
        let geo = Rectangle::new(Point::from((10.0, 20.0)), Size::from((200.0, 100.0)));
        let scale = Scale::from(1.0);
        let opaque = Color32F::new(0.2, 0.2, 0.2, 1.0);
        let translucent = Color32F::new(0.2, 0.2, 0.2, 0.5);

        // Transparent/translucent bg_color or missing program or subregion -> empty opaque regions.
        assert!(compute_xray_opaque_regions(
            translucent,
            true,
            false,
            geo,
            geo,
            CornerRadius::default(),
            scale,
        )
        .is_empty());
        assert!(compute_xray_opaque_regions(
            opaque,
            false,
            false,
            geo,
            geo,
            CornerRadius::default(),
            scale,
        )
        .is_empty());
        assert!(compute_xray_opaque_regions(
            opaque,
            true,
            true,
            geo,
            geo,
            CornerRadius::default(),
            scale,
        )
        .is_empty());

        // Opaque bg_color with no corner radius -> full element rect.
        let full = compute_xray_opaque_regions(
            opaque,
            true,
            false,
            geo,
            geo,
            CornerRadius::default(),
            scale,
        );
        assert_eq!(
            full.iter().copied().collect::<Vec<_>>(),
            vec![Rectangle::from_size(Size::from((200, 100)))]
        );

        // Opaque bg_color with rounded corners -> corners subtracted, center opaque.
        let rounded = compute_xray_opaque_regions(
            opaque,
            true,
            false,
            geo,
            geo,
            CornerRadius::from(12.0),
            scale,
        );
        assert!(!rounded.is_empty());
        assert!(!rounded.iter().any(|r| r.contains(Point::from((0, 0)))));
        assert!(!rounded.iter().any(|r| r.contains(Point::from((199, 0)))));
        assert!(!rounded.iter().any(|r| r.contains(Point::from((0, 99)))));
        assert!(!rounded.iter().any(|r| r.contains(Point::from((199, 99)))));
        assert!(rounded.iter().any(|r| r.contains(Point::from((100, 50)))));
    }

    #[test]
    fn xray_reduced_res_and_full_res_blur_align_with_world_coords() {
        use smithay::backend::egl::native::EGLSurfacelessDisplay;
        use smithay::backend::egl::{EGLContext, EGLDisplay};
        use smithay::backend::renderer::damage::OutputDamageTracker;
        use smithay::backend::renderer::element::Kind;
        use smithay::backend::renderer::{Bind as _, ExportMem as _, Offscreen as _};

        use crate::render_helpers::blur::BlurOptions;
        use crate::render_helpers::shaders;
        use crate::render_helpers::solid_color::{SolidColorBuffer, SolidColorRenderElement};

        let mut renderer = unsafe {
            let Ok(display) = EGLDisplay::new(EGLSurfacelessDisplay) else {
                eprintln!("skipping GPU test: no headless EGL");
                return;
            };
            let Ok(context) = EGLContext::new(&display) else {
                eprintln!("skipping GPU test: no headless EGL context");
                return;
            };
            let Ok(mut renderer) = GlesRenderer::new(context) else {
                eprintln!("skipping GPU test: no GlesRenderer");
                return;
            };
            shaders::init(&mut renderer);
            renderer
        };

        let out_size = Size::<i32, Physical>::from((320, 240));
        let buf_size = Size::<i32, Buffer>::from((320, 240));
        let scale = Scale::from(1.0);
        let left_buf = SolidColorBuffer::new((160.0, 240.0), [1.0, 0.0, 0.0, 1.0]);
        let right_buf = SolidColorBuffer::new((160.0, 240.0), [0.0, 0.0, 1.0, 1.0]);

        for blur_opts in [
            BlurOptions {
                passes: 3,
                offset: 8.0, // eff_passes=6 -> quarter-res output_level=2
            },
            BlurOptions {
                passes: 2,
                offset: 1.5, // eff_passes=2 -> full-res output_level=0
            },
        ] {
            let mut xray = Xray::new();
            xray.backdrop_color = Color32F::new(0.0, 0.0, 0.0, 1.0);
            xray.workspaces = vec![(
                Rectangle::from_size(Size::from((320.0, 240.0))),
                Color32F::TRANSPARENT,
            )];

            for buf in [&xray.background[RenderTarget::Output as usize], &xray.backdrop[RenderTarget::Output as usize]] {
                let mut b = buf.borrow_mut();
                b.update_size(out_size, scale);
                b.update_blur_options(blur_opts);
            }
            // Keep xray.background empty (with transparent workspace bg_color) and put the
            // split wallpaper in xray.backdrop (matching place-within-backdrop true).
            xray.background[RenderTarget::Output as usize]
                .borrow_mut()
                .elements()
                .clear();
            {
                let mut bd = xray.backdrop[RenderTarget::Output as usize].borrow_mut();
                let elems = bd.elements();
                elems.clear();
                elems.push(
                    SolidColorRenderElement::from_buffer(
                        &left_buf,
                        (0.0, 0.0),
                        1.0,
                        Kind::Unspecified,
                    )
                    .into(),
                );
                elems.push(
                    SolidColorRenderElement::from_buffer(
                        &right_buf,
                        (160.0, 0.0),
                        1.0,
                        Kind::Unspecified,
                    )
                    .into(),
                );
            }

            let win = Rectangle::new(Point::from((80.0, 40.0)), Size::from((160.0, 160.0)));
            let mut elems = Vec::new();
            let ctx = RenderCtx {
                renderer: &mut renderer,
                target: RenderTarget::Output,
                xray: None,
            };
            xray.render(
                ctx,
                RenderParams {
                    geometry: win,
                    subregion: None,
                    clip: Some((win, CornerRadius::from(16.0))),
                    scale: 1.0,
                },
                XrayPos::new(win.loc, 1.0),
                true,
                PostprocessParams::default(),
                &mut |elem| elems.push(elem),
            );

            // Empty transparent background must be skipped, emitting only the backdrop element.
            assert_eq!(elems.len(), 1);
            let opaque = elems[0].opaque_regions(scale);
            assert!(!opaque.is_empty());
            assert!(!opaque.iter().any(|r| r.contains(Point::from((0, 0)))));
            assert!(opaque.iter().any(|r| r.contains(Point::from((80, 80)))));

            let mut target = renderer.create_buffer(Fourcc::Abgr8888, buf_size).unwrap();
            let mut tracker = OutputDamageTracker::new(out_size, scale, Transform::Normal);
            {
                let mut fb = renderer.bind(&mut target).unwrap();
                tracker
                    .render_output(&mut renderer, &mut fb, 0, &elems, Color32F::TRANSPARENT)
                    .unwrap();
            }
            let mapping = renderer
                .copy_texture(&target, Rectangle::from_size(buf_size), Fourcc::Abgr8888)
                .unwrap();
            let px = renderer.map_texture(&mapping).unwrap();

            let sample = |x: usize, y: usize| -> [u8; 4] {
                let i = (y * 320 + x) * 4;
                [px[i], px[i + 1], px[i + 2], px[i + 3]]
            };

            let left = sample(96, 120);
            let right = sample(224, 120);
            let center = sample(160, 120);
            let corner = sample(81, 41);

            assert!(
                left[0] > 160 && left[2] < 90 && left[3] == 255,
                "left side misaligned for {blur_opts:?}: {left:?}"
            );
            assert!(
                right[2] > 160 && right[0] < 90 && right[3] == 255,
                "right side misaligned for {blur_opts:?}: {right:?}"
            );
            assert!(
                center[0] > 60 && center[2] > 60 && center[3] == 255,
                "center seam not smoothly blurred for {blur_opts:?}: {center:?}"
            );
            assert_eq!(
                corner[3], 0,
                "rounded corner must be clipped for {blur_opts:?}: {corner:?}"
            );
        }
    }
}
