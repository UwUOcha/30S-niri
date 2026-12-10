use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::{Rc, Weak};
use std::sync::Once;

use glam::{Mat3, Vec2};
use niri_config::CornerRadius;
use smithay::backend::allocator::Fourcc;
use smithay::backend::renderer::element::{Element, Id, RenderElement};
use smithay::backend::renderer::gles::{
    ffi, Capability, GlesError, GlesFrame, GlesRenderer, GlesTexture, Uniform,
};
use smithay::backend::renderer::utils::CommitCounter;
use smithay::backend::renderer::{Frame as _, FrameContext, Offscreen, Texture as _};
use smithay::gpu_span_location;
use smithay::utils::user_data::UserDataMap;
use smithay::utils::{Buffer, Logical, Physical, Point, Rectangle, Scale, Size, Transform};

use crate::backend::tty::{TtyFrame, TtyRenderer, TtyRendererError};
use crate::color::OutputColorState;
use crate::render_helpers::background_effect::{PostprocessParams, RenderParams};
use crate::render_helpers::blur::{scale_buffer_rect, Blur, BlurOptions};
use crate::render_helpers::renderer::AsGlesFrame as _;
use crate::render_helpers::resources::Resources;
use crate::render_helpers::shaders::{mat3_uniform, Shaders};
use crate::render_helpers::RenderTarget;
use crate::utils::region::TransformedRegion;

#[derive(Debug)]
pub struct FramebufferEffect {
    id: Id,
    commit: CommitCounter,
    /// Backdrop captures for the blur halo, per namespace and render target.
    halos: RefCell<HashMap<(Option<usize>, RenderTarget), SharedHaloSlot>>,
}

type SharedHaloSlot = Rc<RefCell<BackdropHaloSlot>>;
type WeakHaloSlot = Weak<RefCell<BackdropHaloSlot>>;

/// Capture of the backdrop (everything below the windows) around a blurred element.
///
/// The blur kernel reads a margin of pixels outside the element. Taking those from the live
/// framebuffer pulls in neighboring windows and their focus rings, so the blurred edge changes
/// whenever focus or render order changes. Instead, a [`BackdropHaloElement`] placed right below
/// the windows captures the backdrop into this slot, and the blur element takes its halo from
/// here, keeping only its own interior from the live framebuffer.
#[derive(Debug)]
pub struct BackdropHaloSlot {
    id: Id,
    commit: CommitCounter,
    /// Extra padding on top of the blur margin, covering pyramid grid snapping.
    pad: i32,
    texture: Option<GlesTexture>,
    /// Captured rectangle in framebuffer coordinates.
    fb_rect: Rectangle<i32, Physical>,
    fb_size: Size<i32, Physical>,
    linear: bool,
    valid: bool,
    /// Render pass in which the matching backdrop capture element was last created.
    render_serial: u64,
}

impl BackdropHaloSlot {
    fn new() -> Self {
        Self {
            id: Id::new(),
            commit: CommitCounter::default(),
            pad: 0,
            texture: None,
            fb_rect: Rectangle::default(),
            fb_size: Size::default(),
            linear: false,
            valid: false,
            render_serial: 0,
        }
    }

    /// Returns the captured texture and its origin if it covers `rect` of a matching framebuffer.
    fn source_for(
        &self,
        rect: Rectangle<i32, Physical>,
        fb_size: Size<i32, Physical>,
        linear: bool,
    ) -> Option<(GlesTexture, Point<i32, Physical>)> {
        // Only trust the capture if its element is part of the current render pass, otherwise
        // the element is being rendered somewhere without a backdrop capture below it.
        let current = RENDER_SERIAL.get();
        if !self.valid
            || self.render_serial != current
            || self.fb_size != fb_size
            || self.linear != linear
        {
            return None;
        }
        if !self.fb_rect.contains_rect(rect) {
            return None;
        }
        Some((self.texture.clone()?, self.fb_rect.loc))
    }
}

thread_local! {
    /// Maps final render element ids of halo-blurred elements to their backdrop slots.
    static BACKDROP_HALOS: RefCell<HashMap<(Id, RenderTarget), WeakHaloSlot>> =
        RefCell::new(HashMap::new());

    /// Counter of render passes that place backdrop captures.
    static RENDER_SERIAL: Cell<u64> = const { Cell::new(0) };

    /// Nesting depth of [`without_backdrop_halo`].
    static HALO_SUPPRESSED: Cell<u32> = const { Cell::new(0) };
}

/// Renders effects created inside `f` with their halo taken from the live framebuffer.
///
/// For elements that always sit above the tiled windows (floating windows, pop-ups, the
/// interactively moved window): what is below them doesn't change with focus, and taking the
/// halo from the wallpaper would make their edges ignore the windows they cover.
pub fn without_backdrop_halo<T>(f: impl FnOnce() -> T) -> T {
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            HALO_SUPPRESSED.set(HALO_SUPPRESSED.get() - 1);
        }
    }

    HALO_SUPPRESSED.set(HALO_SUPPRESSED.get() + 1);
    let _guard = Guard;
    f()
}

/// Starts a render pass that places backdrop captures and drops registry entries whose
/// framebuffer effects are gone.
pub fn begin_backdrop_halos() {
    RENDER_SERIAL.set(RENDER_SERIAL.get().wrapping_add(1));
    BACKDROP_HALOS.with_borrow_mut(|map| map.retain(|_, slot| slot.strong_count() > 0));
}

/// Element that captures the backdrop around a blurred element's halo.
///
/// It must be rendered below all windows and above the wallpaper layers. It draws nothing.
#[derive(Debug)]
pub struct BackdropHaloElement {
    slot: Rc<RefCell<BackdropHaloSlot>>,
    id: Id,
    commit: CommitCounter,
    geometry: Rectangle<i32, Physical>,
}

impl BackdropHaloElement {
    /// Creates the backdrop capture for `elem` if it is a halo-blurred framebuffer effect.
    pub fn for_element(
        elem: &impl Element,
        target: RenderTarget,
        scale: Scale<f64>,
    ) -> Option<Self> {
        if !elem.is_framebuffer_effect() {
            return None;
        }
        let margin = elem.framebuffer_effect_margin(scale);
        if margin <= 0 {
            return None;
        }

        let slot = BACKDROP_HALOS.with_borrow(|map| {
            map.get(&(elem.id().clone(), target))
                .and_then(Weak::upgrade)
        })?;

        let (id, commit, pad) = {
            let mut slot = slot.borrow_mut();
            slot.render_serial = RENDER_SERIAL.get();
            (slot.id.clone(), slot.commit, margin + slot.pad)
        };

        let geo = elem.geometry(scale);
        let geometry = Rectangle::new(
            geo.loc - Point::from((pad, pad)),
            geo.size + Size::from((pad * 2, pad * 2)),
        );

        Some(Self {
            slot,
            id,
            commit,
            geometry,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BlitStrip {
    src_x0: i32,
    src_y0: i32,
    src_x1: i32,
    src_y1: i32,
    dst_x0: i32,
    dst_y0: i32,
    dst_x1: i32,
    dst_y1: i32,
}

/// Computes up to 4 non-overlapping border strips covering `cap` outside `inner`,
/// avoiding redundant interior blits that would immediately be overwritten from the live FB.
fn compute_halo_border_strips(
    cap: Rectangle<i32, Physical>,
    inner: Rectangle<i32, Physical>,
    origin: Point<i32, Physical>,
    blit_size: Size<i32, Buffer>,
    inner_dst: Rectangle<i32, Buffer>,
) -> ([Option<BlitStrip>; 4], usize) {
    let cap_x0 = cap.loc.x;
    let cap_y0 = cap.loc.y;
    let cap_x1 = cap_x0 + cap.size.w;
    let cap_y1 = cap_y0 + cap.size.h;

    let x0 = inner.loc.x.clamp(cap_x0, cap_x1);
    let y0 = inner.loc.y.clamp(cap_y0, cap_y1);
    let x1 = (inner.loc.x + inner.size.w).clamp(x0, cap_x1);
    let y1 = (inner.loc.y + inner.size.h).clamp(y0, cap_y1);

    let dx0 = inner_dst.loc.x.clamp(0, blit_size.w);
    let dy0 = inner_dst.loc.y.clamp(0, blit_size.h);
    let dx1 = (inner_dst.loc.x + inner_dst.size.w).clamp(dx0, blit_size.w);
    let dy1 = (inner_dst.loc.y + inner_dst.size.h).clamp(dy0, blit_size.h);

    let mut strips = [None; 4];
    let mut len = 0;

    // Top strip: full width above inner_dst.
    if dy0 > 0 && y0 > cap_y0 {
        strips[len] = Some(BlitStrip {
            src_x0: cap_x0 - origin.x,
            src_y0: cap_y0 - origin.y,
            src_x1: cap_x1 - origin.x,
            src_y1: y0 - origin.y,
            dst_x0: 0,
            dst_y0: 0,
            dst_x1: blit_size.w,
            dst_y1: dy0,
        });
        len += 1;
    }

    // Bottom strip: full width below inner_dst.
    if dy1 < blit_size.h && cap_y1 > y1 {
        strips[len] = Some(BlitStrip {
            src_x0: cap_x0 - origin.x,
            src_y0: y1 - origin.y,
            src_x1: cap_x1 - origin.x,
            src_y1: cap_y1 - origin.y,
            dst_x0: 0,
            dst_y0: dy1,
            dst_x1: blit_size.w,
            dst_y1: blit_size.h,
        });
        len += 1;
    }

    // Left strip: between top and bottom strips.
    if dx0 > 0 && x0 > cap_x0 && dy1 > dy0 && y1 > y0 {
        strips[len] = Some(BlitStrip {
            src_x0: cap_x0 - origin.x,
            src_y0: y0 - origin.y,
            src_x1: x0 - origin.x,
            src_y1: y1 - origin.y,
            dst_x0: 0,
            dst_y0: dy0,
            dst_x1: dx0,
            dst_y1: dy1,
        });
        len += 1;
    }

    // Right strip: between top and bottom strips.
    if dx1 < blit_size.w && cap_x1 > x1 && dy1 > dy0 && y1 > y0 {
        strips[len] = Some(BlitStrip {
            src_x0: x1 - origin.x,
            src_y0: y0 - origin.y,
            src_x1: cap_x1 - origin.x,
            src_y1: y1 - origin.y,
            dst_x0: dx1,
            dst_y0: dy0,
            dst_x1: blit_size.w,
            dst_y1: dy1,
        });
        len += 1;
    }

    (strips, len)
}

#[derive(Debug)]
pub struct FramebufferEffectElement {
    id: Id,
    commit: CommitCounter,
    geometry: Rectangle<f64, Logical>,
    clip_geo: Rectangle<f64, Logical>,
    corner_radius: CornerRadius,
    subregion: Option<TransformedRegion>,
    scale: f32,
    alpha: f32,
    blur_options: Option<BlurOptions>,
    postprocess: PostprocessParams,
    halo: Option<Rc<RefCell<BackdropHaloSlot>>>,
    camera: Option<crate::camera::Frame>,
}

#[derive(Debug)]
struct Inner {
    framebuffer: Option<GlesTexture>,
    blur: Option<Blur>,
    intermediate: Option<GlesTexture>,
    /// Sub-rectangle of `intermediate` (in buffer pixel coords) corresponding to `clamped_dst`,
    /// excluding any world-aligned blur halo margin.
    capture_src: Rectangle<f64, Buffer>,
    /// Reusable storage for subregion-filtered damage rects.
    subregion_damage: Vec<Rectangle<i32, Physical>>,
}

impl FramebufferEffect {
    pub fn new() -> Self {
        Self {
            id: Id::new(),
            commit: CommitCounter::default(),
            halos: RefCell::new(HashMap::new()),
        }
    }

    pub fn damage(&mut self) {
        self.commit.increment();
    }

    /// Renders the effect, taking the blur halo from the backdrop when rendered through
    /// `Niri::render()`, which places the matching [`BackdropHaloElement`].
    pub fn render_for_target(
        &self,
        target: RenderTarget,
        ns: Option<usize>,
        params: RenderParams,
        blur_options: Option<BlurOptions>,
        postprocess: PostprocessParams,
    ) -> FramebufferEffectElement {
        let mut elem = self.render(ns, params, blur_options, postprocess);

        let suppressed = HALO_SUPPRESSED.get() > 0;
        if let Some(opts) = blur_options.filter(|opts| opts.offset > 0.0 && !suppressed) {
            let slot = self
                .halos
                .borrow_mut()
                .entry((ns, target))
                .or_insert_with(|| Rc::new(RefCell::new(BackdropHaloSlot::new())))
                .clone();
            slot.borrow_mut().pad = 2 * opts.alignment_grid();

            BACKDROP_HALOS.with_borrow_mut(|map| {
                map.insert((elem.id.clone(), target), Rc::downgrade(&slot));
            });
            elem.halo = Some(slot);
        }

        elem
    }

    pub fn render(
        &self,
        ns: Option<usize>,
        params: RenderParams,
        blur_options: Option<BlurOptions>,
        postprocess: PostprocessParams,
    ) -> FramebufferEffectElement {
        let (clip_geo, corner_radius) = params
            .clip
            .unwrap_or((params.geometry, CornerRadius::default()));

        let mut id = self.id.clone();
        if let Some(ns) = ns {
            id = id.namespaced(ns);
        }

        FramebufferEffectElement {
            id,
            commit: self.commit,
            geometry: params.geometry,
            clip_geo,
            corner_radius,
            subregion: params.subregion,
            scale: params.scale as f32,
            alpha: 1.,
            blur_options,
            postprocess,
            halo: None,
            camera: None,
        }
    }

    /// Renders the framebuffer under `geometry` (full output, logical) through the cursor-follow
    /// zoom camera (`shaders/camera.frag`).
    pub fn render_camera(
        &mut self,
        geometry: Rectangle<f64, Logical>,
        scale: f64,
        camera: crate::camera::Frame,
    ) -> FramebufferEffectElement {
        self.commit.increment();
        FramebufferEffectElement {
            id: self.id.clone(),
            commit: self.commit,
            geometry,
            clip_geo: geometry,
            corner_radius: CornerRadius::default(),
            subregion: None,
            scale: scale as f32,
            alpha: 1.,
            blur_options: None,
            postprocess: PostprocessParams::default(),
            halo: None,
            camera: Some(camera),
        }
    }
}

impl FramebufferEffectElement {
    pub fn with_alpha(mut self, alpha: f32) -> Self {
        self.alpha = alpha;
        self
    }

    pub fn with_offset(mut self, offset: Point<f64, Logical>) -> Self {
        self.geometry.loc += offset;
        self.clip_geo.loc += offset;
        if let Some(subregion) = &mut self.subregion {
            subregion.offset += offset;
        }
        self
    }

    fn compute_uniforms(
        &self,
        crop: Rectangle<f64, Logical>,
        capture_src: Rectangle<f64, Buffer>,
        tex_size: Size<i32, Buffer>,
        transform: Transform,
        linear_input: bool,
        linear_output: bool,
        sdr_eotf: f32,
    ) -> [Uniform<'static>; 14] {
        let offset = crop.loc - (self.clip_geo.loc - self.geometry.loc);
        let offset = Vec2::new(offset.x as f32, offset.y as f32);
        let crop_size = Vec2::new(crop.size.w as f32, crop.size.h as f32);
        let clip_size = Vec2::new(self.clip_geo.size.w as f32, self.clip_geo.size.h as f32);

        // `v_coords` spans `capture_src / tex_size` inside the padded blur texture; map it back
        // to `[0, 1]` inside `capture_src` before reverting transform and mapping into `clip_geo`.
        let tex_size_vec = Vec2::new(tex_size.w.max(1) as f32, tex_size.h.max(1) as f32);
        let src_loc = Vec2::new(capture_src.loc.x as f32, capture_src.loc.y as f32);
        let src_size = Vec2::new(
            capture_src.size.w.max(1e-6) as f32,
            capture_src.size.h.max(1e-6) as f32,
        );
        let uv_to_src = Mat3::from_scale(tex_size_vec / src_size)
            * Mat3::from_translation(-src_loc / tex_size_vec);

        // After `uv_to_src`, coords are [0, 1] inside crop. We want [0, 1] inside clip_geo.
        let input_to_clip_geo =
            Mat3::from_scale(crop_size / clip_size) * Mat3::from_translation(offset / crop_size);

        // Revert the effect of the texture transform.
        let transform_mat = Mat3::from_translation(Vec2::new(0.5, 0.5))
            * transform.matrix()
            * Mat3::from_translation(Vec2::new(-0.5, -0.5));
        let input_to_clip_geo = input_to_clip_geo * transform_mat * uv_to_src;

        let clip_geo_size = (self.clip_geo.size.w as f32, self.clip_geo.size.h as f32);

        [
            Uniform::new("niri_scale", self.scale),
            Uniform::new("geo_size", clip_geo_size),
            Uniform::new("corner_radius", <[f32; 4]>::from(self.corner_radius)),
            mat3_uniform("input_to_geo", input_to_clip_geo),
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
            Uniform::new("bg_color", [0f32, 0., 0., 0.]),
        ]
    }
}

impl Element for FramebufferEffectElement {
    fn id(&self) -> &Id {
        &self.id
    }

    fn current_commit(&self) -> CommitCounter {
        self.commit
    }

    fn src(&self) -> Rectangle<f64, Buffer> {
        // We don't use src for drawing but we can use it to figure out how we were cropped.
        let size = self.geometry.size.to_buffer(1., Transform::Normal);
        Rectangle::from_size(size)
    }

    fn geometry(&self, scale: Scale<f64>) -> Rectangle<i32, Physical> {
        self.geometry.to_physical_precise_round(scale)
    }

    fn alpha(&self) -> f32 {
        self.alpha
    }

    fn is_framebuffer_effect(&self) -> bool {
        true
    }

    fn framebuffer_effect_margin(&self, scale: Scale<f64>) -> i32 {
        let Some(opts) = self.blur_options else {
            return 0;
        };
        if opts.offset <= 0.0 {
            return 0;
        }
        let ratio = if self.scale > 0.0 {
            (scale.x / f64::from(self.scale)).max(scale.y / f64::from(self.scale))
        } else {
            1.0
        };
        ((opts.halo_margin() as f64) * ratio).ceil() as i32
    }
}

impl RenderElement<GlesRenderer> for FramebufferEffectElement {
    fn capture_framebuffer(
        &self,
        frame: &mut GlesFrame<'_, '_>,
        src: Rectangle<f64, Buffer>,
        dst: Rectangle<i32, Physical>,
        cache: &UserDataMap,
    ) -> Result<(), GlesError> {
        let _span = tracy_client::span!("FramebufferEffectElement::capture_framebuffer");
        let location = gpu_span_location!("FramebufferEffectElement::capture_framebuffer");
        frame.with_gpu_span(location, |frame| {
            let output_rect = Rectangle::from_size(frame.output_size());
            let transform = frame.transformation();

            let supports_blit = frame.capabilities().contains(&Capability::Blit);
            let mut guard = frame.renderer();

            let inner = cache
                .get_or_insert::<RefCell<Inner>, _>(|| RefCell::new(Inner::new(guard.as_mut())));
            let mut inner = inner.borrow_mut();
            let inner = &mut *inner;

            inner.intermediate = None;

            if !supports_blit {
                static WARN: Once = Once::new();
                WARN.call_once(|| {
                    warn!("non-xray background effects disabled: renderer does not support framebuffer blitting");
                });
                return Ok(());
            }

            // We want clamp-to-edge behavior for out-of-bounds pixels. However, glBlitFramebuffer
            // seems to skip out-of-bounds pixels, even though my reading of the docs suggests
            // otherwise (we use GL_LINEAR filter). So, clamp dst to the framebuffer bounds
            // ourselves.
            let clamped_dst = match dst.intersection(output_rect) {
                Some(clamped) => clamped,
                None => return Ok(()),
            };
            let clamp_scale = clamped_dst.size.to_f64() / dst.size.to_f64();

            let fb_size = transform.transform_size(output_rect.size);
            let fb_dst = transform.transform_rect_in(clamped_dst, &output_rect.size);

            // Compute unzoomed physical size from our geometry and scale (see overview zoom
            // comments below: when zoomed out in overview, keep blurring at unzoomed size so the
            // blur visually scales down with the windows and avoids reallocating every frame).
            let unzoomed_size: Size<i32, Physical> = src
                .size
                .to_logical(1., Transform::Normal)
                .upscale(clamp_scale)
                .to_physical_precise_round(self.scale);
            let unzoomed_fb_size = transform.transform_size(unzoomed_size);
            let is_unzoomed = (fb_dst.size.w - unzoomed_fb_size.w).abs() <= 1
                && (fb_dst.size.h - unzoomed_fb_size.h).abs() <= 1;

            let (margin, grid) = match self.blur_options {
                Some(opts) if opts.offset > 0.0 => {
                    let base_margin = opts.halo_margin();
                    let zoom_x = fb_dst.size.w as f64 / unzoomed_fb_size.w.max(1) as f64;
                    let zoom_y = fb_dst.size.h as f64 / unzoomed_fb_size.h.max(1) as f64;
                    let zoom = zoom_x.min(zoom_y).clamp(0.1, 1.0);
                    let m = ((base_margin as f64) * zoom).ceil() as i32;
                    let g = if is_unzoomed {
                        opts.alignment_grid()
                    } else {
                        1
                    };
                    (m, g)
                }
                _ => (0, 1),
            };

            let (cap_x0, cap_y0, cap_x1, cap_y1, blit_w, blit_h, size, capture_src, blit_filter) =
                if is_unzoomed && margin > 0 {
                    // Expand around the window by the blur halo margin and snap origin & size
                    // to the coarsest pyramid grid (`grid = 2^eff_passes`) in output pixel space.
                    // This simultaneously:
                    // 1. Feeds real surrounding wallpaper/surfaces into the blur kernel at edges.
                    // 2. Phase-locks every downsample level to stationary monitor coordinates so
                    //    panning/moving windows produces zero shimmering/boiling on fine detail.
                    // 3. Keeps exact integer /2 divisions at every pyramid level.
                    let cap_x0 = (fb_dst.loc.x - margin).max(0).div_euclid(grid) * grid;
                    let cap_y0 = (fb_dst.loc.y - margin).max(0).div_euclid(grid) * grid;
                    let req_x1 = (fb_dst.loc.x + fb_dst.size.w + margin).min(fb_size.w);
                    let req_y1 = (fb_dst.loc.y + fb_dst.size.h + margin).min(fb_size.h);

                    // When fully on-screen, keep a phase-independent width/height so panning
                    // across `grid` boundaries doesn't reallocate textures every `grid` pixels.
                    let (cap_x1, cap_y1) = if clamped_dst == dst {
                        let stable_w =
                            ((fb_dst.size.w + 2 * margin + 2 * grid - 2) / grid) * grid;
                        let stable_h =
                            ((fb_dst.size.h + 2 * margin + 2 * grid - 2) / grid) * grid;
                        let x1 = if cap_x0 + stable_w <= fb_size.w {
                            (cap_x0 + stable_w).max(req_x1)
                        } else {
                            req_x1
                        };
                        let y1 = if cap_y0 + stable_h <= fb_size.h {
                            (cap_y0 + stable_h).max(req_y1)
                        } else {
                            req_y1
                        };
                        (x1, y1)
                    } else {
                        let x1 =
                            (cap_x0 + ((req_x1 - cap_x0 + grid - 1) / grid) * grid).min(fb_size.w);
                        let y1 =
                            (cap_y0 + ((req_y1 - cap_y0 + grid - 1) / grid) * grid).min(fb_size.h);
                        (x1, y1)
                    };

                    let blit_w = (cap_x1 - cap_x0).max(1);
                    let blit_h = (cap_y1 - cap_y0).max(1);
                    let tex_w = ((blit_w + grid - 1) / grid) * grid;
                    let tex_h = ((blit_h + grid - 1) / grid) * grid;
                    let size = Size::<i32, Buffer>::from((tex_w, tex_h));
                    let capture_src = Rectangle::new(
                        Point::from((
                            (fb_dst.loc.x - cap_x0) as f64,
                            (fb_dst.loc.y - cap_y0) as f64,
                        )),
                        Size::from((fb_dst.size.w as f64, fb_dst.size.h as f64)),
                    );
                    (
                        cap_x0,
                        cap_y0,
                        cap_x1,
                        cap_y1,
                        blit_w,
                        blit_h,
                        size,
                        capture_src,
                        ffi::NEAREST,
                    )
                } else {
                    let cap_x0 = (fb_dst.loc.x - margin).max(0);
                    let cap_y0 = (fb_dst.loc.y - margin).max(0);
                    let cap_x1 = (fb_dst.loc.x + fb_dst.size.w + margin).min(fb_size.w);
                    let cap_y1 = (fb_dst.loc.y + fb_dst.size.h + margin).min(fb_size.h);

                    let scale_x = unzoomed_fb_size.w.max(1) as f64 / fb_dst.size.w.max(1) as f64;
                    let scale_y = unzoomed_fb_size.h.max(1) as f64 / fb_dst.size.h.max(1) as f64;
                    let tex_w = (((cap_x1 - cap_x0).max(1) as f64 * scale_x).round() as i32).max(1);
                    let tex_h = (((cap_y1 - cap_y0).max(1) as f64 * scale_y).round() as i32).max(1);
                    let size = Size::<i32, Buffer>::from((tex_w, tex_h));
                    let capture_src = Rectangle::new(
                        Point::from((
                            (fb_dst.loc.x - cap_x0) as f64 * scale_x,
                            (fb_dst.loc.y - cap_y0) as f64 * scale_y,
                        )),
                        Size::from((
                            fb_dst.size.w as f64 * scale_x,
                            fb_dst.size.h as f64 * scale_y,
                        )),
                    );
                    (
                        cap_x0,
                        cap_y0,
                        cap_x1,
                        cap_y1,
                        tex_w,
                        tex_h,
                        size,
                        capture_src,
                        ffi::LINEAR,
                    )
                };

            inner.capture_src = capture_src;

            let linear = guard.as_mut().is_color_pipeline_active();
            let desired_format = if linear {
                Fourcc::Abgr16161616f
            } else {
                Fourcc::Abgr8888
            };

            // Take the halo outside the element from the backdrop capture when available, so
            // that neighboring windows don't bleed into the blurred edges.
            let cap_rect = Rectangle::<i32, Physical>::new(
                Point::from((cap_x0, cap_y0)),
                Size::from((cap_x1 - cap_x0, cap_y1 - cap_y0)),
            );
            let halo_src = self
                .halo
                .as_ref()
                .and_then(|slot| slot.borrow().source_for(cap_rect, fb_size, linear))
                .filter(|_| cap_rect != fb_dst);

            // Recreate framebuffer if needed.
            if inner
                .framebuffer
                .as_ref()
                .is_some_and(|fb| fb.size() != size || fb.format() != Some(desired_format))
            {
                inner.framebuffer = None;
            }
            let framebuffer = if let Some(fb) = &inner.framebuffer {
                fb
            } else {
                trace!("creating framebuffer texture sized {} × {}", size.w, size.h);
                let renderer = guard.as_mut();
                let texture = renderer
                    .create_buffer(desired_format, size)
                    .or_else(|_| renderer.create_buffer(Fourcc::Abgr8888, size))?;
                inner.framebuffer.insert(texture)
            };

            // Prepare blur textures.
            let mut blur = Option::zip(inner.blur.as_mut(), self.blur_options);
            if let Some((b, options)) = &mut blur {
                let renderer = guard.as_mut();
                if let Err(err) = b.prepare_textures(
                    |fourcc, size| renderer.create_buffer(fourcc, size),
                    framebuffer,
                    *options,
                ) {
                    warn!("error preparing blur textures: {err:?}");
                    blur = None;
                }
            }

            // We can't use renderer.with_context() as that will reset the GlesFrame binding that we
            // want to blit from.
            drop(guard);

            let (cached_fbo, cached_read_fbo) = Resources::get(frame)
                .map(|r| {
                    let r = r.borrow();
                    (r.blit_fbo, r.read_fbo)
                })
                .unwrap_or((0, 0));

            // Blit the framebuffer contents.
            frame.with_context(|gl| unsafe {
                #[cfg(debug_assertions)]
                while gl.GetError() != ffi::NO_ERROR {}

                let mut current_fbo = 0i32;
                gl.GetIntegerv(ffi::DRAW_FRAMEBUFFER_BINDING, &mut current_fbo as *mut _);

                // BlitFramebuffer is affected by the scissor test, we don't want that.
                gl.Disable(ffi::SCISSOR_TEST);

                let (fbo, temp_fbo) = if cached_fbo != 0 {
                    (cached_fbo, false)
                } else {
                    let mut fbo = 0;
                    gl.GenFramebuffers(1, &mut fbo as *mut _);
                    (fbo, true)
                };
                gl.BindFramebuffer(ffi::DRAW_FRAMEBUFFER, fbo);

                gl.FramebufferTexture2D(
                    ffi::DRAW_FRAMEBUFFER,
                    ffi::COLOR_ATTACHMENT0,
                    ffi::TEXTURE_2D,
                    framebuffer.tex_id(),
                    0,
                );

                let mut current_read_fbo = 0i32;
                gl.GetIntegerv(ffi::READ_FRAMEBUFFER_BINDING, &mut current_read_fbo as *mut _);

                // Source of the clamp-to-edge padding: the live framebuffer in capture
                // coordinates, or our own texture when it was composed from two sources.
                let (pad_fbo, pad_x0, pad_y0) = if let Some((halo_tex, origin)) = &halo_src {
                    // Map the element's interior rect into destination texture coordinates.
                    let sx = f64::from(blit_w) / f64::from((cap_x1 - cap_x0).max(1));
                    let sy = f64::from(blit_h) / f64::from((cap_y1 - cap_y0).max(1));
                    let map_x = |x: i32| (f64::from(x - cap_x0) * sx).round() as i32;
                    let map_y = |y: i32| (f64::from(y - cap_y0) * sy).round() as i32;
                    let (x0, y0) = (fb_dst.loc.x, fb_dst.loc.y);
                    let (x1, y1) = (x0 + fb_dst.size.w, y0 + fb_dst.size.h);
                    let (dx0, dy0, dx1, dy1) = (map_x(x0), map_y(y0), map_x(x1), map_y(y1));

                    let inner_dst = Rectangle::<i32, Buffer>::new(
                        Point::from((dx0, dy0)),
                        Size::from(((dx1 - dx0).max(0), (dy1 - dy0).max(0))),
                    );
                    let (strips, strip_count) = compute_halo_border_strips(
                        cap_rect,
                        fb_dst,
                        *origin,
                        Size::from((blit_w, blit_h)),
                        inner_dst,
                    );

                    // Blit only the halo border strips from the backdrop capture, skipping the
                    // interior that will immediately be filled from the live framebuffer.
                    if strip_count > 0 {
                        let (read_fbo, temp_read_fbo) = if cached_read_fbo != 0 {
                            (cached_read_fbo, false)
                        } else {
                            let mut fbo = 0;
                            gl.GenFramebuffers(1, &mut fbo as *mut _);
                            (fbo, true)
                        };
                        gl.BindFramebuffer(ffi::READ_FRAMEBUFFER, read_fbo);
                        gl.FramebufferTexture2D(
                            ffi::READ_FRAMEBUFFER,
                            ffi::COLOR_ATTACHMENT0,
                            ffi::TEXTURE_2D,
                            halo_tex.tex_id(),
                            0,
                        );
                        for strip in strips.into_iter().take(strip_count).flatten() {
                            gl.BlitFramebuffer(
                                strip.src_x0,
                                strip.src_y0,
                                strip.src_x1,
                                strip.src_y1,
                                strip.dst_x0,
                                strip.dst_y0,
                                strip.dst_x1,
                                strip.dst_y1,
                                ffi::COLOR_BUFFER_BIT,
                                blit_filter,
                            );
                        }
                        gl.FramebufferTexture2D(
                            ffi::READ_FRAMEBUFFER,
                            ffi::COLOR_ATTACHMENT0,
                            ffi::TEXTURE_2D,
                            0,
                            0,
                        );
                        gl.BindFramebuffer(ffi::READ_FRAMEBUFFER, current_read_fbo as u32);
                        if temp_read_fbo {
                            gl.DeleteFramebuffers(1, &read_fbo as *const _);
                        }
                    }

                    // The element's own area from the live framebuffer.
                    if dx1 > dx0 && dy1 > dy0 {
                        gl.BlitFramebuffer(
                            x0,
                            y0,
                            x1,
                            y1,
                            dx0,
                            dy0,
                            dx1,
                            dy1,
                            ffi::COLOR_BUFFER_BIT,
                            blit_filter,
                        );
                    }

                    (fbo, 0, 0)
                } else {
                    gl.BlitFramebuffer(
                        cap_x0,
                        cap_y0,
                        cap_x1,
                        cap_y1,
                        0,
                        0,
                        blit_w,
                        blit_h,
                        ffi::COLOR_BUFFER_BIT,
                        blit_filter,
                    );

                    (current_read_fbo as u32, cap_x0, cap_y0)
                };

                // When clamped against a monitor edge whose dimension isn't a multiple of `grid`,
                // replicate the 1-pixel border into the grid-aligned padding strip (equivalent to
                // hardware CLAMP_TO_EDGE while keeping every pyramid level exact power-of-two).
                // Source and destination rectangles never overlap, so reading from our own
                // texture is well-defined.
                if blit_w < size.w || blit_h < size.h {
                    gl.BindFramebuffer(ffi::READ_FRAMEBUFFER, pad_fbo);
                    let (x1, y1) = (pad_x0 + blit_w, pad_y0 + blit_h);
                    if blit_w < size.w {
                        gl.BlitFramebuffer(
                            x1 - 1,
                            pad_y0,
                            x1,
                            y1,
                            blit_w,
                            0,
                            size.w,
                            blit_h,
                            ffi::COLOR_BUFFER_BIT,
                            ffi::NEAREST,
                        );
                    }
                    if blit_h < size.h {
                        gl.BlitFramebuffer(
                            pad_x0,
                            y1 - 1,
                            x1,
                            y1,
                            0,
                            blit_h,
                            blit_w,
                            size.h,
                            ffi::COLOR_BUFFER_BIT,
                            ffi::NEAREST,
                        );
                    }
                    if blit_w < size.w && blit_h < size.h {
                        gl.BlitFramebuffer(
                            x1 - 1,
                            y1 - 1,
                            x1,
                            y1,
                            blit_w,
                            blit_h,
                            size.w,
                            size.h,
                            ffi::COLOR_BUFFER_BIT,
                            ffi::NEAREST,
                        );
                    }
                    gl.BindFramebuffer(ffi::READ_FRAMEBUFFER, current_read_fbo as u32);
                }

                // Detach texture so the cached FBO never retains a deleted texture, and restore
                // GlesFrame state.
                gl.FramebufferTexture2D(
                    ffi::DRAW_FRAMEBUFFER,
                    ffi::COLOR_ATTACHMENT0,
                    ffi::TEXTURE_2D,
                    0,
                    0,
                );
                gl.BindFramebuffer(ffi::DRAW_FRAMEBUFFER, current_fbo as u32);
                gl.Enable(ffi::SCISSOR_TEST);

                if temp_fbo {
                    gl.DeleteFramebuffers(1, &fbo as *const _);
                }

                #[cfg(debug_assertions)]
                if gl.GetError() != ffi::NO_ERROR {
                    return Err(GlesError::BlitError);
                }

                Ok::<(), GlesError>(())
            })??;

            // If blur is off, use the unblurred texture.
            if self.blur_options.is_none() {
                inner.intermediate = Some(framebuffer.clone());
                return Ok(());
            }

            if let Some((blur, options)) = blur {
                let full_size = framebuffer.size();
                let mut guard = frame.renderer();
                let renderer = guard.as_mut();
                match blur.render(renderer, framebuffer, options) {
                    Ok(blurred) => {
                        inner.capture_src =
                            scale_buffer_rect(capture_src, full_size, blurred.size());
                        inner.intermediate = Some(blurred);
                    }
                    Err(err) => {
                        warn!("error rendering blur: {err:?}");
                    }
                }
            }

            Ok(())
        })
    }

    fn draw(
        &self,
        frame: &mut GlesFrame<'_, '_>,
        src: Rectangle<f64, Buffer>,
        dst: Rectangle<i32, Physical>,
        damage: &[Rectangle<i32, Physical>],
        _opaque_regions: &[Rectangle<i32, Physical>],
        cache: Option<&UserDataMap>,
    ) -> Result<(), GlesError> {
        let Some(cache) = cache else {
            return Ok(());
        };
        let Some(inner) = cache.get::<RefCell<Inner>>() else {
            return Ok(());
        };
        let mut inner = inner.borrow_mut();
        let inner = &mut *inner;

        let Some(texture) = &inner.intermediate else {
            return Ok(());
        };

        // Clamp the same way as in capture_framebuffer().
        let output_rect = Rectangle::from_size(frame.output_size());
        let clamped_dst = match dst.intersection(output_rect) {
            Some(clamped) => clamped,
            None => return Ok(()),
        };
        let clamp_offset = clamped_dst.loc - dst.loc;

        // Filter damage by subregion, reusing the stored Vec to avoid allocation.
        let filtered = &mut inner.subregion_damage;
        filtered.clear();

        if let Some(subregion) = &self.subregion {
            // Convert to subregion coordinates.
            let mut crop = src.to_logical(1., Transform::Normal, &src.size);
            crop.loc += self.geometry.loc;
            subregion.filter_damage(crop, dst, damage, filtered);
        } else {
            filtered.extend(damage.iter());
        };

        // Adjust for clamped dst.
        if clamped_dst != dst {
            let r = Rectangle::new(clamp_offset, clamped_dst.size);
            filtered.retain_mut(|d| {
                if let Some(mut crop) = d.intersection(r) {
                    crop.loc -= clamp_offset;
                    *d = crop;
                    true
                } else {
                    false
                }
            });
        }

        if filtered.is_empty() {
            return Ok(());
        }
        let damage = &filtered[..];

        // Adjust src proportionally to the dst clamping.
        let src_loc = src.loc.to_logical(1., Transform::Normal, &src.size);
        let dst_to_src = src.size / dst.size.to_f64();
        let crop = Rectangle::new(
            src_loc + clamp_offset.to_f64().upscale(dst_to_src).to_logical(1.),
            clamped_dst.size.to_f64().upscale(dst_to_src).to_logical(1.),
        );

        if let Some(cam) = self.camera {
            let program = Shaders::get_from_frame(frame).camera.clone();
            let scale = f64::from(self.scale);
            let screen = [
                (self.geometry.size.w * scale) as f32,
                (self.geometry.size.h * scale) as f32,
            ];
            let tex_to_screen = Mat3::from_translation(Vec2::new(0.5, 0.5))
                * frame.transformation().matrix()
                * Mat3::from_translation(Vec2::new(-0.5, -0.5));
            let smear = (cam.smear.0 * scale, cam.smear.1 * scale);
            let along = smear.0.hypot(smear.1) * cam.zoom;
            let outward = cam.radial.abs() * f64::from(screen[0].max(screen[1])) * 0.5;
            let taps = (along.max(outward) / 3.).ceil().clamp(1., 13.);
            let taps = if taps < 2. { 1. } else { taps };
            let uniforms = [
                Uniform::new("g_screen", screen),
                mat3_uniform("g_tex_to_screen", tex_to_screen),
                mat3_uniform("g_screen_to_tex", tex_to_screen.inverse()),
                Uniform::new(
                    "g_view",
                    [
                        (cam.focus.x * scale) as f32,
                        (cam.focus.y * scale) as f32,
                        cam.zoom as f32,
                        taps as f32,
                    ],
                ),
                Uniform::new(
                    "g_smear",
                    [smear.0 as f32, smear.1 as f32, cam.radial as f32, 0.],
                ),
            ];
            return frame.render_texture_from_to(
                texture,
                Rectangle::from_size(texture.size().to_f64()),
                clamped_dst,
                damage,
                &[],
                frame.transformation().invert(),
                self.alpha,
                program.as_ref(),
                if program.is_some() {
                    &uniforms[..]
                } else {
                    &[]
                },
            );
        }

        let linear_input = texture.format() == Some(Fourcc::Abgr16161616f);
        let linear_output = frame.is_color_pipeline_active();
        let sdr_eotf = frame
            .color_context()
            .and_then(|c| c.downcast_ref::<OutputColorState>())
            .map_or(0.0f32, OutputColorState::sdr_eotf_shader_flag);
        let program = Shaders::get_from_frame(frame).postprocess_and_clip.clone();
        let capture_src = inner.capture_src;
        let uniforms = program.is_some().then(|| {
            self.compute_uniforms(
                crop,
                capture_src,
                texture.size(),
                frame.transformation(),
                linear_input,
                linear_output,
                sdr_eotf,
            )
        });
        let uniforms = uniforms.as_ref().map_or(&[][..], |x| &x[..]);

        frame.render_texture_from_to(
            texture,
            capture_src,
            clamped_dst,
            damage,
            &[],
            // The intermediate texture has the same transform as the frame.
            frame.transformation().invert(),
            self.alpha,
            program.as_ref(),
            uniforms,
        )
    }
}

impl<'render> RenderElement<TtyRenderer<'render>> for FramebufferEffectElement {
    fn capture_framebuffer(
        &self,
        frame: &mut TtyFrame<'_, '_, '_>,
        src: Rectangle<f64, Buffer>,
        dst: Rectangle<i32, Physical>,
        cache: &UserDataMap,
    ) -> Result<(), TtyRendererError<'render>> {
        let gles_frame = frame.as_gles_frame();
        RenderElement::<GlesRenderer>::capture_framebuffer(&self, gles_frame, src, dst, cache)?;
        Ok(())
    }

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

impl Element for BackdropHaloElement {
    fn id(&self) -> &Id {
        &self.id
    }

    fn current_commit(&self) -> CommitCounter {
        self.commit
    }

    fn src(&self) -> Rectangle<f64, Buffer> {
        Rectangle::from_size(Size::from((
            f64::from(self.geometry.size.w),
            f64::from(self.geometry.size.h),
        )))
    }

    fn geometry(&self, _scale: Scale<f64>) -> Rectangle<i32, Physical> {
        self.geometry
    }

    fn is_framebuffer_effect(&self) -> bool {
        true
    }
}

impl RenderElement<GlesRenderer> for BackdropHaloElement {
    fn capture_framebuffer(
        &self,
        frame: &mut GlesFrame<'_, '_>,
        _src: Rectangle<f64, Buffer>,
        dst: Rectangle<i32, Physical>,
        _cache: &UserDataMap,
    ) -> Result<(), GlesError> {
        let _span = tracy_client::span!("BackdropHaloElement::capture_framebuffer");

        let mut slot = self.slot.borrow_mut();
        slot.valid = false;

        if !frame.capabilities().contains(&Capability::Blit) {
            return Ok(());
        }

        let output_rect = Rectangle::from_size(frame.output_size());
        let Some(clamped) = dst.intersection(output_rect) else {
            return Ok(());
        };
        let transform = frame.transformation();
        let fb_size = transform.transform_size(output_rect.size);
        let fb_rect = transform.transform_rect_in(clamped, &output_rect.size);
        let size = Size::<i32, Buffer>::from((fb_rect.size.w, fb_rect.size.h));

        let mut guard = frame.renderer();
        let renderer = guard.as_mut();
        let linear = renderer.is_color_pipeline_active();
        let format = if linear {
            Fourcc::Abgr16161616f
        } else {
            Fourcc::Abgr8888
        };
        if slot
            .texture
            .as_ref()
            .is_some_and(|tex| tex.size() != size || tex.format() != Some(format))
        {
            slot.texture = None;
        }
        let texture = match &slot.texture {
            Some(tex) => tex.clone(),
            None => {
                let tex: GlesTexture = renderer
                    .create_buffer(format, size)
                    .or_else(|_| renderer.create_buffer(Fourcc::Abgr8888, size))?;
                slot.texture = Some(tex.clone());
                tex
            }
        };
        drop(guard);

        let cached_fbo = Resources::get(frame)
            .map(|r| r.borrow().blit_fbo)
            .unwrap_or(0);

        frame.with_context(|gl| unsafe {
            #[cfg(debug_assertions)]
            while gl.GetError() != ffi::NO_ERROR {}

            let mut current_fbo = 0i32;
            gl.GetIntegerv(ffi::DRAW_FRAMEBUFFER_BINDING, &mut current_fbo as *mut _);
            gl.Disable(ffi::SCISSOR_TEST);

            let (fbo, temp_fbo) = if cached_fbo != 0 {
                (cached_fbo, false)
            } else {
                let mut fbo = 0;
                gl.GenFramebuffers(1, &mut fbo as *mut _);
                (fbo, true)
            };
            gl.BindFramebuffer(ffi::DRAW_FRAMEBUFFER, fbo);
            gl.FramebufferTexture2D(
                ffi::DRAW_FRAMEBUFFER,
                ffi::COLOR_ATTACHMENT0,
                ffi::TEXTURE_2D,
                texture.tex_id(),
                0,
            );
            gl.BlitFramebuffer(
                fb_rect.loc.x,
                fb_rect.loc.y,
                fb_rect.loc.x + fb_rect.size.w,
                fb_rect.loc.y + fb_rect.size.h,
                0,
                0,
                fb_rect.size.w,
                fb_rect.size.h,
                ffi::COLOR_BUFFER_BIT,
                ffi::NEAREST,
            );

            gl.FramebufferTexture2D(
                ffi::DRAW_FRAMEBUFFER,
                ffi::COLOR_ATTACHMENT0,
                ffi::TEXTURE_2D,
                0,
                0,
            );
            gl.BindFramebuffer(ffi::DRAW_FRAMEBUFFER, current_fbo as u32);
            gl.Enable(ffi::SCISSOR_TEST);
            if temp_fbo {
                gl.DeleteFramebuffers(1, &fbo as *const _);
            }

            #[cfg(debug_assertions)]
            if gl.GetError() != ffi::NO_ERROR {
                return Err(GlesError::BlitError);
            }

            Ok::<(), GlesError>(())
        })??;

        slot.fb_rect = fb_rect;
        slot.fb_size = fb_size;
        slot.linear = linear;
        slot.valid = true;

        Ok(())
    }

    fn draw(
        &self,
        _frame: &mut GlesFrame<'_, '_>,
        _src: Rectangle<f64, Buffer>,
        _dst: Rectangle<i32, Physical>,
        _damage: &[Rectangle<i32, Physical>],
        _opaque_regions: &[Rectangle<i32, Physical>],
        _cache: Option<&UserDataMap>,
    ) -> Result<(), GlesError> {
        Ok(())
    }
}

impl<'render> RenderElement<TtyRenderer<'render>> for BackdropHaloElement {
    fn capture_framebuffer(
        &self,
        frame: &mut TtyFrame<'_, '_, '_>,
        src: Rectangle<f64, Buffer>,
        dst: Rectangle<i32, Physical>,
        cache: &UserDataMap,
    ) -> Result<(), TtyRendererError<'render>> {
        let gles_frame = frame.as_gles_frame();
        RenderElement::<GlesRenderer>::capture_framebuffer(&self, gles_frame, src, dst, cache)?;
        Ok(())
    }

    fn draw(
        &self,
        _frame: &mut TtyFrame<'_, '_, '_>,
        _src: Rectangle<f64, Buffer>,
        _dst: Rectangle<i32, Physical>,
        _damage: &[Rectangle<i32, Physical>],
        _opaque_regions: &[Rectangle<i32, Physical>],
        _cache: Option<&UserDataMap>,
    ) -> Result<(), TtyRendererError<'render>> {
        Ok(())
    }
}

impl Inner {
    fn new(renderer: &mut GlesRenderer) -> Self {
        Inner {
            framebuffer: None,
            blur: Blur::new(renderer),
            intermediate: None,
            capture_src: Rectangle::default(),
            subregion_damage: Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use smithay::backend::allocator::Fourcc;
    use smithay::backend::egl::native::EGLSurfacelessDisplay;
    use smithay::backend::egl::{EGLContext, EGLDisplay};
    use smithay::backend::renderer::damage::OutputDamageTracker;
    use smithay::backend::renderer::element::solid::{SolidColorBuffer, SolidColorRenderElement};
    use smithay::backend::renderer::element::texture::{TextureBuffer, TextureRenderElement};
    use smithay::backend::renderer::element::Kind;
    use smithay::backend::renderer::gles::{GlesRenderer, GlesTexture};
    use smithay::backend::renderer::{
        Bind as _, Color32F, ExportMem as _, ImportMem as _, Renderer as _,
    };
    use smithay::utils::{Logical, Physical, Point, Rectangle, Scale, Size, Transform};

    use super::*;
    use crate::color::{FinalizeShaderColorParams, OutputColorState, SdrEotf};
    use crate::render_helpers::color_pipeline::{
        finalize_color_uniforms, with_linear_color_pipeline,
    };
    use crate::render_helpers::{render_to_vec_tonemapped, shaders};

    fn create_headless_renderer() -> Option<GlesRenderer> {
        unsafe {
            let display = EGLDisplay::new(EGLSurfacelessDisplay).ok()?;
            let context = EGLContext::new(&display).ok()?;
            let mut renderer = GlesRenderer::new(context).ok()?;
            shaders::init(&mut renderer);
            Some(renderer)
        }
    }

    fn make_complex_scene_rgba(w: usize, h: usize) -> Vec<u8> {
        // High-contrast scene with thin bright vertical lines, stars, and a sharp warm ridge.
        let mut buf = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let mut r = 28u8;
                let mut g = 110u8;
                let mut b = 175u8;

                // Thin vertical bright flame trails (3-5px wide) around x = w/2
                let dx1 = (x as i32 - (w as i32 / 2 - 20)).abs();
                let dx2 = (x as i32 - (w as i32 / 2)).abs();
                let dx3 = (x as i32 - (w as i32 / 2 + 20)).abs();
                if dx1 <= 2 || dx2 <= 1 || dx3 <= 2 {
                    r = 255;
                    g = 220;
                    b = 140;
                } else if dx1 <= 6 || dx3 <= 6 {
                    r = 110;
                    g = 120;
                    b = 255;
                }

                // Warm jagged ridge in lower half
                let ridge_y = (h as f32 * 0.55)
                    + ((x as f32 * 0.08).sin() * 25.0)
                    + ((x as f32 * 0.37).cos() * 12.0);
                if (y as f32) > ridge_y && x > w / 3 && x < (w * 3) / 4 {
                    if (y as f32) - ridge_y < 10.0 {
                        r = 255;
                        g = 175;
                        b = 20;
                    } else {
                        r = 185;
                        g = 65;
                        b = 105;
                    }
                }

                // 2x2 bright stars
                if x % 47 < 2 && y % 37 < 2 {
                    r = 250;
                    g = 250;
                    b = 255;
                }

                let idx = (y * w + x) * 4;
                buf[idx] = r;
                buf[idx + 1] = g;
                buf[idx + 2] = b;
                buf[idx + 3] = 255;
            }
        }
        buf
    }

    fn render_blur_window_frame(
        renderer: &mut GlesRenderer,
        bg_tex: &GlesTexture,
        out_size: Size<i32, Physical>,
        win_rect: Rectangle<f64, Logical>,
        clip: Option<(Rectangle<f64, Logical>, CornerRadius)>,
        overlay_alpha: Option<f32>,
        blur_options: BlurOptions,
        postprocess: PostprocessParams,
        output_color: &OutputColorState,
        cache: &UserDataMap,
    ) -> Vec<u8> {
        let buf_size = out_size.to_logical(1).to_buffer(1, Transform::Normal);
        let full_rect = Rectangle::from_size(out_size);
        let scale = Scale::from(1.0);
        let fb_effect = FramebufferEffect::new();
        let params = RenderParams {
            geometry: win_rect,
            subregion: None,
            clip,
            scale: 1.0,
        };
        let elem = fb_effect.render(None, params, Some(blur_options), postprocess);
        let src = elem.src();
        let dst = elem.geometry(scale);

        let bg_buf =
            TextureBuffer::from_texture(renderer, bg_tex.clone(), 1, Transform::Normal, None);
        let bg_elem = TextureRenderElement::from_texture_buffer(
            Point::from((0.0, 0.0)),
            &bg_buf,
            None,
            None,
            None,
            Kind::Unspecified,
        );

        let mut out_tex: GlesTexture = renderer.create_buffer(Fourcc::Abgr8888, buf_size).unwrap();
        let mut scene_tex: GlesTexture = renderer
            .create_buffer(Fourcc::Abgr16161616f, buf_size)
            .unwrap();

        with_linear_color_pipeline(renderer, Arc::new(output_color.clone()), |renderer| {
            let mut scene_fb = renderer.bind(&mut scene_tex).unwrap();
            let mut frame = renderer
                .render(&mut scene_fb, out_size, Transform::Normal)
                .unwrap();
            frame.clear(Color32F::BLACK, &[full_rect]).unwrap();
            RenderElement::<GlesRenderer>::draw(
                &bg_elem,
                &mut frame,
                bg_elem.src(),
                bg_elem.geometry(scale),
                &[full_rect],
                &[],
                None,
            )
            .unwrap();
            RenderElement::<GlesRenderer>::capture_framebuffer(&elem, &mut frame, src, dst, cache)
                .unwrap();
            let mut dmg = full_rect.intersection(dst).unwrap();
            dmg.loc -= dst.loc;
            RenderElement::<GlesRenderer>::draw(
                &elem,
                &mut frame,
                src,
                dst,
                &[dmg],
                &[],
                Some(cache),
            )
            .unwrap();
            if let Some(a) = overlay_alpha {
                frame
                    .draw_solid(dst, &[dmg], Color32F::new(0.0, 0.0, 0.0, a))
                    .unwrap();
            }
            let _ = frame.finish().unwrap();
        });

        let fin_prog = Shaders::get(renderer).color_finalize.clone().unwrap();
        let fin_params = FinalizeShaderColorParams::from_output(output_color, 0);
        let fin_uniforms = finalize_color_uniforms(&fin_params);

        let mut out_fb = renderer.bind(&mut out_tex).unwrap();
        let mut frame = renderer
            .render(&mut out_fb, out_size, Transform::Normal)
            .unwrap();
        frame
            .render_texture_from_to(
                &scene_tex,
                Rectangle::from_size(buf_size.to_f64()),
                full_rect,
                &[full_rect],
                &[full_rect],
                Transform::Normal,
                1.0,
                Some(&fin_prog),
                &fin_uniforms,
            )
            .unwrap();
        let _ = frame.finish().unwrap();
        let mapping = renderer
            .copy_framebuffer(&out_fb, Rectangle::from_size(buf_size), Fourcc::Abgr8888)
            .unwrap();
        renderer.map_texture(&mapping).unwrap().to_vec()
    }

    #[test]
    fn blur_pan_across_grid_boundary_and_outside_halo_are_stable() {
        let Some(mut renderer) = create_headless_renderer() else {
            eprintln!("skipping GPU test: no headless EGL");
            return;
        };

        let (w, h) = (960usize, 480usize);
        let bg_rgba = make_complex_scene_rgba(w, h);
        let bg_tex = renderer
            .import_memory(
                &bg_rgba,
                Fourcc::Abgr8888,
                Size::from((w as i32, h as i32)),
                false,
            )
            .unwrap();
        let out_size = Size::<i32, Physical>::from((w as i32, h as i32));
        let blur_opts = BlurOptions {
            passes: 3,
            offset: 8.0,
        };
        let pp = PostprocessParams {
            noise: 0.0,
            saturation: 1.0,
            brightness: 0.85,
            contrast: 1.0,
            vibrancy: 0.25,
            vibrancy_darkness: 0.2,
        };
        let output_color = OutputColorState {
            linear_compositing: true,
            dithering: false,
            ..OutputColorState::new_sdr(SdrEotf::Gamma22, 8)
        };

        // 1. Pan across a full 72px range (crossing the 64px alignment_grid boundary!).
        let cache = UserDataMap::new();
        let mut frames: Vec<Vec<u8>> = Vec::new();
        for dx in (0..=72).step_by(3) {
            let win = Rectangle::new(
                Point::from((220.0 + dx as f64, 60.0)),
                Size::from((360.0, 360.0)),
            );
            frames.push(render_blur_window_frame(
                &mut renderer,
                &bg_tex,
                out_size,
                win,
                None,
                None,
                blur_opts,
                pp,
                &output_color,
                &cache,
            ));
        }

        // Common world-space region covered by every pan position [300..570, 90..390].
        let mut max_interior_diff = 0i32;
        for frame in &frames[1..] {
            for y in 90..390 {
                for x in 300..570 {
                    let i = (y * w + x) * 4;
                    for c in 0..3 {
                        max_interior_diff = max_interior_diff
                            .max((frame[i + c] as i32 - frames[0][i + c] as i32).abs());
                    }
                }
            }
        }
        assert!(
            max_interior_diff <= 2,
            "panning across 64px grid boundary must not shimmer (max_interior_diff={max_interior_diff}/255)"
        );

        // 2. Sweep window right edge across the bright center flame lines (x = 460..500).
        // World point (445, 220) is always inside the window and should smoothly include the
        // exterior bright flame before the window edge reaches x = 460, with zero abrupt jump.
        let mut edge_samples = Vec::new();
        for right_edge in (450..=510).step_by(2) {
            let win = Rectangle::new(
                Point::from((right_edge as f64 - 260.0, 60.0)),
                Size::from((260.0, 360.0)),
            );
            let px = render_blur_window_frame(
                &mut renderer,
                &bg_tex,
                out_size,
                win,
                None,
                None,
                blur_opts,
                pp,
                &output_color,
                &cache,
            );
            let i = (220 * w + 445) * 4;
            edge_samples.push([px[i], px[i + 1], px[i + 2]]);
        }
        let max_jump = edge_samples
            .windows(2)
            .map(|p| {
                (0..3)
                    .map(|c| (p[1][c] as i32 - p[0][c] as i32).abs())
                    .max()
                    .unwrap()
            })
            .max()
            .unwrap();
        assert!(
            max_jump <= 2,
            "edge sweep across bright feature outside window must stay smooth (max_2px_jump={max_jump}/255)"
        );
        // Verify exterior warm glow is already visible at x=445 when window ends at x=450
        // (plain blue sky alone has R ~ 28; flame halo pushes R noticeably higher).
        assert!(
            edge_samples[0][0] > 45,
            "exterior bright flame should bleed into window edge halo (got {:?})",
            edge_samples[0]
        );
    }

    #[test]
    fn blur_rounded_corners_clip_accurately_with_padded_halo() {
        let Some(mut renderer) = create_headless_renderer() else {
            eprintln!("skipping GPU test: no headless EGL");
            return;
        };

        // Pure red background with a pure blue center strip, blurred with corner_radius = 24.
        let (w, h) = (320usize, 240usize);
        let mut bg_rgba = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) * 4;
                if x > 110 && x < 210 && y > 70 && y < 170 {
                    bg_rgba[idx] = 20;
                    bg_rgba[idx + 1] = 200;
                    bg_rgba[idx + 2] = 250;
                } else {
                    bg_rgba[idx] = 220;
                    bg_rgba[idx + 1] = 30;
                    bg_rgba[idx + 2] = 30;
                }
                bg_rgba[idx + 3] = 255;
            }
        }
        let bg_tex = renderer
            .import_memory(
                &bg_rgba,
                Fourcc::Abgr8888,
                Size::from((w as i32, h as i32)),
                false,
            )
            .unwrap();

        let out_size = Size::<i32, Physical>::from((w as i32, h as i32));
        let win = Rectangle::new(Point::from((80.0, 50.0)), Size::from((160.0, 140.0)));
        let clip = Some((win, CornerRadius::from(24.0)));
        let blur_opts = BlurOptions {
            passes: 3,
            offset: 4.0,
        };
        let pp = PostprocessParams {
            brightness: 0.5,
            ..PostprocessParams::default()
        };
        let output_color = OutputColorState {
            linear_compositing: true,
            dithering: false,
            ..OutputColorState::new_sdr(SdrEotf::Gamma22, 8)
        };
        let cache = UserDataMap::new();
        let px = render_blur_window_frame(
            &mut renderer,
            &bg_tex,
            out_size,
            win,
            clip,
            None,
            blur_opts,
            pp,
            &output_color,
            &cache,
        );

        // Very corner pixels (81, 51), (238, 51), (81, 188), (238, 188) are outside radius=24
        // and must stay unblurred pure red background (~220, 30, 30), NOT dimmed by brightness=0.5.
        for (cx, cy) in [(81usize, 51usize), (238, 51), (81, 188), (238, 188)] {
            let i = (cy * w + cx) * 4;
            assert!(
                px[i] > 200 && px[i + 1] < 45,
                "rounded corner ({cx},{cy}) must be clipped to unblurred background, got {:?}",
                &px[i..i + 3]
            );
        }
        // Center pixel (160, 120) must be blurred and dimmed by brightness=0.5.
        let ci = (120 * w + 160) * 4;
        assert!(
            px[ci + 2] > 60 && px[ci + 2] < 160,
            "interior pixel must be blurred & postprocessed, got {:?}",
            &px[ci..ci + 3]
        );
    }

    #[test]
    fn linear_live_output_matches_sdr_capture_parity() {
        let Some(mut renderer) = create_headless_renderer() else {
            eprintln!("skipping GPU test: no headless EGL");
            return;
        };

        let (w, h) = (320usize, 240usize);
        let bg_rgba = make_complex_scene_rgba(w, h);
        let bg_tex = renderer
            .import_memory(
                &bg_rgba,
                Fourcc::Abgr8888,
                Size::from((w as i32, h as i32)),
                false,
            )
            .unwrap();
        let out_size = Size::<i32, Physical>::from((w as i32, h as i32));
        let win = Rectangle::new(Point::from((40.0, 30.0)), Size::from((240.0, 180.0)));
        let blur_opts = BlurOptions {
            passes: 3,
            offset: 8.0,
        };
        let pp = PostprocessParams {
            noise: 0.0,
            saturation: 1.0,
            brightness: 0.85,
            contrast: 1.0,
            vibrancy: 0.25,
            vibrancy_darkness: 0.2,
        };
        let output_color = OutputColorState {
            linear_compositing: true,
            dithering: false,
            ..OutputColorState::new_sdr(SdrEotf::Gamma22, 8)
        };

        // 1. Live linear FP16 output with a 50% black translucent glass window over blur.
        let cache = UserDataMap::new();
        let live_px = render_blur_window_frame(
            &mut renderer,
            &bg_tex,
            out_size,
            win,
            None,
            Some(0.5),
            blur_opts,
            pp,
            &output_color,
            &cache,
        );

        // 2. Screenshot path using `render_to_vec_tonemapped` with `Some(&output_color)`.
        smithay::backend::renderer::element::render_elements! {
            TestElem<=GlesRenderer>;
            Tex=TextureRenderElement<GlesTexture>,
            Blur=FramebufferEffectElement,
            Solid=SolidColorRenderElement,
        }
        let bg_buf =
            TextureBuffer::from_texture(&renderer, bg_tex.clone(), 1, Transform::Normal, None);
        let bg_elem = TextureRenderElement::from_texture_buffer(
            Point::from((0.0, 0.0)),
            &bg_buf,
            None,
            None,
            None,
            Kind::Unspecified,
        );
        let fb_effect = FramebufferEffect::new();
        let blur_elem = fb_effect.render(
            None,
            RenderParams {
                geometry: win,
                subregion: None,
                clip: None,
                scale: 1.0,
            },
            Some(blur_opts),
            pp,
        );
        let glass_buf = SolidColorBuffer::new((240, 180), Color32F::new(0.0, 0.0, 0.0, 0.5));
        let glass_elem = SolidColorRenderElement::from_buffer(
            &glass_buf,
            Point::from((40, 30)),
            1.0,
            1.0,
            Kind::Unspecified,
        );
        let elements = [
            TestElem::Tex(bg_elem),
            TestElem::Blur(blur_elem),
            TestElem::Solid(glass_elem),
        ];

        let capture_px = render_to_vec_tonemapped(
            &mut renderer,
            out_size,
            Scale::from(1.0),
            Transform::Normal,
            Fourcc::Abgr8888,
            elements.into_iter(),
            Some(&output_color),
        )
        .unwrap();

        let mut max_diff = 0i32;
        for (a, b) in live_px.chunks_exact(4).zip(capture_px.chunks_exact(4)) {
            for c in 0..3 {
                max_diff = max_diff.max((a[c] as i32 - b[c] as i32).abs());
            }
        }
        assert!(
            max_diff <= 1,
            "screenshot capture with linear_compositing must match live screen (max_diff={max_diff}/255)"
        );
    }

    #[test]
    fn damage_tracker_triggers_recapture_when_blur_halo_changes() {
        let mut tracker = OutputDamageTracker::new((800, 600), 1.0, Transform::Normal);
        smithay::backend::renderer::element::render_elements! {
            HaloElem<=GlesRenderer>;
            Blur=FramebufferEffectElement,
            Solid=SolidColorRenderElement,
        }

        let fb_effect = FramebufferEffect::new();
        let blur_elem = fb_effect.render(
            None,
            RenderParams {
                geometry: Rectangle::new(Point::from((300.0, 100.0)), Size::from((200.0, 200.0))),
                subregion: None,
                clip: None,
                scale: 1.0,
            },
            Some(BlurOptions {
                passes: 3,
                offset: 8.0,
            }),
            PostprocessParams::default(),
        );
        let blur_id = blur_elem.id().clone();

        // A solid element below the blur, sitting 30px outside the blur window's left edge
        // (well inside the 125px halo margin).
        let mut neighbor_buf = SolidColorBuffer::new((40, 100), Color32F::new(1.0, 0.5, 0.0, 1.0));

        // Frame 1: initial render (full damage).
        let elems1 = [
            HaloElem::Blur(fb_effect.render(
                None,
                RenderParams {
                    geometry: Rectangle::new(
                        Point::from((300.0, 100.0)),
                        Size::from((200.0, 200.0)),
                    ),
                    subregion: None,
                    clip: None,
                    scale: 1.0,
                },
                Some(BlurOptions {
                    passes: 3,
                    offset: 8.0,
                }),
                PostprocessParams::default(),
            )),
            HaloElem::Solid(SolidColorRenderElement::from_buffer(
                &neighbor_buf,
                Point::from((230, 150)),
                1.0,
                1.0,
                Kind::Unspecified,
            )),
        ];
        let _ = tracker.damage_output(0, &elems1).unwrap();

        // Frame 2: change color of the neighboring element outside the blurred window's bounds.
        neighbor_buf.set_color(Color32F::new(0.0, 0.8, 1.0, 1.0));
        let elems2 = [
            HaloElem::Blur(blur_elem),
            HaloElem::Solid(SolidColorRenderElement::from_buffer(
                &neighbor_buf,
                Point::from((230, 150)),
                1.0,
                1.0,
                Kind::Unspecified,
            )),
        ];
        let (_dmg, states) = tracker.damage_output(1, &elems2).unwrap();
        let state = states.element_render_state(blur_id).unwrap();
        assert!(
            state.needs_capture,
            "damage inside blur's exterior halo must trigger framebuffer re-capture"
        );
    }

    /// Renders a blurred window over a flat wallpaper with a bright neighbor drawn inside the
    /// blur halo, returning the left-edge pixel of the window. With `backdrop_halo`, the halo is
    /// captured below the neighbor, as `Niri::render()` does.
    fn blurred_edge_with_neighbor(
        renderer: &mut GlesRenderer,
        neighbor: bool,
        backdrop_halo: bool,
    ) -> [u8; 4] {
        let out_size = Size::<i32, Physical>::from((400, 200));
        let buf_size = out_size.to_logical(1).to_buffer(1, Transform::Normal);
        let full_rect = Rectangle::from_size(out_size);
        let scale = Scale::from(1.0);
        let win_rect = Rectangle::<f64, Logical>::new((150., 50.).into(), (100., 100.).into());
        let neighbor_rect = Rectangle::<i32, Physical>::new((128, 50).into(), (20, 100).into());

        let fb_effect = FramebufferEffect::new();
        let params = RenderParams {
            geometry: win_rect,
            subregion: None,
            clip: None,
            scale: 1.0,
        };
        let blur_options = BlurOptions {
            passes: 3,
            offset: 4.0,
        };
        let postprocess = PostprocessParams {
            noise: 0.,
            saturation: 1.,
            brightness: 1.,
            contrast: 1.,
            vibrancy: 0.,
            vibrancy_darkness: 0.,
        };

        begin_backdrop_halos();
        let elem = if backdrop_halo {
            fb_effect.render_for_target(
                RenderTarget::Output,
                None,
                params,
                Some(blur_options),
                postprocess,
            )
        } else {
            fb_effect.render(None, params, Some(blur_options), postprocess)
        };
        let halo = BackdropHaloElement::for_element(&elem, RenderTarget::Output, scale);
        assert_eq!(halo.is_some(), backdrop_halo);

        let mut out_tex: GlesTexture = renderer.create_buffer(Fourcc::Abgr8888, buf_size).unwrap();
        let mut out_fb = renderer.bind(&mut out_tex).unwrap();
        let mut frame = renderer
            .render(&mut out_fb, out_size, Transform::Normal)
            .unwrap();
        frame
            .clear(Color32F::new(0.1, 0.2, 0.4, 1.0), &[full_rect])
            .unwrap();

        if let Some(halo) = &halo {
            let cache = UserDataMap::new();
            RenderElement::<GlesRenderer>::capture_framebuffer(
                halo,
                &mut frame,
                halo.src(),
                halo.geometry(scale),
                &cache,
            )
            .unwrap();
        }
        if neighbor {
            frame
                .draw_solid(neighbor_rect, &[full_rect], Color32F::new(1., 1., 1., 1.))
                .unwrap();
        }

        let cache = UserDataMap::new();
        let src = elem.src();
        let dst = elem.geometry(scale);
        RenderElement::<GlesRenderer>::capture_framebuffer(&elem, &mut frame, src, dst, &cache)
            .unwrap();
        let dmg = Rectangle::from_size(dst.size);
        RenderElement::<GlesRenderer>::draw(&elem, &mut frame, src, dst, &[dmg], &[], Some(&cache))
            .unwrap();
        let _ = frame.finish().unwrap();

        let mapping = renderer
            .copy_framebuffer(&out_fb, Rectangle::from_size(buf_size), Fourcc::Abgr8888)
            .unwrap();
        let pixels = renderer.map_texture(&mapping).unwrap();
        let idx = (100 * out_size.w as usize + 151) * 4;
        [
            pixels[idx],
            pixels[idx + 1],
            pixels[idx + 2],
            pixels[idx + 3],
        ]
    }

    #[test]
    fn blur_halo_takes_only_backdrop_not_neighbors() {
        let Some(mut renderer) = create_headless_renderer() else {
            eprintln!("skipping GPU test: no headless EGL");
            return;
        };

        let clean = blurred_edge_with_neighbor(&mut renderer, false, true);
        let with_neighbor = blurred_edge_with_neighbor(&mut renderer, true, true);
        for c in 0..4 {
            assert!(
                clean[c].abs_diff(with_neighbor[c]) <= 1,
                "neighbor inside the halo leaked into the blur: {clean:?} vs {with_neighbor:?}"
            );
        }

        // Without the backdrop capture, the neighbor bleeds in, which is what the capture fixes.
        let fallback = blurred_edge_with_neighbor(&mut renderer, true, false);
        assert!(
            fallback[0] > clean[0].saturating_add(8),
            "expected the neighbor to bleed in without a backdrop capture: \
             {clean:?} vs {fallback:?}"
        );
    }

    #[test]
    fn floating_scope_keeps_live_halo() {
        let fb_effect = FramebufferEffect::new();
        let params = || RenderParams {
            geometry: Rectangle::new((10., 10.).into(), (100., 100.).into()),
            subregion: None,
            clip: None,
            scale: 1.0,
        };
        let blur = Some(BlurOptions {
            passes: 3,
            offset: 4.0,
        });
        let postprocess = PostprocessParams {
            noise: 0.,
            saturation: 1.,
            brightness: 1.,
            contrast: 1.,
            vibrancy: 0.,
            vibrancy_darkness: 0.,
        };
        let scale = Scale::from(1.0);

        begin_backdrop_halos();
        let floating = without_backdrop_halo(|| {
            fb_effect.render_for_target(RenderTarget::Output, Some(1), params(), blur, postprocess)
        });
        assert!(floating.halo.is_none());
        assert!(BackdropHaloElement::for_element(&floating, RenderTarget::Output, scale).is_none());

        let tiled =
            fb_effect.render_for_target(RenderTarget::Output, Some(2), params(), blur, postprocess);
        assert!(tiled.halo.is_some());
        assert!(BackdropHaloElement::for_element(&tiled, RenderTarget::Output, scale).is_some());
    }

    #[test]
    fn with_alpha_and_offset_blends_and_moves_blur() {
        let Some(mut renderer) = create_headless_renderer() else {
            eprintln!("skipping GPU test: no headless EGL");
            return;
        };

        let out_size = Size::<i32, Physical>::from((128, 128));
        let scale = Scale::from(1.0);
        let fb_effect = FramebufferEffect::new();
        let blur = Some(BlurOptions {
            passes: 2,
            offset: 4.0,
        });
        let postprocess = PostprocessParams::default();

        // Sharp split backdrop: left half red, right half blue.
        let mut bg = vec![0u8; (out_size.w * out_size.h * 4) as usize];
        for y in 0..out_size.h {
            for x in 0..out_size.w {
                let i = ((y * out_size.w + x) * 4) as usize;
                if x < 64 {
                    bg[i] = 255;
                } else {
                    bg[i + 2] = 255;
                }
                bg[i + 3] = 255;
            }
        }
        let bg_tex = renderer
            .import_memory(
                &bg,
                Fourcc::Abgr8888,
                (out_size.w, out_size.h).into(),
                false,
            )
            .unwrap();
        let bg_buf = TextureBuffer::from_texture(&renderer, bg_tex, 1, Transform::Normal, None);

        let make_elem = |alpha: f32| {
            let params = RenderParams {
                geometry: Rectangle::new((0., 0.).into(), (64., 64.).into()),
                subregion: None,
                clip: Some((
                    Rectangle::new((0., 0.).into(), (64., 64.).into()),
                    CornerRadius::default(),
                )),
                scale: 1.0,
            };
            without_backdrop_halo(|| {
                fb_effect
                    .render_for_target(RenderTarget::Output, None, params, blur, postprocess)
                    .with_offset(Point::from((32., 32.)))
                    .with_alpha(alpha)
            })
        };

        let render_at = |renderer: &mut GlesRenderer, alpha: f32| -> [u8; 4] {
            let mut target: GlesTexture = renderer
                .create_buffer(Fourcc::Abgr8888, (out_size.w, out_size.h).into())
                .unwrap();
            let mut damage_tracker = OutputDamageTracker::new(out_size, scale, Transform::Normal);
            let bg_elem = TextureRenderElement::from_texture_buffer(
                Point::from((0., 0.)),
                &bg_buf,
                None,
                None,
                None,
                Kind::Unspecified,
            );
            let blur_elem = make_elem(alpha);
            assert_eq!(blur_elem.alpha(), alpha);
            assert_eq!(
                blur_elem.geometry(scale),
                Rectangle::new((32, 32).into(), (64, 64).into())
            );

            smithay::render_elements! {
                TestElem<=GlesRenderer>;
                Blur=FramebufferEffectElement,
                Bg=TextureRenderElement<GlesTexture>,
            }
            let elements = [TestElem::Blur(blur_elem), TestElem::Bg(bg_elem)];
            {
                let mut fb = renderer.bind(&mut target).unwrap();
                damage_tracker
                    .render_output(renderer, &mut fb, 0, &elements, Color32F::TRANSPARENT)
                    .unwrap();
            }
            let mapping = renderer
                .copy_texture(
                    &target,
                    Rectangle::from_size((out_size.w, out_size.h).into()),
                    Fourcc::Abgr8888,
                )
                .unwrap();
            let pixels = renderer.map_texture(&mapping).unwrap();
            // Sample just right of the red/blue seam inside the offset blur rect (x=66, y=64).
            let idx = ((64 * out_size.w + 66) * 4) as usize;
            [
                pixels[idx],
                pixels[idx + 1],
                pixels[idx + 2],
                pixels[idx + 3],
            ]
        };

        let full = render_at(&mut renderer, 1.0);
        let half = render_at(&mut renderer, 0.5);
        // At x=66 (blue side), blurred red bleeds in; at alpha=0.5 it should be roughly half.
        assert!(full[0] > 40, "expected red bleed at full alpha: {full:?}");
        assert!(
            half[0] > 15 && half[0] < full[0].saturating_sub(10),
            "expected half-alpha blur to blend between sharp and blurred: full={full:?}, half={half:?}"
        );
    }

    #[test]
    fn halo_border_strips_partition_outer_ring_without_interior_overlap() {
        let cap = Rectangle::<i32, Physical>::new((100, 50).into(), (400, 300).into());
        let inner = Rectangle::<i32, Physical>::new((160, 100).into(), (260, 180).into());
        let origin = Point::<i32, Physical>::from((80, 40));
        let blit_size = Size::<i32, Buffer>::from((400, 300));
        let inner_dst = Rectangle::<i32, Buffer>::new((60, 50).into(), (260, 180).into());

        let (strips, len) = compute_halo_border_strips(cap, inner, origin, blit_size, inner_dst);
        assert_eq!(len, 4);

        // Verify strips + inner_dst cover every pixel of blit_size exactly once.
        let mut strip_area = 0i64;
        for strip in strips.into_iter().take(len).flatten() {
            let w = (strip.dst_x1 - strip.dst_x0) as i64;
            let h = (strip.dst_y1 - strip.dst_y0) as i64;
            assert!(w > 0 && h > 0);
            assert_eq!(strip.src_x1 - strip.src_x0, strip.dst_x1 - strip.dst_x0);
            assert_eq!(strip.src_y1 - strip.src_y0, strip.dst_y1 - strip.dst_y0);
            strip_area += w * h;

            // None of the strips may overlap inner_dst.
            let s_rect = Rectangle::<i32, Buffer>::from_extremities(
                (strip.dst_x0, strip.dst_y0),
                (strip.dst_x1, strip.dst_y1),
            );
            assert!(s_rect.intersection(inner_dst).is_none());
        }
        let inner_area = (inner_dst.size.w as i64) * (inner_dst.size.h as i64);
        assert_eq!(
            strip_area + inner_area,
            (blit_size.w as i64) * (blit_size.h as i64)
        );

        // Touching top-left edge -> only bottom and right strips emitted.
        let corner_inner = Rectangle::<i32, Physical>::new((100, 50).into(), (260, 180).into());
        let corner_dst = Rectangle::<i32, Buffer>::new((0, 0).into(), (260, 180).into());
        let (_, corner_len) =
            compute_halo_border_strips(cap, corner_inner, origin, blit_size, corner_dst);
        assert_eq!(corner_len, 2);

        // Interior covers entire capture -> 0 strips emitted.
        let full_dst = Rectangle::<i32, Buffer>::from_size(blit_size);
        let (_, zero_len) = compute_halo_border_strips(cap, cap, origin, blit_size, full_dst);
        assert_eq!(zero_len, 0);
    }

    #[test]
    fn blur_halo_works_with_cached_resources_read_fbo() {
        let Some(mut renderer) = create_headless_renderer() else {
            eprintln!("skipping GPU test: no headless EGL");
            return;
        };
        crate::render_helpers::resources::init(&mut renderer);

        let clean = blurred_edge_with_neighbor(&mut renderer, false, true);
        let with_neighbor = blurred_edge_with_neighbor(&mut renderer, true, true);
        for c in 0..4 {
            assert!(
                clean[c].abs_diff(with_neighbor[c]) <= 1,
                "cached read_fbo + border-strip halo leaked neighbor: {clean:?} vs {with_neighbor:?}"
            );
        }
    }
}
