use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};

use anyhow::Context as _;
use glam::Mat3;
use smithay::backend::allocator::dmabuf::Dmabuf;
use smithay::backend::allocator::{Buffer as AllocatorBuffer, Fourcc};
use smithay::backend::renderer::damage::{
    Error as OutputDamageTrackerError, OutputDamageTracker, RenderOutputResult,
};
use smithay::backend::renderer::element::scanout_color::PlaneColorTransform;
use smithay::backend::renderer::element::{RenderElement, RenderElementStates};
use smithay::backend::renderer::gles::{
    GlesFrame, GlesRenderer, GlesTarget, GlesTexProgram, GlesTexture, Uniform,
};
use smithay::backend::renderer::sync::SyncPoint;
use smithay::backend::renderer::{
    Bind as _, Color32F, ContextId, Frame as _, Offscreen as _, Renderer as _,
};
use smithay::reexports::wayland_protocols::wp::content_type::v1::server::wp_content_type_v1::Type as ContentType;
use smithay::utils::{Buffer, Physical, Rectangle, Scale, Size, Transform};
use smithay::wayland::compositor::SurfaceData;
use smithay::wayland::content_type::ContentTypeSurfaceCachedState;

use super::renderer::{AsGlesFrame as _, NiriRenderer};
use super::shaders::{mat3_uniform, Shaders};
use crate::backend::tty::TtyRenderer;
use crate::color::{
    FinalizeShaderColorParams, OutputColorState, SurfaceColorState, SurfaceShaderColorParams,
};

/// Slot stored in `GlesRenderer`'s `EGLContext` `user_data` while assembling elements for a
/// specific output so `push_elements_from_surface_tree` can accurately gate direct scanout
/// against that output's live HDR/SDR wire color space.
#[derive(Default)]
struct ScanoutColorPolicy(RefCell<Option<OutputColorState>>);

pub fn set_scanout_color_policy(
    renderer: &mut GlesRenderer,
    output_color: Option<OutputColorState>,
) {
    let slot = renderer
        .egl_context()
        .user_data()
        .get_or_insert(ScanoutColorPolicy::default);
    *slot.0.borrow_mut() = output_color;
}

pub fn with_scanout_color_policy<R>(
    renderer: &mut GlesRenderer,
    output_color: Option<OutputColorState>,
    f: impl FnOnce(&mut GlesRenderer) -> R,
) -> R {
    set_scanout_color_policy(renderer, output_color);
    let res = f(renderer);
    set_scanout_color_policy(renderer, None);
    res
}

/// Which surfaces the DRM compositor may move onto overlay planes.
///
/// Every overlay candidate costs atomic test commits each frame, which are slow on some drivers
/// (notably NVIDIA), and moving ordinary windows on and off planes saves little. So by default
/// only media surfaces are offered, like Windows' MPO does: those are the ones that update every
/// frame and save a full-screen-sized composition pass, and YCbCr video is converted by the
/// plane itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverlayPlanePolicy {
    /// Video (YCbCr buffers, `wp_content_type` video) and games (`wp_content_type` game).
    Media,
    /// Any surface smithay can put on a plane.
    AllSurfaces,
}

#[derive(Default)]
struct OverlayPlanePolicySlot(RefCell<Option<OverlayPlanePolicy>>);

/// Sets the overlay plane policy for the elements collected next on this renderer (`None` while
/// not rendering for a DRM output: element kinds are then left alone).
pub fn set_overlay_plane_policy(renderer: &mut GlesRenderer, policy: Option<OverlayPlanePolicy>) {
    let slot = renderer
        .egl_context()
        .user_data()
        .get_or_insert(OverlayPlanePolicySlot::default);
    *slot.0.borrow_mut() = policy;
}

/// Whether a surface may be offered for overlay planes under the active policy.
pub fn surface_allows_overlay_scanout(
    renderer: &GlesRenderer,
    states: &SurfaceData,
    surface_color: &SurfaceColorState,
) -> bool {
    let policy = renderer
        .egl_context()
        .user_data()
        .get::<OverlayPlanePolicySlot>()
        .and_then(|slot| *slot.0.borrow());
    match policy {
        None | Some(OverlayPlanePolicy::AllSurfaces) => true,
        Some(OverlayPlanePolicy::Media) => {
            if surface_color.yuv_buffer {
                return true;
            }
            let content_type = *states
                .cached_state
                .get::<ContentTypeSurfaceCachedState>()
                .current()
                .content_type();
            matches!(content_type, ContentType::Video | ContentType::Game)
        }
    }
}

/// The KMS plane color transform a surface needs on the output being collected for, when that
/// output runs in KMS color pipeline mode.
pub fn surface_plane_color_transform(
    renderer: &GlesRenderer,
    surface_color: Option<&SurfaceColorState>,
) -> Option<PlaneColorTransform> {
    let slot = renderer
        .egl_context()
        .user_data()
        .get::<ScanoutColorPolicy>()?;
    let output_color = slot.0.borrow();
    output_color
        .as_ref()?
        .plane_color_transform(surface_color)
        .filter(|t| !t.is_identity())
}

pub fn surface_allows_direct_scanout(
    renderer: &GlesRenderer,
    surface_color: Option<&SurfaceColorState>,
) -> bool {
    if let Some(slot) = renderer
        .egl_context()
        .user_data()
        .get::<ScanoutColorPolicy>()
    {
        if let Some(output_color) = slot.0.borrow().as_ref() {
            return output_color.surface_allows_direct_scanout(surface_color);
        }
    }
    surface_color.is_none_or(|c| !c.needs_color_pipeline())
}

pub fn surface_color_uniforms(params: &SurfaceShaderColorParams) -> Vec<Uniform<'static>> {
    vec![
        Uniform::new("cm_src_tf", params.src_tf as f32),
        Uniform::new("cm_src_tf_power", params.src_tf_power),
        Uniform::new("cm_alpha_mode", params.alpha_mode as f32),
        Uniform::new("cm_limited_range", params.limited_range as f32),
        mat3_uniform(
            "cm_gamut_matrix",
            Mat3::from_cols_array(&params.gamut_matrix),
        ),
        mat3_uniform(
            "cm_target_to_lms",
            Mat3::from_cols_array(&params.target_to_lms),
        ),
        mat3_uniform(
            "cm_lms_to_target",
            Mat3::from_cols_array(&params.lms_to_target),
        ),
        Uniform::new("cm_target_luma", params.target_luma_weights),
        Uniform::new("cm_src_luma", params.src_luma_weights),
        Uniform::new("cm_src_lum", params.src_luminance),
        Uniform::new("cm_dst_params", params.dst_params),
    ]
}

pub fn finalize_color_uniforms(params: &FinalizeShaderColorParams) -> Vec<Uniform<'static>> {
    vec![
        Uniform::new("fin_dst_tf", params.dst_tf as f32),
        Uniform::new("fin_scene_white_nits", params.scene_white_nits),
        Uniform::new("fin_dst_max_nits", params.dst_max_nits),
        Uniform::new("fin_dither_step", params.dither_step),
        Uniform::new("fin_white_balance", params.white_balance),
        Uniform::new("fin_frame_index", params.frame_index),
    ]
}

fn solid_color_to_linear_scene(color: Color32F, ctx: &dyn std::any::Any) -> Color32F {
    let Some(output_color) = ctx.downcast_ref::<OutputColorState>() else {
        return color;
    };
    output_color.srgb_color_to_linear_scene(color)
}

fn resolve_surface_tex_program(
    ctx: &dyn std::any::Any,
    surface_data: Option<&dyn std::any::Any>,
    renderer: &GlesRenderer,
) -> Option<(GlesTexProgram, Vec<Uniform<'static>>)> {
    let output_color = ctx.downcast_ref::<OutputColorState>()?;
    let shaders = renderer.egl_context().user_data().get::<Shaders>()?;
    let program = shaders.color_surface.clone()?;
    let surface_color = surface_data.and_then(|d| d.downcast_ref::<SurfaceColorState>());
    let params = SurfaceShaderColorParams::compute(surface_color, output_color);
    Some((program, surface_color_uniforms(&params)))
}

/// Activates linear FP16 color-managed compositing on `renderer`.
pub fn activate_linear_color_pipeline(
    renderer: &mut GlesRenderer,
    output_color: Arc<OutputColorState>,
) {
    let default_hook = renderer
        .egl_context()
        .user_data()
        .get::<Shaders>()
        .and_then(|s| s.color_surface.clone())
        .map(|prog| {
            let params = SurfaceShaderColorParams::compute(None, &output_color);
            (prog, surface_color_uniforms(&params))
        });

    renderer.set_color_pipeline(
        Some(output_color),
        Some(solid_color_to_linear_scene),
        default_hook,
        Some(resolve_surface_tex_program),
    );
}

/// Runs `f` with the renderer configured to composite all elements into a linear FP16 scene
/// targeting `output_color`. Guarantees cleanup even on error.
pub fn with_linear_color_pipeline<R>(
    renderer: &mut GlesRenderer,
    output_color: Arc<OutputColorState>,
    f: impl FnOnce(&mut GlesRenderer) -> R,
) -> R {
    activate_linear_color_pipeline(renderer, output_color);
    let res = f(renderer);
    renderer.clear_color_pipeline();
    res
}

/// Runs `f` with the linear FP16 color pipeline active when `color` is `Some`, guaranteeing
/// cleanup afterwards. When `color` is `None`, runs `f` directly with zero overhead.
pub fn with_optional_linear_color_pipeline<R>(
    renderer: &mut GlesRenderer,
    color: Option<&OutputColorState>,
    f: impl FnOnce(&mut GlesRenderer) -> R,
) -> R {
    if let Some(output_color) = color {
        with_linear_color_pipeline(renderer, Arc::new(output_color.clone()), f)
    } else {
        f(renderer)
    }
}

/// Compact key identifying the linear scene parameters; if any of these change, cached FP16
/// scene/offscreen/effect textures are invalidated so the frame re-renders cleanly.
#[derive(Debug, Clone, PartialEq)]
pub struct LinearSceneKey {
    hdr_active: bool,
    target_primaries: crate::color::Primaries,
    max_luminance_bits: u32,
    target_max_nits_bits: u32,
    min_luminance_bits: u32,
    sdr_max_luminance_bits: u32,
    sdr_min_luminance_bits: u32,
    sdr_eotf: crate::color::SdrEotf,
    sdr_saturation_bits: u32,
}

impl LinearSceneKey {
    pub fn from_output(out: &OutputColorState) -> Self {
        Self {
            hdr_active: out.hdr_active,
            target_primaries: out.target_primaries,
            max_luminance_bits: out.max_luminance.to_bits(),
            target_max_nits_bits: out.target_max_nits().to_bits(),
            min_luminance_bits: out.min_luminance.to_bits(),
            sdr_max_luminance_bits: out.sdr_max_luminance.to_bits(),
            sdr_min_luminance_bits: out.sdr_min_luminance.to_bits(),
            sdr_eotf: out.sdr_eotf,
            sdr_saturation_bits: out.sdr_saturation.to_bits(),
        }
    }

    pub fn from_renderer(renderer: &GlesRenderer) -> Option<Self> {
        renderer
            .color_context()
            .and_then(|c| c.downcast_ref::<OutputColorState>())
            .map(Self::from_output)
    }

    pub fn from_frame(frame: &GlesFrame<'_, '_>) -> Option<Self> {
        frame
            .color_context()
            .and_then(|c| c.downcast_ref::<OutputColorState>())
            .map(Self::from_output)
    }
}

static NEXT_CAPTURE_SCENE_ID: AtomicU64 = AtomicU64::new(1);

/// Per-capture-session identity paired with an `OutputDamageTracker` so the shared
/// `CaptureSceneCache` can retain an incremental FP16 scene texture across frames without ever
/// serving stale pixels when damage tracking resets or multiple capture consumers run concurrently.
#[derive(Debug)]
pub struct CaptureSceneTracker {
    id: u64,
    generation: u64,
    alive: Arc<()>,
}

impl Default for CaptureSceneTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl CaptureSceneTracker {
    pub fn new() -> Self {
        Self {
            id: NEXT_CAPTURE_SCENE_ID.fetch_add(1, Ordering::Relaxed),
            generation: 0,
            alive: Arc::new(()),
        }
    }

    /// Invalidates any cached FP16 scene contents for this tracker (forcing `age = 0` on the next
    /// capture while still allowing the underlying VRAM texture to be reused).
    pub fn invalidate(&mut self) {
        self.generation = self.generation.wrapping_add(1);
    }

    fn owner(&self) -> CaptureSceneOwner {
        CaptureSceneOwner {
            id: self.id,
            generation: self.generation,
            alive: Arc::downgrade(&self.alive),
        }
    }
}

#[derive(Debug, Clone)]
struct CaptureSceneOwner {
    id: u64,
    generation: u64,
    alive: Weak<()>,
}

impl CaptureSceneOwner {
    fn matches_identity(&self, other: &Self) -> bool {
        self.id == other.id
    }

    fn matches_generation(&self, other: &Self) -> bool {
        self.id == other.id && self.generation == other.generation
    }

    fn is_alive(&self) -> bool {
        self.alive.strong_count() > 0
    }
}

const MAX_CAPTURE_SCENE_SLOTS: usize = 4;

struct CaptureSceneSlot {
    owner: Option<CaptureSceneOwner>,
    texture: GlesTexture,
    context_id: ContextId<GlesTexture>,
    size: Size<i32, Buffer>,
    scale: Scale<f64>,
    transform: Transform,
    key: Option<LinearSceneKey>,
    has_valid_scene: bool,
}

#[derive(Default)]
struct CaptureSceneCache(RefCell<Vec<CaptureSceneSlot>>);

impl CaptureSceneCache {
    fn prune_dead(slots: &mut Vec<CaptureSceneSlot>) {
        // Release owned slots whose capture session ended; keep at most one unowned scratch slot
        // alive so repeated screenshots/pick-color calls stay warm without pinning old full-screen
        // screencast textures forever.
        let mut kept_scratch = false;
        slots.retain(|slot| {
            if let Some(owner) = &slot.owner {
                owner.is_alive()
            } else if !kept_scratch {
                kept_scratch = true;
                true
            } else {
                false
            }
        });
    }

    fn take_scratch(
        renderer: &mut GlesRenderer,
        buf_size: Size<i32, Buffer>,
    ) -> Result<CaptureSceneSlot, smithay::backend::renderer::gles::GlesError> {
        let gles_ctx_id = renderer.context_id();
        let existing = {
            let cache = renderer
                .egl_context()
                .user_data()
                .get_or_insert(CaptureSceneCache::default);
            let mut slots = cache.0.borrow_mut();
            Self::prune_dead(&mut slots);

            // Prefer an unowned scratch slot with matching size so active damage-tracked capture
            // sessions keep their incremental FP16 scene intact.
            if let Some(idx) = slots.iter().position(|s| {
                s.owner.is_none() && s.size == buf_size && s.context_id == gles_ctx_id
            }) {
                Some(slots.remove(idx))
            } else if let Some(idx) = slots.iter().position(|s| s.owner.is_none()) {
                // Drop mismatched unowned scratch before allocating a new one.
                slots.remove(idx);
                None
            } else {
                if slots.len() >= MAX_CAPTURE_SCENE_SLOTS {
                    slots.pop();
                }
                None
            }
        };

        if let Some(mut slot) = existing {
            slot.has_valid_scene = false;
            slot.key = None;
            return Ok(slot);
        }

        let texture = renderer.create_buffer(Fourcc::Abgr16161616f, buf_size)?;
        Ok(CaptureSceneSlot {
            owner: None,
            texture,
            context_id: gles_ctx_id,
            size: buf_size,
            scale: Scale::from(1.0),
            transform: Transform::Normal,
            key: None,
            has_valid_scene: false,
        })
    }

    fn take_for_owner(
        renderer: &mut GlesRenderer,
        owner: Option<&CaptureSceneOwner>,
        buf_size: Size<i32, Buffer>,
        scale: Scale<f64>,
        transform: Transform,
        key: &LinearSceneKey,
    ) -> Result<(CaptureSceneSlot, bool), smithay::backend::renderer::gles::GlesError> {
        let Some(owner) = owner else {
            return Self::take_scratch(renderer, buf_size).map(|slot| (slot, false));
        };

        let gles_ctx_id = renderer.context_id();
        let existing = {
            let cache = renderer
                .egl_context()
                .user_data()
                .get_or_insert(CaptureSceneCache::default);
            let mut slots = cache.0.borrow_mut();
            Self::prune_dead(&mut slots);

            if let Some(idx) = slots
                .iter()
                .position(|s| s.owner.as_ref().is_some_and(|o| o.matches_identity(owner)))
            {
                let slot = slots.remove(idx);
                if slot.size == buf_size && slot.context_id == gles_ctx_id {
                    Some(slot)
                } else {
                    None
                }
            } else if let Some(idx) = slots.iter().position(|s| {
                s.owner.is_none() && s.size == buf_size && s.context_id == gles_ctx_id
            }) {
                // Adopt an idle unowned scratch texture of the exact right size.
                Some(slots.remove(idx))
            } else {
                if slots.len() >= MAX_CAPTURE_SCENE_SLOTS {
                    slots.pop();
                }
                None
            }
        };

        if let Some(mut slot) = existing {
            let incremental_ok = slot.has_valid_scene
                && slot
                    .owner
                    .as_ref()
                    .is_some_and(|o| o.matches_generation(owner))
                && slot.scale == scale
                && slot.transform == transform
                && slot.key.as_ref() == Some(key);
            slot.owner = Some(owner.clone());
            if !incremental_ok {
                slot.has_valid_scene = false;
            }
            return Ok((slot, incremental_ok));
        }

        let texture = renderer.create_buffer(Fourcc::Abgr16161616f, buf_size)?;
        Ok((
            CaptureSceneSlot {
                owner: Some(owner.clone()),
                texture,
                context_id: gles_ctx_id,
                size: buf_size,
                scale,
                transform,
                key: None,
                has_valid_scene: false,
            },
            false,
        ))
    }

    fn put_back(renderer: &GlesRenderer, slot: CaptureSceneSlot) {
        let cache = renderer
            .egl_context()
            .user_data()
            .get_or_insert(CaptureSceneCache::default);
        let mut slots = cache.0.borrow_mut();
        Self::prune_dead(&mut slots);
        while slots.len() >= MAX_CAPTURE_SCENE_SLOTS {
            slots.pop();
        }
        slots.insert(0, slot);
    }
}

/// Persistent linear FP16 (`GL_RGBA16F` / `Fourcc::Abgr16161616f`) scene buffer for an output,
/// paired with a damage history ring buffer so double/triple-buffered DRM swapchains finalize
/// only damaged rectangles while the scene itself renders incrementally (`age = 1`).
#[derive(Debug, Default)]
pub struct LinearSceneBuffer {
    texture: Option<GlesTexture>,
    context_id: Option<ContextId<GlesTexture>>,
    size: Size<i32, Buffer>,
    last_key: Option<LinearSceneKey>,
    last_finalize: Option<FinalizeShaderColorParams>,
    /// Per-frame damage rects (in output-transformed physical space) from the most recent frames.
    damage_history: VecDeque<Vec<Rectangle<i32, Physical>>>,
    /// Set after a persistent failure (missing color programs, FP16 allocation refused).
    /// Survives `clear()`; a new buffer is created when the device is re-added.
    unavailable: bool,
}

const MAX_DAMAGE_HISTORY: usize = 4;

impl LinearSceneBuffer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether the linear pipeline failed persistently on this output and must not be used.
    pub fn is_unavailable(&self) -> bool {
        self.unavailable
    }

    /// Marks the linear pipeline as persistently unusable on this output (e.g. the color programs
    /// are missing while the scene is scanned out without this buffer).
    pub fn mark_unavailable(&mut self) {
        self.clear();
        self.unavailable = true;
    }

    /// Drops the FP16 scene buffer (e.g. when returning to the zero-overhead SDR fast path).
    pub fn clear(&mut self) {
        self.texture = None;
        self.context_id = None;
        self.size = Size::default();
        self.last_key = None;
        self.last_finalize = None;
        self.damage_history.clear();
    }

    /// Renders `elements` into the persistent linear FP16 scene buffer and runs the Output
    /// Finalize pass (PQ / SDR OETF + TPDF dithering + OLED black guard) into `dmabuf`.
    pub fn render_and_finalize<'d, R, E>(
        &mut self,
        renderer: &mut R,
        damage_tracker: &'d mut OutputDamageTracker,
        dmabuf: &mut Dmabuf,
        swapchain_age: usize,
        elements: &[E],
        clear_color: Color32F,
        output_color: &OutputColorState,
        frame_index: u32,
        on_render: &mut impl FnMut(&mut R),
    ) -> Result<RenderOutputResult<'d>, OutputDamageTrackerError<R::Error>>
    where
        R: FinalizeDmabufRenderer + smithay::backend::renderer::Bind<GlesTexture>,
        E: RenderElement<R>,
    {
        let _span = tracy_client::span!("LinearSceneBuffer::render_and_finalize");

        let finalize_program = renderer
            .as_gles_renderer()
            .egl_context()
            .user_data()
            .get::<Shaders>()
            .filter(|shaders| shaders.has_color_pipeline())
            .and_then(|s| s.color_finalize.clone());
        let Some(finalize_program) = finalize_program else {
            self.clear();
            self.unavailable = true;
            return Err(OutputDamageTrackerError::Rendering(
                smithay::backend::renderer::gles::GlesError::ProgramLinkError.into(),
            ));
        };

        let buf_size = dmabuf.size();
        let (mode_size, _scale, raw_transform) = damage_tracker
            .mode()
            .try_into()
            .map_err(OutputDamageTrackerError::OutputNoMode)?;
        let output_transform = raw_transform.invert();
        let key = LinearSceneKey::from_output(output_color);
        let gles_ctx_id = renderer.as_gles_renderer().context_id();

        let needs_recreate = self.texture.is_none()
            || self.size != buf_size
            || self.context_id.as_ref() != Some(&gles_ctx_id);
        let key_changed = self.last_key.as_ref() != Some(&key);

        if needs_recreate {
            match renderer
                .as_gles_renderer()
                .create_buffer(Fourcc::Abgr16161616f, buf_size)
            {
                Ok(tex) => {
                    self.texture = Some(tex);
                    self.context_id = Some(gles_ctx_id);
                    self.size = buf_size;
                    self.damage_history.clear();
                }
                Err(err) => {
                    self.clear();
                    // Never submit unencoded RGB under HDR connector metadata. The output
                    // keeps its previous frame; the backend stops using (and offering HDR on)
                    // this pipeline so it does not stay frozen.
                    warn!("FP16 scene allocation failed, disabling linear compositing: {err:?}");
                    self.unavailable = true;
                    return Err(OutputDamageTrackerError::Rendering(err.into()));
                }
            }
        }

        let scene_age = if needs_recreate || key_changed {
            self.damage_history.clear();
            self.last_key = Some(key);
            0
        } else {
            1
        };

        let full_output_rect = Rectangle::from_size(output_transform.transform_size(mode_size));
        let fin_params = FinalizeShaderColorParams::from_output(output_color, frame_index);
        let finalize_changed = self.last_finalize != Some(fin_params);
        let scene_tex = self.texture.as_mut().unwrap();
        let output_color_arc = Arc::new(output_color.clone());

        // Pass 1: Composite all elements into the linear FP16 scene buffer.
        activate_linear_color_pipeline(renderer.as_gles_renderer(), output_color_arc);
        let render_res = {
            match renderer.bind(scene_tex) {
                Ok(mut scene_fb) => super::on_render::render_output(
                    damage_tracker,
                    renderer,
                    &mut scene_fb,
                    scene_age,
                    elements,
                    clear_color,
                    finalize_changed.then_some(full_output_rect),
                    on_render,
                ),
                Err(err) => Err(OutputDamageTrackerError::Rendering(err)),
            }
        };
        renderer.as_gles_renderer().clear_color_pipeline();
        let mut render_res = match render_res {
            Ok(res) => res,
            Err(err) => {
                self.clear();
                return Err(err);
            }
        };

        let Some(frame_damage) = render_res.damage.as_ref() else {
            // No scene changes — DrmCompositor will skip the flip and reuse the previous frame.
            return Ok(render_res);
        };

        // Record this frame's damage in our ring buffer.
        let frame_damage_vec = frame_damage.to_vec();
        self.damage_history.push_front(frame_damage_vec);
        self.damage_history.truncate(MAX_DAMAGE_HISTORY);

        // Compute the swapchain-buffer damage needed for Output Finalize:
        // - If the swapchain slot has never been written or is older than our history (or if the
        //   scene was just recreated / color mode switched), finalize the entire output.
        // - Otherwise union the damage from the last `swapchain_age` frames.
        let finalize_damage_output_space: Vec<Rectangle<i32, Physical>> =
            if scene_age == 0 || swapchain_age == 0 || swapchain_age > self.damage_history.len() {
                vec![full_output_rect]
            } else {
                self.damage_history
                    .iter()
                    .take(swapchain_age)
                    .flatten()
                    .copied()
                    .collect()
            };

        // Transform damage rectangles into untransformed framebuffer pixel coordinates matching
        // `scene_tex` and `dmabuf`.
        let physical_buf_size: Size<i32, Physical> = Size::from((buf_size.w, buf_size.h));
        let full_buf_rect = Rectangle::from_size(physical_buf_size);
        let finalize_damage: Vec<Rectangle<i32, Physical>> = finalize_damage_output_space
            .into_iter()
            .filter_map(|rect| {
                let r = output_transform.transform_rect_in(rect, &full_output_rect.size);
                r.intersection(full_buf_rect)
            })
            .collect();

        if finalize_damage.is_empty() {
            return Ok(render_res);
        }

        // Pass 2: Output Finalize — encode linear FP16 scene -> PQ / SDR + TPDF IGN dithering.
        let fin_uniforms = finalize_color_uniforms(&fin_params);

        // The finalize parameters alone can change without damage to the scene pass.
        on_render(renderer);
        let finalize_sync = renderer
            .render_finalize_pass(
                self.texture.as_ref().unwrap(),
                dmabuf,
                &finalize_program,
                &fin_uniforms,
                &finalize_damage,
            )
            .map_err(|err| {
                self.clear();
                OutputDamageTrackerError::Rendering(err)
            })?;

        self.last_finalize = Some(fin_params);
        render_res.sync = finalize_sync;
        Ok(render_res)
    }
}

/// Renderer helper for executing the Output Finalize pass into a target `Dmabuf` (supports both
/// single-GPU `GlesRenderer` and multi-GPU `TtyRenderer` without HRTB lifetime limitations).
pub trait FinalizeDmabufRenderer: NiriRenderer {
    fn render_finalize_pass(
        &mut self,
        scene_tex: &GlesTexture,
        dmabuf: &mut Dmabuf,
        program: &GlesTexProgram,
        uniforms: &[Uniform<'_>],
        damage: &[Rectangle<i32, Physical>],
    ) -> Result<SyncPoint, Self::Error>;
}

impl FinalizeDmabufRenderer for GlesRenderer {
    fn render_finalize_pass(
        &mut self,
        scene_tex: &GlesTexture,
        dmabuf: &mut Dmabuf,
        program: &GlesTexProgram,
        uniforms: &[Uniform<'_>],
        damage: &[Rectangle<i32, Physical>],
    ) -> Result<SyncPoint, Self::Error> {
        let _span = tracy_client::span!("color_finalize_pass");
        let buf_size = dmabuf.size();
        let phys_size = Size::<i32, Physical>::from((buf_size.w, buf_size.h));
        let src = Rectangle::from_size(buf_size.to_f64());
        let dst = Rectangle::from_size(phys_size);

        let mut out_fb = self.bind(dmabuf)?;
        let mut frame = self.render(&mut out_fb, phys_size, Transform::Normal)?;
        // Pass `opaque_regions = &[dst]` so GL blending is disabled during the overwrite pass.
        frame.as_gles_frame().render_texture_from_to(
            scene_tex,
            src,
            dst,
            damage,
            &[dst],
            Transform::Normal,
            1.0,
            Some(program),
            uniforms,
        )?;
        frame.finish()
    }
}

impl FinalizeDmabufRenderer for TtyRenderer<'_> {
    fn render_finalize_pass(
        &mut self,
        scene_tex: &GlesTexture,
        dmabuf: &mut Dmabuf,
        program: &GlesTexProgram,
        uniforms: &[Uniform<'_>],
        damage: &[Rectangle<i32, Physical>],
    ) -> Result<SyncPoint, Self::Error> {
        let _span = tracy_client::span!("color_finalize_pass");
        let buf_size = dmabuf.size();
        let phys_size = Size::<i32, Physical>::from((buf_size.w, buf_size.h));
        let src = Rectangle::from_size(buf_size.to_f64());
        let dst = Rectangle::from_size(phys_size);

        let mut out_fb = self.bind(dmabuf)?;
        let mut frame = self.render(&mut out_fb, phys_size, Transform::Normal)?;
        // Pass `opaque_regions = &[dst]` so GL blending is disabled during the overwrite pass.
        frame
            .as_gles_frame()
            .render_texture_from_to(
                scene_tex,
                src,
                dst,
                damage,
                &[dst],
                Transform::Normal,
                1.0,
                Some(program),
                uniforms,
            )
            .map_err(Self::Error::from)?;
        frame.finish()
    }
}

/// Renders elements through a reusable linear FP16 scratch texture and finalizes them into a
/// `GlesTarget` matching `capture_output` (used by screenshots, `pick-color`, and screen
/// transitions whenever HDR, `linear-compositing`, or WCG surfaces are active so captures match
/// the live screen and BT.2390 tone-map HDR surfaces cleanly to SDR).
pub fn render_elements_tonemapped_to_sdr(
    renderer: &mut GlesRenderer,
    target: &mut GlesTarget<'_>,
    size: Size<i32, Physical>,
    scale: smithay::utils::Scale<f64>,
    transform: Transform,
    elements: impl Iterator<Item = impl RenderElement<GlesRenderer>>,
    capture_output: &OutputColorState,
) -> anyhow::Result<SyncPoint> {
    let _span = tracy_client::span!("render_elements_tonemapped_to_sdr");

    let finalize_program = renderer
        .egl_context()
        .user_data()
        .get::<Shaders>()
        .and_then(|s| s.color_finalize.clone());
    let Some(finalize_program) = finalize_program else {
        return super::render_elements(renderer, target, size, scale, transform, elements)
            .context("error rendering elements");
    };

    let buf_size = size.to_logical(1).to_buffer(1, Transform::Normal);
    let mut slot = match CaptureSceneCache::take_scratch(renderer, buf_size) {
        Ok(slot) => slot,
        Err(err) => {
            warn!("FP16 capture allocation failed ({err:?}), falling back to direct capture");
            return super::render_elements(renderer, target, size, scale, transform, elements)
                .context("error rendering elements");
        }
    };

    let out_arc = Arc::new(capture_output.clone());

    let render_res = with_linear_color_pipeline(renderer, out_arc, |renderer| -> anyhow::Result<()> {
        let mut scene_fb = renderer
            .bind(&mut slot.texture)
            .context("error binding FP16 capture texture")?;
        let _ = super::render_elements(renderer, &mut scene_fb, size, scale, transform, elements)
            .context("error rendering capture elements into FP16")?;
        Ok(())
    });

    if let Err(err) = render_res {
        CaptureSceneCache::put_back(renderer, slot);
        return Err(err);
    }

    let fin_params = FinalizeShaderColorParams::from_output(capture_output, 0);
    let fin_uniforms = finalize_color_uniforms(&fin_params);
    let src = Rectangle::from_size(buf_size.to_f64());
    let dst = Rectangle::from_size(size);

    let finalize_res = (|| -> anyhow::Result<SyncPoint> {
        let mut frame = renderer
            .render(target, size, Transform::Normal)
            .context("error starting capture finalize frame")?;
        frame
            .render_texture_from_to(
                &slot.texture,
                src,
                dst,
                &[dst],
                &[dst],
                Transform::Normal,
                1.0,
                Some(&finalize_program),
                &fin_uniforms,
            )
            .context("error finalizing capture")?;
        frame.finish().context("error finishing capture")
    })();

    CaptureSceneCache::put_back(renderer, slot);
    finalize_res
}

/// Renders elements via `OutputDamageTracker::render_output_with_states` through a cached
/// linear FP16 texture and finalizes them into a `GlesTarget` matching `capture_output`
/// (BT.2390 tone-mapping + configured SDR/PQ OETF + TPDF dithering). Used by PipeWire screencasts,
/// `wlr-screencopy`, and `ext-image-copy-capture` when HDR, `linear-compositing`, or WCG surfaces
/// are active.
///
/// When `capture_scene` is provided and the cached FP16 texture still belongs to the same tracker
/// generation, size, scale, transform, and `LinearSceneKey`, Pass 1 composites only incremental
/// damage (`age = 2`, matching the damage just pushed by `damage_output(1, elements)`).
pub fn render_output_with_states_tonemapped_to_sdr(
    renderer: &mut GlesRenderer,
    damage_tracker: &mut OutputDamageTracker,
    target: &mut GlesTarget<'_>,
    elements: &[impl RenderElement<GlesRenderer>],
    states: RenderElementStates,
    capture_output: &OutputColorState,
    capture_scene: Option<&mut CaptureSceneTracker>,
) -> anyhow::Result<SyncPoint> {
    let _span = tracy_client::span!("render_output_with_states_tonemapped_to_sdr");

    let finalize_program = renderer
        .egl_context()
        .user_data()
        .get::<Shaders>()
        .and_then(|s| s.color_finalize.clone());
    let Some(finalize_program) = finalize_program else {
        let res = damage_tracker
            .render_output_with_states(renderer, target, 0, elements, Color32F::TRANSPARENT, states)
            .context("error rendering elements")?;
        return Ok(res.sync);
    };

    let (size, scale, transform) = damage_tracker.mode().try_into().unwrap();
    let buf_size = size.to_logical(1).to_buffer(1, Transform::Normal);
    let key = LinearSceneKey::from_output(capture_output);
    let owner = capture_scene.as_deref().map(CaptureSceneTracker::owner);

    let (mut slot, incremental_ok) =
        match CaptureSceneCache::take_for_owner(renderer, owner.as_ref(), buf_size, scale, transform, &key)
        {
            Ok(x) => x,
            Err(err) => {
                warn!("FP16 capture allocation failed ({err:?}), falling back to direct capture");
                if let Some(tracker) = capture_scene {
                    tracker.invalidate();
                }
                let res = damage_tracker
                    .render_output_with_states(
                        renderer,
                        target,
                        0,
                        elements,
                        Color32F::TRANSPARENT,
                        states,
                    )
                    .context("error rendering elements")?;
                return Ok(res.sync);
            }
        };

    // Callers already ran `damage_tracker.damage_output(1, elements)`, which pushed this frame's
    // damage to `old_damage[0]`. With `age = 2`, `render_output_with_states` replays `old_damage[0]`
    // incrementally onto the retained FP16 scene buffer (and skips Pass 1 entirely if no main
    // elements changed, e.g. cursor-only PipeWire updates).
    let scene_age = if incremental_ok { 2 } else { 0 };
    let out_arc = Arc::new(capture_output.clone());

    let render_res = with_linear_color_pipeline(renderer, out_arc, |renderer| -> anyhow::Result<()> {
        let mut scene_fb = renderer
            .bind(&mut slot.texture)
            .context("error binding FP16 capture texture")?;
        let _res = damage_tracker
            .render_output_with_states(
                renderer,
                &mut scene_fb,
                scene_age,
                elements,
                Color32F::TRANSPARENT,
                states,
            )
            .context("error rendering capture elements into FP16")?;
        Ok(())
    });

    if let Err(err) = render_res {
        slot.has_valid_scene = false;
        if let Some(tracker) = capture_scene {
            tracker.invalidate();
        }
        CaptureSceneCache::put_back(renderer, slot);
        return Err(err);
    }

    slot.scale = scale;
    slot.transform = transform;
    slot.key = Some(key);
    slot.has_valid_scene = owner.is_some();

    let fin_params = FinalizeShaderColorParams::from_output(capture_output, 0);
    let fin_uniforms = finalize_color_uniforms(&fin_params);
    let src = Rectangle::from_size(buf_size.to_f64());
    let dst = Rectangle::from_size(size);

    let finalize_res = (|| -> anyhow::Result<SyncPoint> {
        let mut frame = renderer
            .render(target, size, Transform::Normal)
            .context("error starting capture finalize frame")?;
        frame
            .render_texture_from_to(
                &slot.texture,
                src,
                dst,
                &[dst],
                &[dst],
                Transform::Normal,
                1.0,
                Some(&finalize_program),
                &fin_uniforms,
            )
            .context("error finalizing capture")?;
        frame.finish().context("error finishing capture")
    })();

    CaptureSceneCache::put_back(renderer, slot);
    finalize_res
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use smithay::backend::allocator::Fourcc;
    use smithay::backend::egl::native::EGLSurfacelessDisplay;
    use smithay::backend::egl::{EGLContext, EGLDisplay};
    use smithay::backend::renderer::gles::{GlesRenderer, GlesTexture};
    use smithay::backend::renderer::{
        Bind as _, Color32F, ExportMem as _, Frame as _, ImportMem as _, Offscreen as _,
        Renderer as _,
    };
    use smithay::utils::{Physical, Rectangle, Size, Transform};

    use super::{finalize_color_uniforms, with_linear_color_pipeline};
    use crate::color::math::pq_oetf;
    use crate::color::{
        FinalizeShaderColorParams, ImageDescription, ImageDescriptionId, MasteringMetadata,
        NamedPrimaries, OutputColorState, Primaries, SdrEotf, SurfaceColorState, TransferFunction,
        WindowsEncoding,
    };
    use crate::render_helpers::shaders::{self, Shaders};

    fn create_headless_renderer() -> Option<GlesRenderer> {
        unsafe {
            let display = EGLDisplay::new(EGLSurfacelessDisplay).ok()?;
            let context = EGLContext::new(&display).ok()?;
            let mut renderer = GlesRenderer::new(context).ok()?;
            shaders::init(&mut renderer);
            Some(renderer)
        }
    }

    #[test]
    fn gles_color_shaders_compile_and_render_end_to_end() {
        let Some(mut renderer) = create_headless_renderer() else {
            eprintln!("skipping GPU shader test: no headless EGL display available");
            return;
        };

        // 1. Verify EVERY color-management and updated shader compiled & linked on real GLES.
        {
            let sh = Shaders::get(&mut renderer);
            assert!(sh.border.is_some(), "border.frag failed to compile/link");
            assert!(sh.shadow.is_some(), "shadow.frag failed to compile/link");
            assert!(
                sh.clipped_surface.is_some(),
                "clipped_surface.frag failed to compile/link"
            );
            assert!(
                sh.postprocess_and_clip.is_some(),
                "postprocess.frag failed to compile/link"
            );
            assert!(
                sh.color_surface.is_some(),
                "color_surface.frag failed to compile/link"
            );
            assert!(
                sh.color_clipped_surface.is_some(),
                "color_clipped_surface.frag failed to compile/link"
            );
            assert!(
                sh.color_finalize.is_some(),
                "color_finalize.frag failed to compile/link"
            );
            assert!(
                sh.gradient_fade.is_some(),
                "gradient_fade.frag failed to compile/link"
            );
        }

        let finalize_program = Shaders::get(&mut renderer).color_finalize.clone().unwrap();
        let size = Size::<i32, Physical>::from((16, 16));
        let buf_size = Size::from((16, 16));
        let rect = Rectangle::from_size(size);
        let buf_rect = Rectangle::from_size(buf_size);

        // 2. Verify FP16 scene allocation + OLED pure-black guard + SDR white -> 100-nit PQ wire.
        let hdr_output = OutputColorState {
            hdr_supported: true,
            hdr_active: true,
            target_primaries: Primaries::BT2020,
            max_luminance: 1000.0,
            min_luminance: 0.0,
            max_fall: 400.0,
            sdr_max_luminance: 100.0,
            sdr_min_luminance: 0.0,
            sdr_eotf: SdrEotf::Gamma22,
            sdr_saturation: 1.0,
            dithering: true,
            output_bpc: 8,
            ..OutputColorState::new_sdr(SdrEotf::Gamma22, 8)
        };

        let mut scene_tex: GlesTexture = renderer
            .create_buffer(Fourcc::Abgr16161616f, buf_size)
            .expect("GL_RGBA16F (Abgr16161616f) scene texture creation failed");
        let mut out_tex: GlesTexture = renderer
            .create_buffer(Fourcc::Abgr8888, buf_size)
            .expect("output texture creation failed");

        // Left half: pure OLED black (0, 0, 0). Right half: SDR white (1, 1, 1).
        let left = Rectangle::new((0, 0).into(), (8, 16).into());
        let right = Rectangle::new((8, 0).into(), (8, 16).into());
        let half_damage = Rectangle::from_size((8, 16).into());
        let white = Color32F::from([1.0, 1.0, 1.0, 1.0]);
        with_linear_color_pipeline(&mut renderer, Arc::new(hdr_output.clone()), |renderer| {
            let mut scene_fb = renderer.bind(&mut scene_tex).unwrap();
            let mut frame = renderer
                .render(&mut scene_fb, size, Transform::Normal)
                .unwrap();
            frame.clear(Color32F::BLACK, &[rect]).unwrap();
            frame
                .draw_solid(left, &[half_damage], Color32F::BLACK)
                .unwrap();
            frame.draw_solid(right, &[half_damage], white).unwrap();
            let _ = frame.finish().unwrap();
        });

        // Finalize FP16 linear scene -> PQ wire with dithering ON.
        let fin_params = FinalizeShaderColorParams::from_output(&hdr_output, 0);
        let fin_uniforms = finalize_color_uniforms(&fin_params);
        {
            let mut out_fb = renderer.bind(&mut out_tex).unwrap();
            let mut frame = renderer
                .render(&mut out_fb, size, Transform::Normal)
                .unwrap();
            frame
                .render_texture_from_to(
                    &scene_tex,
                    Rectangle::from_size(buf_size.to_f64()),
                    rect,
                    &[rect],
                    &[rect],
                    Transform::Normal,
                    1.0,
                    Some(&finalize_program),
                    &fin_uniforms,
                )
                .unwrap();
            let _ = frame.finish().unwrap();

            let mapping = renderer
                .copy_framebuffer(&out_fb, buf_rect, Fourcc::Abgr8888)
                .unwrap();
            let pixels = renderer.map_texture(&mapping).unwrap();

            // Check every black pixel stays exact 0, 0, 0 (OLED pure black guard!).
            for y in 0..16 {
                for x in 0..8 {
                    let i = (y * 16 + x) * 4;
                    assert_eq!(
                        &pixels[i..i + 3],
                        &[0, 0, 0],
                        "OLED pure-black pixel ({x},{y}) was elevated by dithering or black floor!"
                    );
                }
            }

            // Check SDR white (100 nits) encodes to pq_oetf(100.0) * 255 (~130).
            let expected_pq_100 = (pq_oetf(100.0) * 255.0).round() as i32;
            let sample = (8 * 16 + 12) * 4;
            for ch in 0..3 {
                let actual = pixels[sample + ch] as i32;
                assert!(
                    (actual - expected_pq_100).abs() <= 3,
                    "SDR white channel {ch} in HDR PQ expected ~{expected_pq_100}, got {actual}"
                );
            }
        }

        // 3. Verify 1000-nit PQ BT.2020 texture WITHOUT mastering metadata: (a) On 1000-nit HDR
        //    output -> 1:1 optical passthrough (~192), NO double tone-mapping! (b) On SDR sRGB
        //    capture -> BT.2390 tone-mapped bright SDR white (>= 235)!
        let pq_1000_byte = (pq_oetf(1000.0) * 255.0).round() as u8; // ~192
        let mut src_bytes = vec![0u8; 16 * 16 * 4];
        for px in src_bytes.chunks_exact_mut(4) {
            px[0] = pq_1000_byte;
            px[1] = pq_1000_byte;
            px[2] = pq_1000_byte;
            px[3] = 255;
        }
        let pq_src_tex = renderer
            .import_memory(&src_bytes, Fourcc::Abgr8888, buf_size, false)
            .unwrap();
        let pq_desc = ImageDescription {
            id: ImageDescriptionId::next(),
            primaries: Primaries::BT2020,
            named_primaries: Some(NamedPrimaries::Bt2020),
            tf: TransferFunction::St2084Pq,
            luminances: TransferFunction::St2084Pq.default_luminances(),
            luminances_explicit: false,
            mastering: MasteringMetadata::default(),
            windows_encoding: WindowsEncoding::None,
        };
        let pq_surface_state = SurfaceColorState {
            image_description: Some(Arc::new(pq_desc)),
            ..Default::default()
        };

        // (a) HDR output 1:1 optical passthrough
        let hdr_no_dither = OutputColorState {
            dithering: false,
            ..hdr_output.clone()
        };
        with_linear_color_pipeline(&mut renderer, Arc::new(hdr_no_dither.clone()), |renderer| {
            let mut scene_fb = renderer.bind(&mut scene_tex).unwrap();
            let mut frame = renderer
                .render(&mut scene_fb, size, Transform::Normal)
                .unwrap();
            frame.set_surface_color_data(Some(Arc::new(pq_surface_state.clone())));
            frame
                .render_texture_from_to(
                    &pq_src_tex,
                    Rectangle::from_size(buf_size.to_f64()),
                    rect,
                    &[rect],
                    &[rect],
                    Transform::Normal,
                    1.0,
                    None,
                    &[],
                )
                .unwrap();
            frame.set_surface_color_data(None);
            let _ = frame.finish().unwrap();
        });
        let fin_hdr = FinalizeShaderColorParams::from_output(&hdr_no_dither, 0);
        let fin_hdr_u = finalize_color_uniforms(&fin_hdr);
        {
            let mut out_fb = renderer.bind(&mut out_tex).unwrap();
            let mut frame = renderer
                .render(&mut out_fb, size, Transform::Normal)
                .unwrap();
            frame
                .render_texture_from_to(
                    &scene_tex,
                    Rectangle::from_size(buf_size.to_f64()),
                    rect,
                    &[rect],
                    &[rect],
                    Transform::Normal,
                    1.0,
                    Some(&finalize_program),
                    &fin_hdr_u,
                )
                .unwrap();
            let _ = frame.finish().unwrap();

            let mapping = renderer
                .copy_framebuffer(&out_fb, buf_rect, Fourcc::Abgr8888)
                .unwrap();
            let pixels = renderer.map_texture(&mapping).unwrap();
            let actual = pixels[0] as i32;
            assert!(
                (actual - pq_1000_byte as i32).abs() <= 2,
                "1000-nit PQ passthrough should preserve ~{pq_1000_byte} without double tonemapping, got {actual}"
            );
        }

        // (b) SDR sRGB capture tone-mapping
        let sdr_output = OutputColorState::new_sdr(SdrEotf::Srgb, 8);
        let sdr_no_dither = OutputColorState {
            dithering: false,
            ..sdr_output
        };
        with_linear_color_pipeline(&mut renderer, Arc::new(sdr_no_dither.clone()), |renderer| {
            let mut scene_fb = renderer.bind(&mut scene_tex).unwrap();
            let mut frame = renderer
                .render(&mut scene_fb, size, Transform::Normal)
                .unwrap();
            frame.set_surface_color_data(Some(Arc::new(pq_surface_state)));
            frame
                .render_texture_from_to(
                    &pq_src_tex,
                    Rectangle::from_size(buf_size.to_f64()),
                    rect,
                    &[rect],
                    &[rect],
                    Transform::Normal,
                    1.0,
                    None,
                    &[],
                )
                .unwrap();
            frame.set_surface_color_data(None);
            let _ = frame.finish().unwrap();
        });
        let fin_sdr = FinalizeShaderColorParams::from_output(&sdr_no_dither, 0);
        let fin_sdr_u = finalize_color_uniforms(&fin_sdr);
        {
            let mut out_fb = renderer.bind(&mut out_tex).unwrap();
            let mut frame = renderer
                .render(&mut out_fb, size, Transform::Normal)
                .unwrap();
            frame
                .render_texture_from_to(
                    &scene_tex,
                    Rectangle::from_size(buf_size.to_f64()),
                    rect,
                    &[rect],
                    &[rect],
                    Transform::Normal,
                    1.0,
                    Some(&finalize_program),
                    &fin_sdr_u,
                )
                .unwrap();
            let _ = frame.finish().unwrap();

            let mapping = renderer
                .copy_framebuffer(&out_fb, buf_rect, Fourcc::Abgr8888)
                .unwrap();
            let pixels = renderer.map_texture(&mapping).unwrap();
            let actual = pixels[0];
            assert!(
                actual >= 235,
                "1000-nit PQ peak tone-mapped to SDR sRGB should map near SDR white (>= 235), got {actual}"
            );
        }

        // 4. Verify native-gamut SDR linear-compositing round-trip preserves vivid native colors
        //    1:1 (zero gamut clamp) and keeps pure OLED black exact [0, 0, 0] with dither.
        let sdr_linear_output = OutputColorState {
            linear_compositing: true,
            dithering: true,
            ..OutputColorState::new_sdr(SdrEotf::Gamma22, 8)
        };
        let vivid_in = Color32F::from([230.0 / 255.0, 40.0 / 255.0, 20.0 / 255.0, 1.0]);
        with_linear_color_pipeline(
            &mut renderer,
            Arc::new(sdr_linear_output.clone()),
            |renderer| {
                let mut scene_fb = renderer.bind(&mut scene_tex).unwrap();
                let mut frame = renderer
                    .render(&mut scene_fb, size, Transform::Normal)
                    .unwrap();
                frame.clear(Color32F::BLACK, &[rect]).unwrap();
                frame
                    .draw_solid(left, &[half_damage], Color32F::BLACK)
                    .unwrap();
                frame.draw_solid(right, &[half_damage], vivid_in).unwrap();
                let _ = frame.finish().unwrap();
            },
        );
        let fin_sdr_lin = FinalizeShaderColorParams::from_output(&sdr_linear_output, 0);
        let fin_sdr_lin_u = finalize_color_uniforms(&fin_sdr_lin);
        {
            let mut out_fb = renderer.bind(&mut out_tex).unwrap();
            let mut frame = renderer
                .render(&mut out_fb, size, Transform::Normal)
                .unwrap();
            frame
                .render_texture_from_to(
                    &scene_tex,
                    Rectangle::from_size(buf_size.to_f64()),
                    rect,
                    &[rect],
                    &[rect],
                    Transform::Normal,
                    1.0,
                    Some(&finalize_program),
                    &fin_sdr_lin_u,
                )
                .unwrap();
            let _ = frame.finish().unwrap();

            let mapping = renderer
                .copy_framebuffer(&out_fb, buf_rect, Fourcc::Abgr8888)
                .unwrap();
            let pixels = renderer.map_texture(&mapping).unwrap();
            assert_eq!(
                &pixels[0..3],
                &[0, 0, 0],
                "SDR linear-compositing black must stay 0"
            );
            let sample = (8 * 16 + 12) * 4;
            assert!(
                (pixels[sample] as i32 - 230).abs() <= 2
                    && (pixels[sample + 1] as i32 - 40).abs() <= 2
                    && (pixels[sample + 2] as i32 - 20).abs() <= 2,
                "SDR linear-compositing must preserve native vivid color 1:1, got {:?}",
                &pixels[sample..sample + 3]
            );
        }

        // 5. Verify frosted-glass postprocess_and_clip in linear FP16:
        //    - pure OLED black stays [0, 0, 0] even with noise=0.02 & vibrancy=0.25
        //    - mid-blue gains higher relative chroma (vibrancy) and dims by ~brightness=0.85
        let pp_prog = Shaders::get(&mut renderer)
            .postprocess_and_clip
            .clone()
            .unwrap();
        let mut pp_scene_tex: GlesTexture = renderer
            .create_buffer(Fourcc::Abgr16161616f, buf_size)
            .unwrap();
        let mid_blue = Color32F::from([90.0 / 255.0, 130.0 / 255.0, 190.0 / 255.0, 1.0]);
        let sdr_lin_nodither = OutputColorState {
            dithering: false,
            ..sdr_linear_output
        };
        with_linear_color_pipeline(
            &mut renderer,
            Arc::new(sdr_lin_nodither.clone()),
            |renderer| {
                {
                    let mut scene_fb = renderer.bind(&mut scene_tex).unwrap();
                    let mut frame = renderer
                        .render(&mut scene_fb, size, Transform::Normal)
                        .unwrap();
                    frame.clear(Color32F::BLACK, &[rect]).unwrap();
                    frame
                        .draw_solid(left, &[half_damage], Color32F::BLACK)
                        .unwrap();
                    frame.draw_solid(right, &[half_damage], mid_blue).unwrap();
                    let _ = frame.finish().unwrap();
                }

                let mut pp_fb = renderer.bind(&mut pp_scene_tex).unwrap();
                let mut frame = renderer
                    .render(&mut pp_fb, size, Transform::Normal)
                    .unwrap();
                let pp_uniforms = [
                    smithay::backend::renderer::gles::Uniform::new("niri_scale", 1.0f32),
                    smithay::backend::renderer::gles::Uniform::new("geo_size", (16.0f32, 16.0f32)),
                    smithay::backend::renderer::gles::Uniform::new(
                        "corner_radius",
                        [0.0f32, 0.0, 0.0, 0.0],
                    ),
                    crate::render_helpers::shaders::mat3_uniform(
                        "input_to_geo",
                        glam::Mat3::IDENTITY,
                    ),
                    smithay::backend::renderer::gles::Uniform::new("noise", 0.02f32),
                    smithay::backend::renderer::gles::Uniform::new("saturation", 1.0f32),
                    smithay::backend::renderer::gles::Uniform::new("brightness", 0.85f32),
                    smithay::backend::renderer::gles::Uniform::new("contrast", 1.0f32),
                    smithay::backend::renderer::gles::Uniform::new("vibrancy", 0.25f32),
                    smithay::backend::renderer::gles::Uniform::new("vibrancy_darkness", 0.2f32),
                    smithay::backend::renderer::gles::Uniform::new("niri_linear_input", 1.0f32),
                    smithay::backend::renderer::gles::Uniform::new("niri_linear_output", 1.0f32),
                    smithay::backend::renderer::gles::Uniform::new("niri_sdr_eotf", 0.0f32),
                    smithay::backend::renderer::gles::Uniform::new(
                        "bg_color",
                        [0.0f32, 0.0, 0.0, 0.0],
                    ),
                ];
                frame
                    .render_texture_from_to(
                        &scene_tex,
                        Rectangle::from_size(buf_size.to_f64()),
                        rect,
                        &[rect],
                        &[rect],
                        Transform::Normal,
                        1.0,
                        Some(&pp_prog),
                        &pp_uniforms,
                    )
                    .unwrap();
                let _ = frame.finish().unwrap();
            },
        );
        let fin_pp = FinalizeShaderColorParams::from_output(&sdr_lin_nodither, 0);
        let fin_pp_u = finalize_color_uniforms(&fin_pp);
        {
            let mut out_fb = renderer.bind(&mut out_tex).unwrap();
            let mut frame = renderer
                .render(&mut out_fb, size, Transform::Normal)
                .unwrap();
            frame
                .render_texture_from_to(
                    &pp_scene_tex,
                    Rectangle::from_size(buf_size.to_f64()),
                    rect,
                    &[rect],
                    &[rect],
                    Transform::Normal,
                    1.0,
                    Some(&finalize_program),
                    &fin_pp_u,
                )
                .unwrap();
            let _ = frame.finish().unwrap();

            let mapping = renderer
                .copy_framebuffer(&out_fb, buf_rect, Fourcc::Abgr8888)
                .unwrap();
            let pixels = renderer.map_texture(&mapping).unwrap();
            for y in 0..16 {
                for x in 0..8 {
                    let i = (y * 16 + x) * 4;
                    assert_eq!(
                        &pixels[i..i + 3],
                        &[0, 0, 0],
                        "frosted glass noise/vibrancy lifted pure OLED black at ({x},{y})"
                    );
                }
            }
            let sample = (8 * 16 + 12) * 4;
            let (r, g, b) = (
                pixels[sample] as f32,
                pixels[sample + 1] as f32,
                pixels[sample + 2] as f32,
            );
            // Relative chroma (b - r) / b should increase vs original (190 - 90) / 190 = 0.526,
            // while max channel should dim from 190 toward ~165-175 due to brightness=0.85.
            let orig_rel_chroma = (190.0 - 90.0) / 190.0;
            let new_rel_chroma = (b - r) / b.max(1.0);
            assert!(
                new_rel_chroma > orig_rel_chroma + 0.04,
                "vibrancy should increase relative chroma (orig {orig_rel_chroma:.3}, got {new_rel_chroma:.3}, rgb=({r},{g},{b}))"
            );
            assert!(
                b < 185.0 && b > 140.0,
                "brightness=0.85 should dim frosted glass cleanly, got rgb=({r},{g},{b})"
            );
        }
    }

    /// `ext_srgb` surfaces may carry values above 1.0 (extended range); those must survive
    /// decoding instead of collapsing to SDR white before tone mapping.
    #[test]
    fn ext_srgb_preserves_values_above_one() {
        let Some(mut renderer) = create_headless_renderer() else {
            eprintln!("skipping GPU shader test: no headless EGL display available");
            return;
        };
        if Shaders::get(&mut renderer).color_finalize.is_none() {
            panic!("color_finalize.frag failed to compile/link");
        }
        let finalize_program = Shaders::get(&mut renderer).color_finalize.clone().unwrap();

        let size = Size::<i32, Physical>::from((16, 16));
        let buf_size = Size::from((16, 16));
        let rect = Rectangle::from_size(size);
        let buf_rect = Rectangle::from_size(buf_size);
        let left = Rectangle::new((0, 0).into(), (8, 16).into());
        let right = Rectangle::new((8, 0).into(), (8, 16).into());

        // Extended-range client buffer: 1.00 on the left, 1.25 on the right. Drawn without the
        // color pipeline, so the raw (unclamped) values land in the FP16 texture.
        let mut src_tex: GlesTexture = renderer
            .create_buffer(Fourcc::Abgr16161616f, buf_size)
            .expect("FP16 source texture creation failed");
        {
            let mut fb = renderer.bind(&mut src_tex).unwrap();
            let mut frame = renderer.render(&mut fb, size, Transform::Normal).unwrap();
            frame
                .draw_solid(left, &[rect], Color32F::new(1.0, 1.0, 1.0, 1.0))
                .unwrap();
            frame
                .draw_solid(right, &[rect], Color32F::new(1.25, 1.25, 1.25, 1.0))
                .unwrap();
            let _ = frame.finish().unwrap();
        }

        let hdr_output = OutputColorState {
            hdr_supported: true,
            hdr_active: true,
            target_primaries: Primaries::BT2020,
            max_luminance: 1000.0,
            sdr_max_luminance: 100.0,
            dithering: false,
            ..OutputColorState::new_sdr(SdrEotf::Gamma22, 8)
        };
        let surface_state = SurfaceColorState {
            image_description: Some(Arc::new(ImageDescription::sdr_default(
                TransferFunction::ExtCompoundPower24,
            ))),
            ..Default::default()
        };

        let mut scene_tex: GlesTexture = renderer
            .create_buffer(Fourcc::Abgr16161616f, buf_size)
            .unwrap();
        with_linear_color_pipeline(&mut renderer, Arc::new(hdr_output.clone()), |renderer| {
            let mut scene_fb = renderer.bind(&mut scene_tex).unwrap();
            let mut frame = renderer
                .render(&mut scene_fb, size, Transform::Normal)
                .unwrap();
            frame.set_surface_color_data(Some(Arc::new(surface_state)));
            frame
                .render_texture_from_to(
                    &src_tex,
                    Rectangle::from_size(buf_size.to_f64()),
                    rect,
                    &[rect],
                    &[rect],
                    Transform::Normal,
                    1.0,
                    None,
                    &[],
                )
                .unwrap();
            frame.set_surface_color_data(None);
            let _ = frame.finish().unwrap();
        });

        let mut out_tex: GlesTexture = renderer.create_buffer(Fourcc::Abgr8888, buf_size).unwrap();
        let fin_uniforms =
            finalize_color_uniforms(&FinalizeShaderColorParams::from_output(&hdr_output, 0));
        let mut out_fb = renderer.bind(&mut out_tex).unwrap();
        let mut frame = renderer
            .render(&mut out_fb, size, Transform::Normal)
            .unwrap();
        frame
            .render_texture_from_to(
                &scene_tex,
                Rectangle::from_size(buf_size.to_f64()),
                rect,
                &[rect],
                &[rect],
                Transform::Normal,
                1.0,
                Some(&finalize_program),
                &fin_uniforms,
            )
            .unwrap();
        let _ = frame.finish().unwrap();

        let mapping = renderer
            .copy_framebuffer(&out_fb, buf_rect, Fourcc::Abgr8888)
            .unwrap();
        let pixels = renderer.map_texture(&mapping).unwrap();
        let at = |x: usize| pixels[(4 * 16 + x) * 4] as i32;
        let (one, above_one) = (at(2), at(12));

        // 1.0 maps to SDR white (100 nits); 1.25 decodes to ~1.67 × white (~167 nits).
        let expected_one = (pq_oetf(100.0) * 255.0).round() as i32;
        let expected_above = (pq_oetf(100.0 * 1.6666) * 255.0).round() as i32;
        assert!(
            (one - expected_one).abs() <= 2,
            "ext_srgb 1.0 should encode as SDR white ~{expected_one}, got {one}"
        );
        assert!(
            (above_one - expected_above).abs() <= 2,
            "ext_srgb 1.25 should stay brighter than white (~{expected_above}), got {above_one} (1.0 -> {one})"
        );
    }

    #[test]
    fn linear_scene_key_invalidates_on_all_color_parameters() {
        use super::LinearSceneKey;

        let mut base = OutputColorState::new_sdr(SdrEotf::Gamma22, 8);
        base.hdr_active = true;
        base.target_primaries = Primaries::BT2020;
        base.max_luminance = 1000.0;
        base.min_luminance = 0.0;
        base.sdr_max_luminance = 200.0;
        base.sdr_min_luminance = 0.0;
        base.sdr_saturation = 1.0;

        let k_base = LinearSceneKey::from_output(&base);

        // Non-scene finalize-only parameters must NOT invalidate LinearSceneKey.
        let mut same = base.clone();
        same.dithering = !base.dithering;
        same.output_bpc = 10;
        assert_eq!(LinearSceneKey::from_output(&same), k_base);

        // Every scene-affecting parameter MUST invalidate LinearSceneKey.
        let mut diff = base.clone();
        diff.hdr_active = false;
        assert_ne!(LinearSceneKey::from_output(&diff), k_base);

        let mut diff = base.clone();
        diff.target_primaries = Primaries::SRGB;
        assert_ne!(LinearSceneKey::from_output(&diff), k_base);

        let mut diff = base.clone();
        diff.max_luminance = 600.0;
        assert_ne!(LinearSceneKey::from_output(&diff), k_base);

        let mut diff = base.clone();
        diff.min_luminance = 0.05;
        assert_ne!(LinearSceneKey::from_output(&diff), k_base);

        let mut diff = base.clone();
        diff.sdr_max_luminance = 120.0;
        assert_ne!(LinearSceneKey::from_output(&diff), k_base);

        let mut diff = base.clone();
        diff.sdr_min_luminance = 0.5;
        assert_ne!(LinearSceneKey::from_output(&diff), k_base);

        let mut diff = base.clone();
        diff.sdr_eotf = SdrEotf::Srgb;
        assert_ne!(LinearSceneKey::from_output(&diff), k_base);

        let mut diff = base.clone();
        diff.sdr_saturation = 1.15;
        assert_ne!(LinearSceneKey::from_output(&diff), k_base);
    }

    #[test]
    fn offscreen_effect_capture_caches_and_close_shader() {
        use smithay::backend::renderer::damage::OutputDamageTracker;
        use smithay::backend::renderer::element::Kind;
        use smithay::utils::{Point, Scale};

        use super::{
            render_elements_tonemapped_to_sdr, render_output_with_states_tonemapped_to_sdr,
            CaptureSceneCache, CaptureSceneTracker, LinearSceneKey,
        };
        use crate::render_helpers::effect_buffer::EffectBuffer;
        use crate::render_helpers::offscreen::OffscreenBuffer;
        use crate::render_helpers::solid_color::{SolidColorBuffer, SolidColorRenderElement};

        let Some(mut renderer) = create_headless_renderer() else {
            eprintln!("skipping GPU cache test: no headless EGL display available");
            return;
        };

        // 1. Custom close shader compiles & links with linear/SDR color uniforms + ui_color.glsl.
        shaders::set_custom_close_program(
            &mut renderer,
            Some(
                "vec4 close_color(vec3 coords_geo, vec3 size_geo) {\n\
                 vec3 coords_tex = niri_geo_to_tex * coords_geo;\n\
                 return texture2D(niri_tex, coords_tex.st) * (1.0 - niri_clamped_progress);\n\
                 }",
            ),
        );
        assert!(
            Shaders::get(&mut renderer)
                .program(shaders::ProgramType::Close)
                .is_some(),
            "custom close shader failed to compile/link"
        );
        shaders::set_custom_close_program(&mut renderer, None);

        // 2. OffscreenBuffer 2-slot cache retains BOTH live HDR and SDR capture textures without
        //    thrashing across alternating renders, and invalidates when sdr_eotf/sdr_saturation change.
        let hdr_output = OutputColorState {
            hdr_supported: true,
            hdr_active: true,
            target_primaries: Primaries::BT2020,
            max_luminance: 1000.0,
            sdr_max_luminance: 100.0,
            sdr_eotf: SdrEotf::Gamma22,
            ..OutputColorState::new_sdr(SdrEotf::Gamma22, 10)
        };
        let sdr_capture = OutputColorState::new_sdr(SdrEotf::Gamma22, 8);
        let mut sdr_saturated = sdr_capture.clone();
        sdr_saturated.sdr_saturation = 1.25;

        let solid_buf = SolidColorBuffer::new((16.0, 16.0), Color32F::new(0.5, 0.3, 0.2, 1.0));
        let elem = SolidColorRenderElement::from_buffer(
            &solid_buf,
            Point::from((0.0, 0.0)),
            1.0,
            Kind::Unspecified,
        );
        let elements = [elem];
        let offscreen = OffscreenBuffer::default();
        let scale = Scale::from(1.0);

        let hdr_tex1 = with_linear_color_pipeline(&mut renderer, Arc::new(hdr_output.clone()), |r| {
            offscreen.render(r, scale, &elements).unwrap().0.texture().tex_id()
        });
        assert_eq!(offscreen.cached_slot_count(), 1);

        let sdr_tex1 = with_linear_color_pipeline(&mut renderer, Arc::new(sdr_capture.clone()), |r| {
            offscreen.render(r, scale, &elements).unwrap().0.texture().tex_id()
        });
        assert_eq!(offscreen.cached_slot_count(), 2);
        assert_ne!(hdr_tex1, sdr_tex1);

        // Alternating back to HDR and SDR must reuse the exact same textures (zero thrashing).
        let hdr_tex2 = with_linear_color_pipeline(&mut renderer, Arc::new(hdr_output.clone()), |r| {
            offscreen.render(r, scale, &elements).unwrap().0.texture().tex_id()
        });
        let sdr_tex2 = with_linear_color_pipeline(&mut renderer, Arc::new(sdr_capture.clone()), |r| {
            offscreen.render(r, scale, &elements).unwrap().0.texture().tex_id()
        });
        assert_eq!(hdr_tex1, hdr_tex2, "HDR offscreen slot was thrashed");
        assert_eq!(sdr_tex1, sdr_tex2, "SDR offscreen slot was thrashed");

        // Changing sdr_saturation must create a new texture and keep slot count capped at 2.
        let sat_tex = with_linear_color_pipeline(&mut renderer, Arc::new(sdr_saturated.clone()), |r| {
            offscreen.render(r, scale, &elements).unwrap().0.texture().tex_id()
        });
        assert_eq!(offscreen.cached_slot_count(), 2);
        assert_ne!(sat_tex, hdr_tex2);
        assert_ne!(sat_tex, sdr_tex2);

        // 3. EffectBuffer 2-slot cache retains both HDR and SDR slots and invalidates on key change.
        let mut effect = EffectBuffer::new();
        effect.update_size(Size::from((16, 16)), scale);

        effect.elements().clear();
        with_linear_color_pipeline(&mut renderer, Arc::new(hdr_output.clone()), |r| {
            assert!(effect.prepare(r, false));
        });
        assert_eq!(effect.cached_slot_count(), 1);

        effect.elements().clear();
        with_linear_color_pipeline(&mut renderer, Arc::new(sdr_capture.clone()), |r| {
            assert!(effect.prepare(r, false));
        });
        assert_eq!(effect.cached_slot_count(), 2);

        effect.elements().clear();
        with_linear_color_pipeline(&mut renderer, Arc::new(sdr_saturated), |r| {
            assert!(effect.prepare(r, false));
        });
        assert_eq!(effect.cached_slot_count(), 2);

        // 4. CaptureSceneCache reuses FP16 textures across repeated frames, preserves incremental
        //    damage for owned trackers, and isolates scratch captures from owned sessions.
        let size = Size::<i32, Physical>::from((16, 16));
        let buf_size = Size::from((16, 16));
        let mut out_tex: GlesTexture = renderer.create_buffer(Fourcc::Abgr8888, buf_size).unwrap();
        let mut damage_tracker = OutputDamageTracker::new(size, scale, Transform::Normal);
        let mut tracker = CaptureSceneTracker::new();

        let (_, states1) = damage_tracker.damage_output(1, &elements).unwrap();
        {
            let mut target = renderer.bind(&mut out_tex).unwrap();
            let _ = render_output_with_states_tonemapped_to_sdr(
                &mut renderer,
                &mut damage_tracker,
                &mut target,
                &elements,
                states1,
                &sdr_capture,
                Some(&mut tracker),
            )
            .unwrap();
        }

        // Verify the slot is owned and marked valid for incremental reuse.
        let key = LinearSceneKey::from_output(&sdr_capture);
        let (slot_after_1, inc_1) = CaptureSceneCache::take_for_owner(
            &mut renderer,
            Some(&tracker.owner()),
            buf_size,
            scale,
            Transform::Normal,
            &key,
        )
        .unwrap();
        let owned_tex_id = slot_after_1.texture.tex_id();
        assert!(inc_1, "second frame for same tracker must be incremental");
        CaptureSceneCache::put_back(&renderer, slot_after_1);

        // An intervening unowned scratch capture (screenshot/pick-color) must NOT invalidate
        // the owned screencast slot.
        {
            let mut target = renderer.bind(&mut out_tex).unwrap();
            let _ = render_elements_tonemapped_to_sdr(
                &mut renderer,
                &mut target,
                size,
                scale,
                Transform::Normal,
                elements.iter(),
                &sdr_capture,
            )
            .unwrap();
        }
        let (slot_after_scratch, inc_after_scratch) = CaptureSceneCache::take_for_owner(
            &mut renderer,
            Some(&tracker.owner()),
            buf_size,
            scale,
            Transform::Normal,
            &key,
        )
        .unwrap();
        assert_eq!(slot_after_scratch.texture.tex_id(), owned_tex_id);
        assert!(
            inc_after_scratch,
            "scratch capture must not invalidate owned capture scene"
        );
        CaptureSceneCache::put_back(&renderer, slot_after_scratch);

        // Invalidating the tracker forces age=0 while still reusing the same VRAM texture.
        tracker.invalidate();
        let (slot_after_inv, inc_after_inv) = CaptureSceneCache::take_for_owner(
            &mut renderer,
            Some(&tracker.owner()),
            buf_size,
            scale,
            Transform::Normal,
            &key,
        )
        .unwrap();
        assert_eq!(slot_after_inv.texture.tex_id(), owned_tex_id);
        assert!(!inc_after_inv, "invalidated tracker must require age=0");
        CaptureSceneCache::put_back(&renderer, slot_after_inv);
    }
}
