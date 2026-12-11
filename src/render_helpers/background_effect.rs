use std::sync::{Arc, Mutex};

use niri_config::CornerRadius;
use smithay::backend::renderer::gles::GlesRenderer;
use smithay::backend::renderer::utils::RendererSurfaceStateUserData;
use smithay::utils::{Logical, Point, Rectangle, Scale, Size};
use smithay::wayland::alpha_modifier::AlphaModifierSurfaceCachedState;
use smithay::wayland::compositor::{
    with_states, with_surface_tree_downward, SurfaceData, TraversalAction,
};
use wayland_server::protocol::wl_surface::WlSurface;

use crate::handlers::background_effect::get_cached_blur_region;
use crate::niri_render_elements;
use crate::render_helpers::blur::BlurOptions;
use crate::render_helpers::damage::ExtraDamage;
use crate::render_helpers::framebuffer_effect::{FramebufferEffect, FramebufferEffectElement};
use crate::render_helpers::xray::{XrayElement, XrayPos};
use crate::render_helpers::RenderCtx;
use crate::utils::region::TransformedRegion;
use crate::utils::surface_geo;

#[derive(Debug)]
pub struct BackgroundEffect {
    nonxray: FramebufferEffect,
    /// Damage when options change.
    damage: ExtraDamage,
    /// Corner radius for clipping.
    ///
    /// Stored here in addition to `RenderParams` to damage when it changes.
    // FIXME: would be good to remove this duplication of radius.
    corner_radius: CornerRadius,
    blur_config: niri_config::Blur,
    options: Options,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PostprocessParams {
    pub noise: f32,
    pub saturation: f32,
    pub brightness: f32,
    pub contrast: f32,
    pub vibrancy: f32,
    pub vibrancy_darkness: f32,
}

impl Default for PostprocessParams {
    fn default() -> Self {
        Self {
            noise: 0.0,
            saturation: 1.0,
            brightness: 1.0,
            contrast: 1.0,
            vibrancy: 0.0,
            vibrancy_darkness: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Options {
    pub blur: bool,
    pub xray: bool,
    pub noise: Option<f64>,
    pub saturation: Option<f64>,
    pub brightness: Option<f64>,
    pub contrast: Option<f64>,
    pub vibrancy: Option<f64>,
    pub vibrancy_darkness: Option<f64>,
}

impl Options {
    fn is_visible(&self) -> bool {
        self.xray
            || self.blur
            || self.noise.is_some_and(|x| x > 0.)
            || self.saturation.is_some_and(|x| x != 1.)
            || self.brightness.is_some_and(|x| x != 1.)
            || self.contrast.is_some_and(|x| x != 1.)
            || self.vibrancy.is_some_and(|x| x > 0.)
    }
}

/// Render-time parameters.
#[derive(Debug)]
pub struct RenderParams {
    /// Geometry of the background effect.
    pub geometry: Rectangle<f64, Logical>,
    /// Effect subregion, will be clipped to `geometry`.
    ///
    /// `subregion.iter()` should return `geometry`-relative rectangles.
    pub subregion: Option<TransformedRegion>,
    /// Geometry and radius for clipping in the same coordinate space as `geometry`.
    pub clip: Option<(Rectangle<f64, Logical>, CornerRadius)>,
    /// Scale to use for rounding to physical pixels.
    pub scale: f64,
}

impl RenderParams {
    fn fit_clip_radius(&mut self) {
        if let Some((geo, radius)) = &mut self.clip {
            // HACK: increase radius to avoid slight bleed on rounded corners.
            *radius = radius.expanded_by(1.);

            *radius = radius.fit_to(geo.size.w as f32, geo.size.h as f32);
        }
    }
}

niri_render_elements! {
    BackgroundEffectElement => {
        FramebufferEffect = FramebufferEffectElement,
        Xray = XrayElement,
        ExtraDamage = ExtraDamage,
    }
}

impl BackgroundEffect {
    pub fn new() -> Self {
        Self {
            nonxray: FramebufferEffect::new(),
            damage: ExtraDamage::new(),
            corner_radius: CornerRadius::default(),
            blur_config: niri_config::Blur::default(),
            options: Options::default(),
        }
    }

    /// Damage the background effect, for example when a blur subregion changes.
    pub fn damage(&mut self) {
        self.damage.damage_all();
        self.nonxray.damage();
    }

    pub fn update_config(&mut self, config: niri_config::Blur) {
        if self.blur_config == config {
            return;
        }

        self.blur_config = config;
        self.damage.damage_all();
        self.nonxray.damage();
    }

    pub fn update_render_elements(
        &mut self,
        corner_radius: CornerRadius,
        effect: niri_config::BackgroundEffect,
        has_blur_region: bool,
    ) {
        // If the surface explicitly requests a blur region, default blur to true.
        let blur = if has_blur_region {
            effect.blur != Some(false)
        } else {
            effect.blur == Some(true)
        };

        let mut options = Options {
            blur,
            xray: effect.xray == Some(true),
            noise: effect.noise,
            saturation: effect.saturation,
            brightness: effect.brightness,
            contrast: effect.contrast,
            vibrancy: effect.vibrancy,
            vibrancy_darkness: effect.vibrancy_darkness,
        };

        // If we have some background effect but xray wasn't explicitly set, default it to true
        // since it's cheaper.
        if options.is_visible() && effect.xray.is_none() {
            options.xray = true;
        }

        if self.options == options && self.corner_radius == corner_radius {
            return;
        }

        self.options = options;
        self.corner_radius = corner_radius;
        self.damage.damage_all();
        self.nonxray.damage();
    }

    pub fn is_visible(&self) -> bool {
        self.options.is_visible()
    }

    pub fn render(
        &self,
        ctx: RenderCtx<GlesRenderer>,
        ns: Option<usize>,
        mut params: RenderParams,
        xray_pos: XrayPos,
        push: &mut dyn FnMut(BackgroundEffectElement),
    ) {
        if !self.is_visible() {
            return;
        }

        if let Some(clip) = &mut params.clip {
            clip.1 = self.corner_radius;
        }
        params.fit_clip_radius();

        let damage = self.damage.render(params.geometry);

        // Use postprocess options from window/layer rules, falling back to blur defaults if
        // blurred, and to neutral values if not blurred.
        let blur = self.options.blur && !self.blur_config.off;
        let blur_options = blur.then_some(BlurOptions::from(self.blur_config));
        let noise = self
            .options
            .noise
            .unwrap_or(if blur { self.blur_config.noise } else { 0. }) as f32;
        let saturation = self.options.saturation.unwrap_or(if blur {
            self.blur_config.saturation
        } else {
            1.
        }) as f32;
        let brightness = self.options.brightness.unwrap_or(if blur {
            self.blur_config.brightness
        } else {
            1.
        }) as f32;
        let contrast =
            self.options
                .contrast
                .unwrap_or(if blur { self.blur_config.contrast } else { 1. }) as f32;
        let vibrancy =
            self.options
                .vibrancy
                .unwrap_or(if blur { self.blur_config.vibrancy } else { 0. }) as f32;
        let vibrancy_darkness = self.options.vibrancy_darkness.unwrap_or(if blur {
            self.blur_config.vibrancy_darkness
        } else {
            0.
        }) as f32;

        let postprocess = PostprocessParams {
            noise,
            saturation,
            brightness,
            contrast,
            vibrancy,
            vibrancy_darkness,
        };

        if self.options.xray {
            let Some(xray) = ctx.xray else {
                return;
            };

            push(damage.into());
            xray.render(ctx, params, xray_pos, blur, postprocess, &mut |elem| {
                push(elem.into())
            });
        } else {
            // Render non-xray effect.
            let elem =
                self.nonxray
                    .render_for_target(ctx.target, ns, params, blur_options, postprocess);
            push(elem.into());
        }
    }
}

fn render_params_for_tile(
    geometry: Rectangle<f64, Logical>,
    scale: f64,
    clip_to_geometry: bool,
    block_out: bool,
    blur_region: Option<Arc<Vec<Rectangle<i32, Logical>>>>,
    surface_geo: Rectangle<f64, Logical>,
    surface_anim_scale: Scale<f64>,
) -> Option<RenderParams> {
    // Effects not requested by the surface itself are drawn to match the geometry.
    let mut clip = true;

    let mut effect_geometry = geometry;
    let mut subregion = None;
    if let Some(rects) = blur_region {
        if rects.is_empty() {
            // Surface has a set, but empty blur region.
            return None;
        } else {
            // If the surface itself requests the effects, apply different defaults.
            clip = clip_to_geometry;

            // Use geometry-shaped blur for blocked-out windows to avoid unintentionally
            // leaking any surface shapes. We render those windows as geometry-shaped solid
            // rectangles anyway.
            if block_out {
                clip = true;
            } else {
                let mut surface_geo = surface_geo.upscale(surface_anim_scale);
                surface_geo.loc += geometry.loc;

                subregion = Some(TransformedRegion {
                    rects,
                    scale: surface_anim_scale,
                    offset: surface_geo.loc,
                });

                surface_geo = surface_geo
                    .to_physical_precise_round(scale)
                    .to_logical(scale);
                effect_geometry = surface_geo;
            }
        }
    }

    // This corner radius is reset to self.corner_radius in render().
    let clip = clip.then_some((geometry, CornerRadius::default()));

    Some(RenderParams {
        geometry: effect_geometry,
        subregion,
        clip,
        scale,
    })
}

/// Per-surface background effect stored in its data map.
struct SurfaceBackgroundEffect(Mutex<BackgroundEffect>);

impl SurfaceBackgroundEffect {
    fn get(states: &SurfaceData) -> &Self {
        states
            .data_map
            .get_or_insert(|| SurfaceBackgroundEffect(Mutex::new(BackgroundEffect::new())))
    }
}

pub fn damage_surface(states: &SurfaceData) {
    if let Some(effect) = states.data_map.get::<SurfaceBackgroundEffect>() {
        effect.0.lock().unwrap().damage();
    }
}

fn effect_target_rects(
    geometry_size: Size<f64, Logical>,
    surface_off: Point<i32, Logical>,
    surface_anim_scale: Scale<f64>,
    clip_to_geometry: bool,
    blur_region: Option<&[Rectangle<i32, Logical>]>,
    root_surface_geo: Option<Rectangle<i32, Logical>>,
) -> Option<Vec<Rectangle<i32, Logical>>> {
    if surface_anim_scale.x <= 0. || surface_anim_scale.y <= 0. {
        return None;
    }

    let unscaled_size = geometry_size.downscale(surface_anim_scale);
    if !unscaled_size.w.is_finite() || !unscaled_size.h.is_finite() {
        return None;
    }

    // Round outward conservatively so fractional sizes never skip visible blur at the edge,
    // while tolerating tiny floating-point error from dividing by `surface_anim_scale`.
    let geo_w = (unscaled_size.w - 1e-6).ceil() as i32;
    let geo_h = (unscaled_size.h - 1e-6).ceil() as i32;
    if geo_w <= 0 || geo_h <= 0 {
        return Some(Vec::new());
    }
    let geo_rect = Rectangle::from_size(Size::from((geo_w, geo_h)));

    let Some(blur_rects) = blur_region else {
        return Some(vec![geo_rect]);
    };

    let Some(mut root_geo) = root_surface_geo else {
        return Some(Vec::new());
    };
    root_geo.loc += surface_off;

    let clip_rect = if clip_to_geometry {
        match root_geo.intersection(geo_rect) {
            Some(rect) => rect,
            None => return Some(Vec::new()),
        }
    } else {
        root_geo
    };

    let mut target_rects = Vec::with_capacity(blur_rects.len());
    for mut rect in blur_rects.iter().copied() {
        rect.loc += root_geo.loc;
        if let Some(clipped) = rect.intersection(clip_rect) {
            target_rects.push(clipped);
        }
    }

    Some(target_rects)
}

fn rects_covered_by_opaque(
    target_rects: &[Rectangle<i32, Logical>],
    opaque_rects: &[Rectangle<i32, Logical>],
) -> bool {
    if target_rects.is_empty() {
        return true;
    }
    if opaque_rects.is_empty() {
        return false;
    }
    if target_rects.len() == 1 && opaque_rects.iter().any(|r| r.contains_rect(target_rects[0])) {
        return true;
    }

    Rectangle::subtract_rects_many(
        target_rects.iter().copied(),
        opaque_rects.iter().copied(),
    )
    .is_empty()
}

fn collect_surface_tree_opaque_rects(
    surface: &WlSurface,
    surface_off: Point<i32, Logical>,
    alpha: f32,
) -> Vec<Rectangle<i32, Logical>> {
    let mut opaque_rects = Vec::new();

    with_surface_tree_downward(
        surface,
        surface_off,
        |_, states, location| {
            let data = states.data_map.get::<RendererSurfaceStateUserData>();
            if let Some(data) = data {
                if let Some(view) = data.lock().unwrap().view() {
                    return TraversalAction::DoChildren(*location + view.offset);
                }
            }
            TraversalAction::SkipChildren
        },
        |_, states, location| {
            let alpha_multiplier = states
                .cached_state
                .get::<AlphaModifierSurfaceCachedState>()
                .current()
                .multiplier_f32()
                .unwrap_or(1.0);
            if alpha * alpha_multiplier < 1.0 {
                return;
            }

            let Some(data) = states.data_map.get::<RendererSurfaceStateUserData>() else {
                return;
            };
            let guard = data.lock().unwrap();
            let Some(view) = guard.view() else {
                return;
            };
            let Some(regions) = guard.opaque_regions() else {
                return;
            };

            let loc = *location + view.offset;
            for mut rect in regions.iter().copied() {
                rect.loc += loc;
                opaque_rects.push(rect);
            }
        },
        |_, _, _| true,
    );

    opaque_rects
}

#[allow(clippy::too_many_arguments)]
fn is_covered_by_opaque_surface(
    surface: &WlSurface,
    surface_off: Point<f64, Logical>,
    geometry_size: Size<f64, Logical>,
    surface_anim_scale: Scale<f64>,
    clip_to_geometry: bool,
    should_block_out: bool,
    blur_region: Option<&[Rectangle<i32, Logical>]>,
    root_surface_geo: Option<Rectangle<i32, Logical>>,
    alpha: f32,
) -> bool {
    if alpha < 1.0 {
        return false;
    }

    if should_block_out {
        // Blocked-out windows/layers are drawn as an opaque solid color (clipped to the same
        // geometry and a smaller corner radius than the background effect).
        return true;
    }

    if surface_off.x.fract().abs() > 1e-6 || surface_off.y.fract().abs() > 1e-6 {
        return false;
    }
    let surface_off = Point::from((surface_off.x.round() as i32, surface_off.y.round() as i32));

    let Some(target_rects) = effect_target_rects(
        geometry_size,
        surface_off,
        surface_anim_scale,
        clip_to_geometry,
        blur_region,
        root_surface_geo,
    ) else {
        return false;
    };

    if target_rects.is_empty() {
        return true;
    }

    let opaque_rects = collect_surface_tree_opaque_rects(surface, surface_off, alpha);
    rects_covered_by_opaque(&target_rects, &opaque_rects)
}

#[allow(clippy::too_many_arguments)]
pub fn render_for_tile(
    ctx: RenderCtx<GlesRenderer>,
    ns: Option<usize>,
    geometry: Rectangle<f64, Logical>,
    scale: f64,
    clip_to_geometry: bool,
    surface: &WlSurface,
    surface_off: Point<f64, Logical>,
    surface_anim_scale: Scale<f64>,
    blur_config: niri_config::Blur,
    radius: CornerRadius,
    effect: niri_config::BackgroundEffect,
    should_block_out: bool,
    alpha: f32,
    xray_pos: XrayPos,
    push: &mut dyn FnMut(BackgroundEffectElement),
) {
    let Some((blur_region, root_surface_geo)) = with_states(surface, |states| {
        let background_effect = SurfaceBackgroundEffect::get(states);
        let mut background_effect = background_effect.0.lock().unwrap();

        let blur_region = get_cached_blur_region(states);
        let has_blur_region = blur_region.as_ref().is_some_and(|r| !r.is_empty());

        background_effect.update_config(blur_config);
        background_effect.update_render_elements(radius, effect, has_blur_region);

        if !background_effect.is_visible() {
            return None;
        }

        Some((blur_region, surface_geo(states)))
    }) else {
        return;
    };

    if is_covered_by_opaque_surface(
        surface,
        surface_off,
        geometry.size,
        surface_anim_scale,
        clip_to_geometry,
        should_block_out,
        blur_region.as_deref().map(Vec::as_slice),
        root_surface_geo,
        alpha,
    ) {
        return;
    }

    let mut surface_geo = root_surface_geo.unwrap_or_default().to_f64();
    surface_geo.loc += surface_off;

    let Some(params) = render_params_for_tile(
        geometry,
        scale,
        clip_to_geometry,
        should_block_out,
        blur_region,
        surface_geo,
        surface_anim_scale,
    ) else {
        return;
    };

    let xray_pos = xray_pos.offset(params.geometry.loc - geometry.loc);
    with_states(surface, |states| {
        let background_effect = SurfaceBackgroundEffect::get(states);
        let background_effect = background_effect.0.lock().unwrap();
        background_effect.render(ctx, ns, params, xray_pos, push);
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rect(x: i32, y: i32, w: i32, h: i32) -> Rectangle<i32, Logical> {
        Rectangle::new(Point::from((x, y)), Size::from((w, h)))
    }

    #[test]
    fn full_opaque_window_is_covered() {
        let target = effect_target_rects(
            Size::from((800., 600.)),
            Point::from((0, 0)),
            Scale::from(1.),
            true,
            None,
            Some(rect(0, 0, 800, 600)),
        )
        .unwrap();

        assert!(rects_covered_by_opaque(&target, &[rect(0, 0, 800, 600)]));
        assert!(!rects_covered_by_opaque(&target, &[]));
    }

    #[test]
    fn csd_with_transparent_corners_or_margins_is_not_covered() {
        let target = effect_target_rects(
            Size::from((800., 600.)),
            Point::from((-20, -20)),
            Scale::from(1.),
            false,
            None,
            Some(rect(0, 0, 840, 640)),
        )
        .unwrap();

        // Opaque region inset by 12px at top/bottom for CSD rounded corners.
        let opaque = [rect(12, 0, 776, 600), rect(0, 12, 800, 576)];
        assert!(!rects_covered_by_opaque(&target, &opaque));

        // Full opaque region matching window geometry after surface_off shift.
        assert!(rects_covered_by_opaque(&target, &[rect(0, 0, 800, 600)]));
    }

    #[test]
    fn multiple_subsurfaces_covering_geometry() {
        let target = effect_target_rects(
            Size::from((800., 600.)),
            Point::from((0, 0)),
            Scale::from(1.),
            true,
            None,
            Some(rect(0, 0, 800, 600)),
        )
        .unwrap();

        let opaque = [rect(0, 0, 300, 600), rect(300, 0, 500, 600)];
        assert!(rects_covered_by_opaque(&target, &opaque));

        let opaque_with_gap = [rect(0, 0, 299, 600), rect(300, 0, 500, 600)];
        assert!(!rects_covered_by_opaque(&target, &opaque_with_gap));
    }

    #[test]
    fn blur_region_with_partial_opaque_surface() {
        // Sidebar on the left (0..200) requests blur; content on the right (200..800) is opaque.
        let blur_region = [rect(0, 0, 200, 600)];
        let target = effect_target_rects(
            Size::from((800., 600.)),
            Point::from((0, 0)),
            Scale::from(1.),
            false,
            Some(&blur_region),
            Some(rect(0, 0, 800, 600)),
        )
        .unwrap();

        assert!(!rects_covered_by_opaque(&target, &[rect(200, 0, 600, 600)]));
        assert!(rects_covered_by_opaque(&target, &[rect(0, 0, 200, 600)]));
    }

    #[test]
    fn blur_region_respects_clip_to_geometry_and_surface_off() {
        // Surface is 840x640 with 20px CSD shadow; geometry is 800x600 at surface (20, 20).
        // Blur region covers the entire surface including shadow.
        let blur_region = [rect(0, 0, 840, 640)];

        // With clip_to_geometry=true, blur is clipped to (0, 0, 800, 600).
        let target_clipped = effect_target_rects(
            Size::from((800., 600.)),
            Point::from((-20, -20)),
            Scale::from(1.),
            true,
            Some(&blur_region),
            Some(rect(0, 0, 840, 640)),
        )
        .unwrap();
        assert!(rects_covered_by_opaque(
            &target_clipped,
            &[rect(0, 0, 800, 600)]
        ));

        // With clip_to_geometry=false, blur extends to (-20, -20, 840, 640).
        let target_unclipped = effect_target_rects(
            Size::from((800., 600.)),
            Point::from((-20, -20)),
            Scale::from(1.),
            false,
            Some(&blur_region),
            Some(rect(0, 0, 840, 640)),
        )
        .unwrap();
        assert!(!rects_covered_by_opaque(
            &target_unclipped,
            &[rect(0, 0, 800, 600)]
        ));
        assert!(rects_covered_by_opaque(
            &target_unclipped,
            &[rect(-20, -20, 840, 640)]
        ));
    }

    #[test]
    fn resize_anim_scale_and_fractional_size() {
        // Animated size 960x540 for 800x600 window => scale (1.2, 0.9).
        let scale = Scale::from((960. / 800., 540. / 600.));
        let target = effect_target_rects(
            Size::from((960., 540.)),
            Point::from((0, 0)),
            scale,
            true,
            None,
            Some(rect(0, 0, 800, 600)),
        )
        .unwrap();
        assert!(rects_covered_by_opaque(&target, &[rect(0, 0, 800, 600)]));

        // Fractional size rounds outward conservatively.
        let target_frac = effect_target_rects(
            Size::from((800.5, 600.)),
            Point::from((0, 0)),
            Scale::from(1.),
            true,
            None,
            Some(rect(0, 0, 800, 600)),
        )
        .unwrap();
        assert!(!rects_covered_by_opaque(
            &target_frac,
            &[rect(0, 0, 800, 600)]
        ));
    }
}
