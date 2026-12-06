use std::sync::Arc;

use smithay::backend::allocator::Fourcc;
use smithay::backend::renderer::element::surface::WaylandSurfaceRenderElement;
use smithay::backend::renderer::element::Kind;
use smithay::backend::renderer::gles::{GlesRenderer, GlesTexture};
use smithay::backend::renderer::utils::{import_surface, RendererSurfaceStateUserData};
use smithay::backend::renderer::{ImportAll, ImportMem as _, Renderer};
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::utils::{Logical, Physical, Point, Scale};
use smithay::wayland::compositor::{with_surface_tree_downward, TraversalAction};
use smithay::wayland::single_pixel_buffer::get_single_pixel_buffer;

use super::color_pipeline::{
    surface_allows_direct_scanout, surface_allows_overlay_scanout, surface_plane_color_transform,
};
use super::renderer::AsGlesRenderer;
use super::texture::TextureBuffer;
use super::BakedBuffer;
use crate::protocols::color_representation::get_surface_color_state;

/// Renders elements from a surface tree as textures into `storage`.
pub fn render_snapshot_from_surface_tree(
    renderer: &mut GlesRenderer,
    surface: &WlSurface,
    location: Point<f64, Logical>,
    storage: &mut Vec<BakedBuffer<TextureBuffer<GlesTexture>>>,
) {
    let _span = tracy_client::span!("render_snapshot_from_surface_tree");

    with_surface_tree_downward(
        surface,
        location,
        |_, states, location| {
            let mut location = *location;
            let data = states.data_map.get::<RendererSurfaceStateUserData>();

            if let Some(data) = data {
                let data = &*data.lock().unwrap();

                if let Some(view) = data.view() {
                    location += view.offset.to_f64();
                    TraversalAction::DoChildren(location)
                } else {
                    TraversalAction::SkipChildren
                }
            } else {
                TraversalAction::SkipChildren
            }
        },
        |_, states, location| {
            let mut location = *location;
            let data = states.data_map.get::<RendererSurfaceStateUserData>();

            if let Some(data) = data {
                let Some(view) = data.lock().unwrap().view() else {
                    return;
                };
                location += view.offset.to_f64();

                if let Err(err) = import_surface(renderer, states) {
                    warn!("failed to import surface: {err:?}");
                    return;
                }

                let data = data.lock().unwrap();
                let texture = if let Some(texture) = data.texture(renderer.context_id()) {
                    texture.clone()
                } else if let Some(spb) = data
                    .buffer()
                    .and_then(|buffer| get_single_pixel_buffer(buffer).ok())
                {
                    let rgba = spb
                        .rgba32f()
                        .map(|c| (c.clamp(0.0, 1.0) * 255.0).round() as u8);
                    match renderer.import_memory(&rgba, Fourcc::Abgr8888, (1, 1).into(), false) {
                        Ok(texture) => texture,
                        Err(err) => {
                            warn!("failed to import single-pixel buffer for snapshot: {err:?}");
                            return;
                        }
                    }
                } else {
                    return;
                };

                let mut buffer = TextureBuffer::from_texture(
                    renderer,
                    texture,
                    f64::from(data.buffer_scale()),
                    data.buffer_transform(),
                    Vec::new(),
                );

                buffer.set_surface_color(get_surface_color_state(states));

                let baked = BakedBuffer {
                    buffer,
                    location,
                    src: Some(view.src),
                    dst: Some(view.dst),
                };

                storage.push(baked);
            }
        },
        |_, _, _| true,
    );
}

pub fn push_elements_from_surface_tree<R>(
    renderer: &mut R,
    surface: &WlSurface,
    // Fractional scale expects surface buffers to be aligned to physical pixels.
    location: Point<i32, Physical>,
    scale: Scale<f64>,
    alpha: f32,
    kind: Kind,
    push: &mut dyn FnMut(WaylandSurfaceRenderElement<R>),
) where
    R: Renderer + ImportAll + AsGlesRenderer,
    R::TextureId: Clone + 'static,
{
    let _span = tracy_client::span!("push_elements_from_surface_tree");

    let location = location.to_f64();

    with_surface_tree_downward(
        surface,
        location,
        |_, states, location| {
            let mut location = *location;
            let data = states.data_map.get::<RendererSurfaceStateUserData>();

            if let Some(data) = data {
                if let Some(view) = data.lock().unwrap().view() {
                    location += view.offset.to_f64().to_physical(scale);
                    TraversalAction::DoChildren(location)
                } else {
                    TraversalAction::SkipChildren
                }
            } else {
                TraversalAction::SkipChildren
            }
        },
        |surface, states, location| {
            let mut location = *location;
            let data = states.data_map.get::<RendererSurfaceStateUserData>();

            if let Some(data) = data {
                let has_view = if let Some(view) = data.lock().unwrap().view() {
                    location += view.offset.to_f64().to_physical(scale);
                    true
                } else {
                    false
                };

                if has_view {
                    let color_state = get_surface_color_state(states);

                    // Smithay offers only scanout candidates to overlay planes; the primary plane
                    // ignores the kind, so demoting keeps fullscreen direct scanout working.
                    let mut kind = kind;
                    if kind == Kind::ScanoutCandidate
                        && !surface_allows_overlay_scanout(
                            renderer.as_gles_renderer(),
                            states,
                            &color_state,
                        )
                    {
                        kind = Kind::Unspecified;
                    }

                    match WaylandSurfaceRenderElement::from_surface(
                        renderer, surface, states, location, alpha, kind,
                    ) {
                        Ok(Some(mut elem)) => {
                            let allow_scanout = surface_allows_direct_scanout(
                                renderer.as_gles_renderer(),
                                Some(&color_state),
                            );
                            elem.set_allow_direct_scanout(allow_scanout);
                            if allow_scanout {
                                elem.set_scanout_color_transform(surface_plane_color_transform(
                                    renderer.as_gles_renderer(),
                                    Some(&color_state),
                                ));
                            }
                            if color_state.needs_color_pipeline() {
                                elem.set_color_data(Some(Arc::new(color_state)));
                            }
                            push(elem);
                        }
                        Ok(None) => {} // surface is not mapped
                        Err(err) => {
                            warn!("failed to import surface: {}", err);
                        }
                    };
                }
            }
        },
        |_, _, _| true,
    );
}
