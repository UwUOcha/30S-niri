use std::cell::RefCell;

use niri_config::BlockOutFrom;
use smithay::backend::allocator::Fourcc;
use smithay::backend::renderer::element::{Kind, RenderElement};
use smithay::backend::renderer::gles::{GlesRenderer, GlesTexture};
use smithay::backend::renderer::{ContextId, Renderer as _};
use smithay::utils::{Logical, Physical, Point, Rectangle, Scale, Size, Transform};

use super::{render_to_encompassing_texture, ToRenderElement};
use crate::render_helpers::{RenderCtx, RenderTarget};

type SnapshotImage = (GlesTexture, Rectangle<i32, Physical>);

#[derive(Debug, PartialEq)]
struct CacheKey {
    context: ContextId<GlesTexture>,
    scale: Scale<f64>,
    scene: Option<super::color_pipeline::LinearSceneKey>,
}

#[derive(Default, Debug)]
pub struct SnapshotCache(RefCell<Vec<(CacheKey, SnapshotImage)>>);

impl SnapshotCache {
    fn render<C, E>(
        &self,
        renderer: &mut GlesRenderer,
        key: CacheKey,
        contents: &[C],
    ) -> Option<SnapshotImage>
    where
        C: ToRenderElement<RenderElement = E>,
        E: RenderElement<GlesRenderer>,
    {
        let mut entries = self.0.borrow_mut();
        if let Some((_, image)) = entries.iter().find(|(k, _)| *k == key) {
            return Some(image.clone());
        }
        let format = if key.scene.is_some() {
            Fourcc::Abgr16161616f
        } else {
            Fourcc::Abgr8888
        };
        let elements: Vec<_> = contents
            .iter()
            .map(|b| b.to_render_element(Point::default(), key.scale, 1., Kind::Unspecified))
            .collect();
        let (texture, _, geo) = render_to_encompassing_texture(
            renderer,
            key.scale,
            Transform::Normal,
            format,
            &elements,
        )
        .map_err(|err| warn!("error rendering snapshot: {err:?}"))
        .ok()?;
        let image = (texture, geo);
        // Display and SDR capture can alternate during one animation.
        if entries.len() == 2 {
            entries.remove(0);
        }
        entries.push((key, image.clone()));
        Some(image)
    }
}

/// Snapshot of a render.
#[derive(Debug)]
pub struct RenderSnapshot<C, B> {
    /// Contents for a normal render.
    ///
    /// Relative to the geometry.
    pub contents: Vec<C>,

    /// Contents that are not blocked out, but the background is blocked out.
    ///
    /// If `None` then the background doesn't have any blocked-out surfaces, and normal `contents`
    /// can be used instead.
    pub contents_with_blocked_out_bg: Option<Vec<C>>,

    /// Blocked-out contents.
    ///
    /// Relative to the geometry.
    pub blocked_out_contents: Vec<B>,

    /// Where the contents were blocked out from at the time of the snapshot.
    pub block_out_from: Option<BlockOutFrom>,

    /// Visual size of the element at the point of the snapshot.
    pub size: Size<f64, Logical>,

    /// Contents rendered into a texture (lazily).
    pub texture: SnapshotCache,

    /// Contents with blocked-out bg rendered into a texture (lazily).
    pub texture_with_blocked_out_bg: SnapshotCache,

    /// Blocked-out contents rendered into a texture (lazily).
    pub blocked_out_texture: SnapshotCache,
}

impl<C, B, EC, EB> RenderSnapshot<C, B>
where
    C: ToRenderElement<RenderElement = EC>,
    B: ToRenderElement<RenderElement = EB>,
    EC: RenderElement<GlesRenderer>,
    EB: RenderElement<GlesRenderer>,
{
    pub fn texture(
        &self,
        ctx: RenderCtx<GlesRenderer>,
        scale: Scale<f64>,
    ) -> Option<SnapshotImage> {
        let key = CacheKey {
            context: ctx.renderer.context_id(),
            scene: ctx
                .renderer
                .color_context()
                .and_then(|c| c.downcast_ref::<crate::color::OutputColorState>())
                .map(super::color_pipeline::LinearSceneKey::from_output),
            scale,
        };
        if ctx.target.should_block_out(self.block_out_from) {
            self.blocked_out_texture
                .render(ctx.renderer, key, &self.blocked_out_contents)
        } else if let Some(contents) = self
            .contents_with_blocked_out_bg
            .as_ref()
            .filter(|_| ctx.target != RenderTarget::Output)
        {
            self.texture_with_blocked_out_bg
                .render(ctx.renderer, key, contents)
        } else {
            self.texture.render(ctx.renderer, key, &self.contents)
        }
    }
}
