//! Run a hook at the point where Smithay's damage tracker actually starts a GPU pass.
//! The DRM primary-plane hook is too early: the tracker may still skip an undamaged scene.

use std::fmt;

use bytemuck::TransparentWrapper;
use smithay::backend::renderer::damage::{Error, OutputDamageTracker, RenderOutputResult};
use smithay::backend::renderer::element::scanout_color::PlaneColorTransform;
use smithay::backend::renderer::element::{Element, Id, Kind, RenderElement};
use smithay::backend::renderer::sync::SyncPoint;
use smithay::backend::renderer::utils::{CommitCounter, DamageSet, OpaqueRegions};
use smithay::backend::renderer::{
    Color32F, ContextId, DebugFlags, PresentationMode, Renderer, RendererSuper, TextureFilter,
};
use smithay::utils::user_data::UserDataMap;
use smithay::utils::{Buffer, Physical, Point, Rectangle, Scale, Size, Transform};

pub(crate) fn render_output<'d, R: Renderer, E: RenderElement<R>>(
    tracker: &'d mut OutputDamageTracker,
    renderer: &mut R,
    framebuffer: &mut R::Framebuffer<'_>,
    age: usize,
    elements: &[E],
    clear: Color32F,
    postprocess_damage: Option<Rectangle<i32, Physical>>,
    on_render: &mut impl FnMut(&mut R),
) -> Result<RenderOutputResult<'d>, Error<R::Error>> {
    tracker.render_output_for_postprocess(
        &mut OnRender {
            renderer,
            on_render,
        },
        framebuffer,
        age,
        PassElement::wrap_slice(elements),
        clear,
        postprocess_damage,
    )
}

struct OnRender<'a, R, F> {
    renderer: &'a mut R,
    on_render: &'a mut F,
}

impl<R: fmt::Debug, F> fmt::Debug for OnRender<'_, R, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.renderer.fmt(f)
    }
}

impl<R: Renderer, F> RendererSuper for OnRender<'_, R, F> {
    type Error = R::Error;
    type TextureId = R::TextureId;
    type Framebuffer<'b> = R::Framebuffer<'b>;
    type Frame<'f, 'b>
        = R::Frame<'f, 'b>
    where
        Self: 'f,
        'b: 'f;
}

impl<R: Renderer, F: FnMut(&mut R)> Renderer for OnRender<'_, R, F> {
    fn render<'f, 'b>(
        &'f mut self,
        fb: &'f mut Self::Framebuffer<'b>,
        size: Size<i32, Physical>,
        transform: Transform,
    ) -> Result<Self::Frame<'f, 'b>, R::Error>
    where
        'b: 'f,
    {
        (self.on_render)(self.renderer);
        self.renderer.render(fb, size, transform)
    }

    fn context_id(&self) -> ContextId<R::TextureId> {
        self.renderer.context_id()
    }
    fn downscale_filter(&mut self, f: TextureFilter) -> Result<(), R::Error> {
        self.renderer.downscale_filter(f)
    }
    fn upscale_filter(&mut self, f: TextureFilter) -> Result<(), R::Error> {
        self.renderer.upscale_filter(f)
    }
    fn set_debug_flags(&mut self, f: DebugFlags) {
        self.renderer.set_debug_flags(f);
    }
    fn debug_flags(&self) -> DebugFlags {
        self.renderer.debug_flags()
    }
    fn wait(&mut self, sync: &SyncPoint) -> Result<(), R::Error> {
        self.renderer.wait(sync)
    }
}

// Forward the original elements and frames without copying the scene or changing damage history.
#[repr(transparent)]
#[derive(TransparentWrapper)]
struct PassElement<E>(E);

impl<E: Element> Element for PassElement<E> {
    fn id(&self) -> &Id {
        self.0.id()
    }
    fn current_commit(&self) -> CommitCounter {
        self.0.current_commit()
    }
    fn src(&self) -> Rectangle<f64, Buffer> {
        self.0.src()
    }
    fn transform(&self) -> Transform {
        self.0.transform()
    }
    fn location(&self, scale: Scale<f64>) -> Point<i32, Physical> {
        self.0.location(scale)
    }
    fn geometry(&self, scale: Scale<f64>) -> Rectangle<i32, Physical> {
        self.0.geometry(scale)
    }
    fn damage_since(
        &self,
        scale: Scale<f64>,
        commit: Option<CommitCounter>,
    ) -> DamageSet<i32, Physical> {
        self.0.damage_since(scale, commit)
    }
    fn opaque_regions(&self, scale: Scale<f64>) -> OpaqueRegions<i32, Physical> {
        self.0.opaque_regions(scale)
    }
    fn alpha(&self) -> f32 {
        self.0.alpha()
    }
    fn kind(&self) -> Kind {
        self.0.kind()
    }
    fn is_framebuffer_effect(&self) -> bool {
        self.0.is_framebuffer_effect()
    }
    fn framebuffer_effect_margin(&self, scale: Scale<f64>) -> i32 {
        self.0.framebuffer_effect_margin(scale)
    }
    fn scanout_color_transform(&self) -> Option<PlaneColorTransform> {
        self.0.scanout_color_transform()
    }
    fn presentation_mode(&self) -> PresentationMode {
        self.0.presentation_mode()
    }
}

impl<R: Renderer, F: FnMut(&mut R), E: RenderElement<R>> RenderElement<OnRender<'_, R, F>>
    for PassElement<E>
{
    fn draw(
        &self,
        frame: &mut R::Frame<'_, '_>,
        src: Rectangle<f64, Buffer>,
        dst: Rectangle<i32, Physical>,
        damage: &[Rectangle<i32, Physical>],
        opaque: &[Rectangle<i32, Physical>],
        cache: Option<&UserDataMap>,
    ) -> Result<(), R::Error> {
        self.0.draw(frame, src, dst, damage, opaque, cache)
    }
    fn capture_framebuffer(
        &self,
        frame: &mut R::Frame<'_, '_>,
        src: Rectangle<f64, Buffer>,
        dst: Rectangle<i32, Physical>,
        cache: &UserDataMap,
    ) -> Result<(), R::Error> {
        self.0.capture_framebuffer(frame, src, dst, cache)
    }
}

#[cfg(test)]
mod tests {
    use smithay::backend::allocator::Fourcc;
    use smithay::backend::renderer::element::solid::SolidColorRenderElement;
    use smithay::backend::renderer::pixman::PixmanRenderer;
    use smithay::backend::renderer::{Bind as _, Offscreen as _};

    use super::*;

    #[test]
    fn undamaged_primary_does_not_start_a_timing_pass() {
        let mut renderer = PixmanRenderer::new().unwrap();
        let mut buffer = renderer
            .create_buffer(Fourcc::Argb8888, (32, 32).into())
            .unwrap();
        let mut fb = renderer.bind(&mut buffer).unwrap();
        let mut tracker = OutputDamageTracker::new((32, 32), 1., Transform::Normal);
        let mut calls = 0;
        for (age, expected_damage) in [(0, true), (1, false), (1, false), (0, true)] {
            let result = render_output::<_, SolidColorRenderElement>(
                &mut tracker,
                &mut renderer,
                &mut fb,
                age,
                &[],
                Color32F::BLACK,
                None,
                &mut |_| calls += 1,
            )
            .unwrap();
            assert_eq!(result.damage.is_some(), expected_damage);
        }
        assert_eq!(calls, 2);
    }
}
