use std::mem;

use anyhow::{ensure, Context as _};
use smithay::backend::allocator::Fourcc;
use smithay::backend::renderer::damage::OutputDamageTracker;
use smithay::backend::renderer::element::{Id, RenderElementStates};
use smithay::backend::renderer::gles::{GlesFrame, GlesRenderer, GlesTexture};
use smithay::backend::renderer::utils::CommitCounter;
use smithay::backend::renderer::{
    Bind as _, Color32F, ContextId, FrameContext as _, Offscreen as _, Renderer as _, Texture,
};
use smithay::utils::{Buffer, Logical, Physical, Scale, Size, Transform};

use crate::niri::OutputRenderElements;
use crate::render_helpers::blur::{Blur, BlurOptions};
use crate::render_helpers::color_pipeline::LinearSceneKey;

const MAX_EFFECT_SLOTS: usize = 2;

#[derive(Debug)]
pub struct EffectBuffer {
    /// Fallback id when no offscreen slot has been prepared yet.
    id: Id,

    /// Size of the effect buffer.
    size: Size<i32, Buffer>,
    /// Scale of the effect buffer.
    scale: Scale<f64>,
    /// Options for blurring.
    blur_options: BlurOptions,

    /// Elements to be rendered on demand.
    elements: Elements,
    /// Whether the most recently prepared `elements` batch was non-empty.
    had_elements: bool,
    /// Up to 2 cached offscreen buffers in MRU order (index 0 is most recently used) so live HDR
    /// rendering and concurrent SDR capture/screencast each retain their own cached FP16 texture
    /// and blur pyramid.
    offscreens: Vec<Offscreen>,

    /// Fallback commit counter before any slot is created.
    commit_counter: CommitCounter,
}

#[derive(Debug)]
enum Elements {
    /// Contents remain unchanged.
    Unchanged(
        // Storage to avoid reallocating it every time.
        Vec<OutputRenderElements<GlesRenderer>>,
    ),
    /// New contents, need to check damage and render.
    New(Vec<OutputRenderElements<GlesRenderer>>),
}

#[derive(Debug)]
struct Offscreen {
    /// Unique element ID for this cached slot.
    id: Id,
    /// The texture with the offscreen contents.
    texture: GlesTexture,
    /// Id of the renderer context that the texture comes from.
    renderer_context_id: ContextId<GlesTexture>,
    /// Scale of the texture.
    scale: Scale<f64>,
    /// Linear pipeline color key active when rendered (`None` for non-linear SDR).
    color_key: Option<LinearSceneKey>,
    /// Damage tracker for drawing to the texture.
    damage: OutputDamageTracker,
    /// Render element states from the last render into the offscreen.
    states: RenderElementStates,
    /// Per-slot blurring program & intermediate pyramid textures.
    blur: Option<Blur>,
    /// Rendered blurred version of the texture.
    ///
    /// When texture needs to be reblurred, this field must be reset to `None`.
    blurred: Option<GlesTexture>,
    /// Commit counter tracking both original and blurred texture changes for this slot.
    commit_counter: CommitCounter,
}

impl Default for Elements {
    fn default() -> Self {
        Self::Unchanged(Vec::new())
    }
}

impl EffectBuffer {
    pub fn new() -> Self {
        Self {
            id: Id::new(),
            size: Size::default(),
            scale: Scale::from(1.),
            blur_options: BlurOptions::default(),
            elements: Elements::default(),
            had_elements: false,
            offscreens: Vec::new(),
            commit_counter: CommitCounter::default(),
        }
    }

    pub fn id(&self) -> &Id {
        self.offscreens.first().map(|o| &o.id).unwrap_or(&self.id)
    }

    pub fn id_for(&self, color_key: &Option<LinearSceneKey>) -> Id {
        self.offscreens
            .iter()
            .find(|o| o.color_key == *color_key)
            .map(|o| o.id.clone())
            .unwrap_or_else(|| self.id().clone())
    }

    pub fn commit(&self) -> CommitCounter {
        self.offscreens
            .first()
            .map(|o| o.commit_counter)
            .unwrap_or(self.commit_counter)
    }

    pub fn commit_for(&self, color_key: &Option<LinearSceneKey>) -> CommitCounter {
        self.offscreens
            .iter()
            .find(|o| o.color_key == *color_key)
            .map(|o| o.commit_counter)
            .unwrap_or_else(|| self.commit())
    }

    pub fn buffer_size(&self) -> Size<i32, Buffer> {
        self.size
    }

    pub fn logical_size(&self) -> Size<f64, Logical> {
        self.size.to_f64().to_logical(self.scale, Transform::Normal)
    }

    pub fn scale(&self) -> Scale<f64> {
        self.scale
    }

    pub fn has_elements(&self) -> bool {
        match &self.elements {
            Elements::New(elements) => !elements.is_empty(),
            Elements::Unchanged(_) => self.had_elements,
        }
    }

    pub fn render_element_states(&self) -> Option<&RenderElementStates> {
        self.offscreens.first().map(|o| &o.states)
    }

    pub fn update_size(&mut self, size: Size<i32, Physical>, scale: Scale<f64>) {
        self.size = size.to_logical(1).to_buffer(1, Transform::Normal);
        self.scale = scale;
    }

    pub fn update_blur_options(&mut self, options: BlurOptions) {
        if self.blur_options == options {
            return;
        }

        self.blur_options = options;

        for offscreen in &mut self.offscreens {
            if offscreen.blurred.is_some() {
                offscreen.blurred = None;
                offscreen.commit_counter.increment();
            }
        }
    }

    pub fn elements(&mut self) -> &mut Vec<OutputRenderElements<GlesRenderer>> {
        // Assume we're going to insert new elements, switch to New.
        match mem::take(&mut self.elements) {
            Elements::Unchanged(elements) | Elements::New(elements) => {
                self.elements = Elements::New(elements);
            }
        }
        let Elements::New(elements) = &mut self.elements else {
            unreachable!();
        };
        elements
    }

    pub fn prepare(&mut self, renderer: &mut GlesRenderer, blur: bool) -> bool {
        if let Err(err) = self.prepare_offscreen(renderer) {
            warn!("error preparing offscreen: {err:?}");
            return false;
        };

        if blur {
            if let Err(err) = self.prepare_blur(renderer) {
                warn!("error preparing blur: {err:?}");
                return false;
            }
        }

        true
    }

    fn prepare_offscreen(&mut self, renderer: &mut GlesRenderer) -> anyhow::Result<()> {
        let _span = tracy_client::span!("EffectBuffer::prepare_offscreen");

        let desired_color_key = LinearSceneKey::from_renderer(renderer);
        let desired_format = if desired_color_key.is_some() {
            Fourcc::Abgr16161616f
        } else {
            Fourcc::Abgr8888
        };

        // Look up an existing cached slot matching the desired color key.
        let size_string;
        let mut reason = "";
        let mut reused_slot = false;
        if let Some(idx) = self
            .offscreens
            .iter()
            .position(|o| o.color_key == desired_color_key)
        {
            let old_size = self.offscreens[idx].texture.size();
            if old_size != self.size {
                size_string = format!(
                    "size changed from {} × {} to {} × {}",
                    old_size.w, old_size.h, self.size.w, self.size.h
                );
                reason = &size_string;
                self.offscreens.remove(idx);
            } else if self.offscreens[idx].texture.format() != Some(desired_format) {
                reason = "format changed";
                self.offscreens.remove(idx);
            } else if !self.offscreens[idx].texture.is_unique_reference() {
                reason = "not unique";
                self.offscreens.remove(idx);
            } else if self.offscreens[idx].renderer_context_id != renderer.context_id() {
                reason = "renderer id changed";
                self.offscreens.remove(idx);
            } else {
                if idx != 0 {
                    let slot = self.offscreens.remove(idx);
                    self.offscreens.insert(0, slot);
                }
                reused_slot = true;
            }
        } else if self.offscreens.is_empty() {
            reason = "first render";
        } else {
            reason = "color space changed";
        }

        let offscreen = if reused_slot {
            &mut self.offscreens[0]
        } else {
            trace!("creating new offscreen texture: {reason}");
            let span = tracy_client::span!("creating effect offscreen texture");
            span.emit_text(reason);

            let texture: GlesTexture = renderer
                .create_buffer(desired_format, self.size)
                .or_else(|_| renderer.create_buffer(Fourcc::Abgr8888, self.size))
                .context("error creating texture")?;

            let buffer_size = self.size.to_logical(1, Transform::Normal).to_physical(1);
            let damage = OutputDamageTracker::new(buffer_size, self.scale, Transform::Normal);

            while self.offscreens.len() >= MAX_EFFECT_SLOTS {
                self.offscreens.pop();
            }
            self.offscreens.insert(
                0,
                Offscreen {
                    id: Id::new(),
                    texture,
                    renderer_context_id: renderer.context_id(),
                    scale: self.scale,
                    color_key: desired_color_key,
                    damage,
                    states: RenderElementStates::default(),
                    blur: None,
                    blurred: None,
                    commit_counter: CommitCounter::default(),
                },
            );
            &mut self.offscreens[0]
        };

        // Recreate the damage tracker if the scale changes. We already recreate it for buffer size
        // changes, and transform is always Normal.
        if offscreen.scale != self.scale {
            offscreen.scale = self.scale;

            trace!("recreating damage tracker due to scale change");
            let buffer_size = self.size.to_logical(1, Transform::Normal).to_physical(1);
            offscreen.damage = OutputDamageTracker::new(buffer_size, self.scale, Transform::Normal);

            offscreen.commit_counter.increment();
            offscreen.blurred = None;
        }

        // Render the elements if any.
        let mut elements = match mem::take(&mut self.elements) {
            Elements::New(elements) => elements,
            x @ Elements::Unchanged(_) => {
                // No redrawing necessary.
                self.elements = x;
                return Ok(());
            }
        };

        let res = {
            let mut target = renderer
                .bind(&mut offscreen.texture)
                .context("error binding texture")?;
            offscreen
                .damage
                .render_output(renderer, &mut target, 1, &elements, Color32F::TRANSPARENT)
                .context("error rendering")?
        };

        offscreen.states = res.states;

        if res.damage.is_some() {
            offscreen.commit_counter.increment();

            // Original texture changed; reset the blurred texture.
            offscreen.blurred = None;
        }

        // Clear and put the storage back.
        self.had_elements = !elements.is_empty();
        elements.clear();
        self.elements = Elements::Unchanged(elements);

        Ok(())
    }

    fn prepare_blur(&mut self, renderer: &mut GlesRenderer) -> anyhow::Result<()> {
        let offscreen = self.offscreens.first_mut().context("missing offscreen")?;
        if offscreen.blurred.is_some() {
            // Already rendered.
            return Ok(());
        }

        if let Some(blur) = &offscreen.blur {
            if blur.context_id() != renderer.context_id() {
                debug!("recreating blur: renderer changed");
                offscreen.blur = None;
            }
        }

        let blur = if let Some(blur) = &mut offscreen.blur {
            blur
        } else {
            let Some(blur) = Blur::new(renderer) else {
                // Missing blur shader.
                return Ok(());
            };
            offscreen.blur.insert(blur)
        };

        ensure!(
            offscreen.renderer_context_id == renderer.context_id(),
            "wrong renderer context id"
        );

        blur.prepare_textures(
            |fourcc, size| renderer.create_buffer(fourcc, size),
            &offscreen.texture,
            self.blur_options,
        )
        .context("error preparing blur textures")?;

        Ok(())
    }

    pub fn render(&mut self, frame: &mut GlesFrame, blur: bool) -> anyhow::Result<GlesTexture> {
        let color_key = LinearSceneKey::from_frame(frame);
        let idx = self
            .offscreens
            .iter()
            .position(|o| o.color_key == color_key)
            .unwrap_or(0);
        let offscreen = self
            .offscreens
            .get_mut(idx)
            .context("offscreen is missing")?;

        if !blur {
            return Ok(offscreen.texture.clone());
        }

        let texture = if let Some(texture) = &offscreen.blurred {
            texture.clone()
        } else {
            let blur = offscreen.blur.as_mut().context("blur is missing")?;
            let mut guard = frame.renderer();
            let renderer = guard.as_mut();
            let blurred = blur
                .render(renderer, &offscreen.texture, self.blur_options)
                .context("error rendering blur")?;
            offscreen.blurred.insert(blurred).clone()
        };

        Ok(texture)
    }

    #[cfg(test)]
    pub(crate) fn cached_slot_count(&self) -> usize {
        self.offscreens.len()
    }
}
