use smithay::backend::renderer::element::{Element, Id, Kind, RenderElement, UnderlyingStorage};
use smithay::backend::renderer::gles::{GlesError, GlesFrame, GlesRenderer, GlesTexture};
use smithay::backend::renderer::utils::{CommitCounter, DamageSet, OpaqueRegions};
use smithay::backend::renderer::Frame as _;
use smithay::utils::user_data::UserDataMap;
use smithay::utils::{Buffer, Physical, Rectangle, Scale, Transform};

use super::color_pipeline::{finalize_color_uniforms, LinearSceneKey};
use super::renderer::AsGlesFrame;
use super::shaders::Shaders;
use super::texture::TextureRenderElement;
use crate::backend::tty::{TtyFrame, TtyRenderer, TtyRendererError};
use crate::color::{FinalizeShaderColorParams, OutputColorState};

/// Wrapper for a texture from the primary GPU for rendering with the primary GPU.
#[derive(Debug, Clone)]
pub struct PrimaryGpuTextureRenderElement(pub TextureRenderElement<GlesTexture>);

impl Element for PrimaryGpuTextureRenderElement {
    fn id(&self) -> &Id {
        self.0.id()
    }

    fn current_commit(&self) -> CommitCounter {
        self.0.current_commit()
    }

    fn geometry(&self, scale: Scale<f64>) -> Rectangle<i32, Physical> {
        self.0.geometry(scale)
    }

    fn transform(&self) -> Transform {
        self.0.transform()
    }

    fn src(&self) -> Rectangle<f64, Buffer> {
        self.0.src()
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
}

impl RenderElement<GlesRenderer> for PrimaryGpuTextureRenderElement {
    fn draw(
        &self,
        frame: &mut GlesFrame<'_, '_>,
        src: Rectangle<f64, Buffer>,
        dst: Rectangle<i32, Physical>,
        damage: &[Rectangle<i32, Physical>],
        opaque_regions: &[Rectangle<i32, Physical>],
        cache: Option<&UserDataMap>,
    ) -> Result<(), GlesError> {
        let gles_frame = frame.as_gles_frame();

        if let Some(linear_scene) = self.0.buffer().linear_scene() {
            if gles_frame.context_id() != *self.0.buffer().renderer_context_id() {
                warn!("trying to render texture from different renderer");
                return Ok(());
            }

            if gles_frame.is_color_pipeline_active() {
                if LinearSceneKey::from_frame(gles_frame).as_ref() == Some(&linear_scene.key) {
                    let passthrough = gles_frame.passthrough_tex_program();
                    return gles_frame.render_texture_from_to(
                        self.0.buffer().texture(),
                        src,
                        dst,
                        damage,
                        opaque_regions,
                        self.0.buffer().texture_transform(),
                        self.0.alpha(),
                        Some(&passthrough),
                        &[],
                    );
                }
            } else if let Some(finalize_program) =
                Shaders::get_from_frame(gles_frame).color_finalize.clone()
            {
                let mut sdr = OutputColorState::new_sdr(linear_scene.sdr_eotf, 8);
                sdr.dithering = linear_scene.dithering;
                let fin_params = FinalizeShaderColorParams::from_output(&sdr, 0);
                let fin_uniforms = finalize_color_uniforms(&fin_params);
                return gles_frame.render_texture_from_to(
                    self.0.buffer().texture(),
                    src,
                    dst,
                    damage,
                    opaque_regions,
                    self.0.buffer().texture_transform(),
                    self.0.alpha(),
                    Some(&finalize_program),
                    &fin_uniforms,
                );
            }
        }

        RenderElement::<GlesRenderer>::draw(
            &self.0,
            gles_frame,
            src,
            dst,
            damage,
            opaque_regions,
            cache,
        )?;
        Ok(())
    }

    fn underlying_storage(&self, _renderer: &mut GlesRenderer) -> Option<UnderlyingStorage<'_>> {
        // If scanout for things other than Wayland buffers is implemented, this will need to take
        // the target GPU into account.
        None
    }
}

impl<'render> RenderElement<TtyRenderer<'render>> for PrimaryGpuTextureRenderElement {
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
            &self.0,
            gles_frame,
            src,
            dst,
            damage,
            opaque_regions,
            cache,
        )?;
        Ok(())
    }

    fn underlying_storage(
        &self,
        _renderer: &mut TtyRenderer<'render>,
    ) -> Option<UnderlyingStorage<'_>> {
        // If scanout for things other than Wayland buffers is implemented, this will need to take
        // the target GPU into account.
        None
    }
}
