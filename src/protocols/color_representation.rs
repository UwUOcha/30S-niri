use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use smithay::backend::allocator::dmabuf::{
    is_yuv_format, ChromaSiting, YuvColorSpace, YuvConversionHints, YuvRange,
};
use smithay::backend::allocator::Buffer as _;
use smithay::backend::renderer::utils::RendererSurfaceStateUserData;

use smithay::reexports::wayland_protocols::wp::color_representation::v1::server::{
    wp_color_representation_manager_v1::{self, WpColorRepresentationManagerV1},
    wp_color_representation_surface_v1::{self, WpColorRepresentationSurfaceV1},
};
use smithay::reexports::wayland_server::backend::ClientId;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::reexports::wayland_server::{
    Client, DataInit, Dispatch, DisplayHandle, GlobalDispatch, New, Resource, WEnum, Weak,
};
use smithay::wayland::compositor::{
    with_states, BufferAssignment, Cacheable, SurfaceAttributes, SurfaceData,
};
use smithay::wayland::dmabuf::get_dmabuf;
use smithay::wayland::{Dispatch2, GlobalDispatch2};

use crate::color::{
    AlphaMode, ChromaLocation, ColorCoefficients, ColorRange, ColorRepresentation,
    SurfaceColorState,
};
use crate::protocols::color_management::get_surface_color_management;
use crate::protocols::EmptyData;

const VERSION: u32 = 1;

/// Double-buffered `wp_color_representation_surface_v1` state committed onto a `wl_surface`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ColorRepresentationSurfaceCachedState {
    pub representation: ColorRepresentation,
}

impl Cacheable for ColorRepresentationSurfaceCachedState {
    fn commit(&mut self, _dh: &DisplayHandle) -> Self {
        *self
    }

    fn merge_into(self, into: &mut Self, _dh: &DisplayHandle) {
        *into = self;
    }
}

#[derive(Default)]
struct ColorRepresentationExistsMarker(Mutex<bool>);

pub struct ColorRepresentationManagerState;

pub struct ColorRepresentationGlobalData;

impl ColorRepresentationManagerState {
    pub fn new<D>(display: &DisplayHandle) -> Self
    where
        D: GlobalDispatch<WpColorRepresentationManagerV1, ColorRepresentationGlobalData>
            + Dispatch<WpColorRepresentationManagerV1, EmptyData>
            + 'static,
    {
        display.create_global::<D, WpColorRepresentationManagerV1, _>(
            VERSION,
            ColorRepresentationGlobalData,
        );
        Self
    }
}

pub struct ColorRepresentationSurfaceData {
    surface: Weak<WlSurface>,
    owns_surface: bool,
}

/// Reads the full committed color state (color-management + color-representation) of a surface.
pub fn get_surface_color_state(states: &SurfaceData) -> SurfaceColorState {
    let cm = get_surface_color_management(states);
    let representation = if states
        .cached_state
        .has::<ColorRepresentationSurfaceCachedState>()
    {
        states
            .cached_state
            .get::<ColorRepresentationSurfaceCachedState>()
            .current()
            .representation
    } else {
        ColorRepresentation::default()
    };

    SurfaceColorState {
        image_description: cm.image_description,
        render_intent: cm.render_intent,
        representation,
        yuv_buffer: surface_has_yuv_buffer(states),
    }
}

/// Whether the surface's current buffer is a YCbCr dmabuf, updated on every applied commit.
#[derive(Default)]
struct YuvBufferMarker(AtomicBool);

fn surface_has_yuv_buffer(states: &SurfaceData) -> bool {
    states
        .data_map
        .get::<YuvBufferMarker>()
        .is_some_and(|marker| marker.0.load(Ordering::Relaxed))
}

/// EGL import hints realizing `rep` for a YCbCr buffer.
///
/// With identity coefficients (no color-representation, or a client that left them unset)
/// nothing is hinted and the driver default applies, as it did before this protocol.
pub fn yuv_conversion_hints(rep: &ColorRepresentation) -> YuvConversionHints {
    let color_space = match rep.coefficients {
        ColorCoefficients::Bt601 => YuvColorSpace::Bt601,
        ColorCoefficients::Bt709 => YuvColorSpace::Bt709,
        ColorCoefficients::Bt2020 => YuvColorSpace::Bt2020,
        // Not advertised, so a client cannot set them; Identity means "no YCbCr matrix given".
        _ => return YuvConversionHints::default(),
    };

    let range = match rep.range {
        ColorRange::Full => YuvRange::Full,
        ColorRange::Limited => YuvRange::Limited,
    };

    // ITU-T H.273 chroma sample location types. EGL only knows co-sited and midpoint, so the
    // bottom-sited types 4 and 5 use the nearest of the two vertically.
    use ChromaSiting::{Cosited, Midpoint};
    let (horizontal, vertical) = match rep.chroma_location {
        ChromaLocation::None => (None, None),
        ChromaLocation::Type0 => (Some(Cosited), Some(Midpoint)),
        ChromaLocation::Type1 => (Some(Midpoint), Some(Midpoint)),
        ChromaLocation::Type2 => (Some(Cosited), Some(Cosited)),
        ChromaLocation::Type3 => (Some(Midpoint), Some(Cosited)),
        ChromaLocation::Type4 => (Some(Cosited), Some(Midpoint)),
        ChromaLocation::Type5 => (Some(Midpoint), Some(Midpoint)),
    };

    YuvConversionHints {
        color_space: Some(color_space),
        range: Some(range),
        chroma_siting_horizontal: horizontal,
        chroma_siting_vertical: vertical,
    }
}

/// Tags the surface's newly applied buffer with how to convert it from YCbCr.
///
/// Run on each applied commit, before renderer buffer handling or EGL import. For sync
/// subsurfaces the commit callback sees the new assignment before the renderer latches it.
pub fn update_surface_yuv_state(states: &SurfaceData) {
    let dmabuf = match &states
        .cached_state
        .get::<SurfaceAttributes>()
        .current()
        .buffer
    {
        Some(BufferAssignment::NewBuffer(buffer)) => get_dmabuf(buffer).ok().cloned(),
        Some(BufferAssignment::Removed) => None,
        // A color-representation commit need not attach a buffer.
        None => states
            .data_map
            .get::<RendererSurfaceStateUserData>()
            .and_then(|data| get_dmabuf(data.lock().unwrap().buffer()?).ok().cloned()),
    };
    let yuv_dmabuf = dmabuf.filter(|b| is_yuv_format(b.format().code));

    let marker = states
        .data_map
        .get_or_insert_threadsafe(YuvBufferMarker::default);
    marker.0.store(yuv_dmabuf.is_some(), Ordering::Relaxed);

    if let Some(dmabuf) = yuv_dmabuf {
        let representation = if states
            .cached_state
            .has::<ColorRepresentationSurfaceCachedState>()
        {
            states
                .cached_state
                .get::<ColorRepresentationSurfaceCachedState>()
                .current()
                .representation
        } else {
            ColorRepresentation::default()
        };
        dmabuf.set_yuv_conversion_hints(yuv_conversion_hints(&representation));
    }
}

impl<D> GlobalDispatch2<WpColorRepresentationManagerV1, D> for ColorRepresentationGlobalData
where
    D: Dispatch<WpColorRepresentationManagerV1, EmptyData> + 'static,
{
    fn bind(
        &self,
        _state: &mut D,
        _handle: &DisplayHandle,
        _client: &Client,
        manager: New<WpColorRepresentationManagerV1>,
        data_init: &mut DataInit<'_, D>,
    ) {
        let mgr = data_init.init(manager, EmptyData);
        mgr.supported_alpha_mode(
            wp_color_representation_surface_v1::AlphaMode::PremultipliedElectrical,
        );
        mgr.supported_alpha_mode(
            wp_color_representation_surface_v1::AlphaMode::PremultipliedOptical,
        );
        mgr.supported_alpha_mode(wp_color_representation_surface_v1::AlphaMode::Straight);

        // Identity is the RGB case and is applied in the color shader. The YCbCr matrices are
        // applied by the driver when a YCbCr dmabuf is imported (EGL YUV hints).
        for coefficients in [
            wp_color_representation_surface_v1::Coefficients::Identity,
            wp_color_representation_surface_v1::Coefficients::Bt601,
            wp_color_representation_surface_v1::Coefficients::Bt709,
            wp_color_representation_surface_v1::Coefficients::Bt2020,
        ] {
            for range in [
                wp_color_representation_surface_v1::Range::Full,
                wp_color_representation_surface_v1::Range::Limited,
            ] {
                mgr.supported_coefficients_and_ranges(coefficients, range);
            }
        }

        mgr.done();
    }
}

impl<D> Dispatch2<WpColorRepresentationManagerV1, D> for EmptyData
where
    D: Dispatch<WpColorRepresentationSurfaceV1, ColorRepresentationSurfaceData> + 'static,
{
    fn request(
        &self,
        _state: &mut D,
        _client: &Client,
        resource: &WpColorRepresentationManagerV1,
        request: wp_color_representation_manager_v1::Request,
        _dhandle: &DisplayHandle,
        data_init: &mut DataInit<'_, D>,
    ) {
        match request {
            wp_color_representation_manager_v1::Request::Destroy => {}
            wp_color_representation_manager_v1::Request::GetSurface { id, surface } => {
                let already_exists = with_states(&surface, |states| {
                    let marker = states
                        .data_map
                        .get_or_insert_threadsafe(ColorRepresentationExistsMarker::default);
                    let mut exists = marker.0.lock().unwrap();
                    if *exists {
                        true
                    } else {
                        *exists = true;
                        false
                    }
                });

                if already_exists {
                    let _ = data_init.init(
                        id,
                        ColorRepresentationSurfaceData {
                            surface: surface.downgrade(),
                            owns_surface: false,
                        },
                    );
                    resource.post_error(
                        wp_color_representation_manager_v1::Error::SurfaceExists,
                        "wp_color_representation_surface_v1 already exists for this wl_surface",
                    );
                } else {
                    let _ = data_init.init(
                        id,
                        ColorRepresentationSurfaceData {
                            surface: surface.downgrade(),
                            owns_surface: true,
                        },
                    );
                }
            }
            _ => unreachable!(),
        }
    }
}

impl<D> Dispatch2<WpColorRepresentationSurfaceV1, D> for ColorRepresentationSurfaceData
where
    D: 'static,
{
    fn request(
        &self,
        _state: &mut D,
        _client: &Client,
        resource: &WpColorRepresentationSurfaceV1,
        request: wp_color_representation_surface_v1::Request,
        _dhandle: &DisplayHandle,
        _data_init: &mut DataInit<'_, D>,
    ) {
        match request {
            wp_color_representation_surface_v1::Request::Destroy => {
                if self.owns_surface {
                    if let Ok(surface) = self.surface.upgrade() {
                        with_states(&surface, |states| {
                            let mut cached = states
                                .cached_state
                                .get::<ColorRepresentationSurfaceCachedState>();
                            cached.pending().representation = ColorRepresentation::default();
                        });
                    }
                }
            }
            wp_color_representation_surface_v1::Request::SetAlphaMode { alpha_mode } => {
                let Ok(surface) = self.surface.upgrade() else {
                    resource.post_error(
                        wp_color_representation_surface_v1::Error::Inert,
                        "wl_surface has been destroyed",
                    );
                    return;
                };

                let mode = match alpha_mode {
                    WEnum::Value(
                        wp_color_representation_surface_v1::AlphaMode::PremultipliedElectrical,
                    ) => AlphaMode::PremultipliedElectrical,
                    WEnum::Value(
                        wp_color_representation_surface_v1::AlphaMode::PremultipliedOptical,
                    ) => AlphaMode::PremultipliedOptical,
                    WEnum::Value(wp_color_representation_surface_v1::AlphaMode::Straight) => {
                        AlphaMode::Straight
                    }
                    _ => {
                        resource.post_error(
                            wp_color_representation_surface_v1::Error::AlphaMode,
                            "unsupported alpha mode",
                        );
                        return;
                    }
                };

                with_states(&surface, |states| {
                    let mut cached = states
                        .cached_state
                        .get::<ColorRepresentationSurfaceCachedState>();
                    cached.pending().representation.alpha_mode = mode;
                });
            }
            wp_color_representation_surface_v1::Request::SetCoefficientsAndRange {
                coefficients,
                range,
            } => {
                let Ok(surface) = self.surface.upgrade() else {
                    resource.post_error(
                        wp_color_representation_surface_v1::Error::Inert,
                        "wl_surface has been destroyed",
                    );
                    return;
                };

                let coeffs = match coefficients {
                    WEnum::Value(wp_color_representation_surface_v1::Coefficients::Identity) => {
                        ColorCoefficients::Identity
                    }
                    WEnum::Value(wp_color_representation_surface_v1::Coefficients::Bt601) => {
                        ColorCoefficients::Bt601
                    }
                    WEnum::Value(wp_color_representation_surface_v1::Coefficients::Bt709) => {
                        ColorCoefficients::Bt709
                    }
                    WEnum::Value(wp_color_representation_surface_v1::Coefficients::Bt2020) => {
                        ColorCoefficients::Bt2020
                    }
                    _ => {
                        resource.post_error(
                            wp_color_representation_surface_v1::Error::Coefficients,
                            "unsupported color coefficients",
                        );
                        return;
                    }
                };

                let range = match range {
                    WEnum::Value(wp_color_representation_surface_v1::Range::Full) => {
                        ColorRange::Full
                    }
                    WEnum::Value(wp_color_representation_surface_v1::Range::Limited) => {
                        ColorRange::Limited
                    }
                    _ => {
                        resource.post_error(
                            wp_color_representation_surface_v1::Error::Coefficients,
                            "unsupported color range",
                        );
                        return;
                    }
                };

                with_states(&surface, |states| {
                    let mut cached = states
                        .cached_state
                        .get::<ColorRepresentationSurfaceCachedState>();
                    let pending = &mut cached.pending().representation;
                    pending.coefficients = coeffs;
                    pending.range = range;
                });
            }
            wp_color_representation_surface_v1::Request::SetChromaLocation { chroma_location } => {
                let Ok(surface) = self.surface.upgrade() else {
                    resource.post_error(
                        wp_color_representation_surface_v1::Error::Inert,
                        "wl_surface has been destroyed",
                    );
                    return;
                };

                let loc = match chroma_location {
                    WEnum::Value(wp_color_representation_surface_v1::ChromaLocation::Type0) => {
                        ChromaLocation::Type0
                    }
                    WEnum::Value(wp_color_representation_surface_v1::ChromaLocation::Type1) => {
                        ChromaLocation::Type1
                    }
                    WEnum::Value(wp_color_representation_surface_v1::ChromaLocation::Type2) => {
                        ChromaLocation::Type2
                    }
                    WEnum::Value(wp_color_representation_surface_v1::ChromaLocation::Type3) => {
                        ChromaLocation::Type3
                    }
                    WEnum::Value(wp_color_representation_surface_v1::ChromaLocation::Type4) => {
                        ChromaLocation::Type4
                    }
                    WEnum::Value(wp_color_representation_surface_v1::ChromaLocation::Type5) => {
                        ChromaLocation::Type5
                    }
                    _ => {
                        resource.post_error(
                            wp_color_representation_surface_v1::Error::ChromaLocation,
                            "invalid chroma location",
                        );
                        return;
                    }
                };

                with_states(&surface, |states| {
                    let mut cached = states
                        .cached_state
                        .get::<ColorRepresentationSurfaceCachedState>();
                    cached.pending().representation.chroma_location = loc;
                });
            }
            _ => unreachable!(),
        }
    }

    fn destroyed(
        &self,
        _state: &mut D,
        _client: ClientId,
        _resource: &WpColorRepresentationSurfaceV1,
    ) {
        if self.owns_surface {
            if let Ok(surface) = self.surface.upgrade() {
                with_states(&surface, |states| {
                    if let Some(marker) = states.data_map.get::<ColorRepresentationExistsMarker>() {
                        *marker.0.lock().unwrap() = false;
                    }
                    let mut cached = states
                        .cached_state
                        .get::<ColorRepresentationSurfaceCachedState>();
                    cached.pending().representation = ColorRepresentation::default();
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ycbcr_hints_follow_the_representation() {
        assert_eq!(
            yuv_conversion_hints(&ColorRepresentation::default()),
            YuvConversionHints::default(),
            "no representation keeps the driver default"
        );

        let hints = yuv_conversion_hints(&ColorRepresentation {
            coefficients: ColorCoefficients::Bt2020,
            range: ColorRange::Full,
            chroma_location: ChromaLocation::Type2,
            ..Default::default()
        });
        assert_eq!(hints.color_space, Some(YuvColorSpace::Bt2020));
        assert_eq!(hints.range, Some(YuvRange::Full));
        assert_eq!(hints.chroma_siting_horizontal, Some(ChromaSiting::Cosited));
        assert_eq!(hints.chroma_siting_vertical, Some(ChromaSiting::Cosited));

        // H.273 type 0 (MPEG-2/H.264 default): left co-sited, vertically centered.
        let hints = yuv_conversion_hints(&ColorRepresentation {
            coefficients: ColorCoefficients::Bt709,
            range: ColorRange::Limited,
            chroma_location: ChromaLocation::Type0,
            ..Default::default()
        });
        assert_eq!(hints.color_space, Some(YuvColorSpace::Bt709));
        assert_eq!(hints.range, Some(YuvRange::Limited));
        assert_eq!(hints.chroma_siting_horizontal, Some(ChromaSiting::Cosited));
        assert_eq!(hints.chroma_siting_vertical, Some(ChromaSiting::Midpoint));
    }
}
