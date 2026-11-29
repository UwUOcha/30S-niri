use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use smithay::output::{Output, WeakOutput};
use smithay::reexports::wayland_protocols::wp::color_management::v1::server::{
    wp_color_management_output_v1::{self, WpColorManagementOutputV1},
    wp_color_management_surface_feedback_v1::{self, WpColorManagementSurfaceFeedbackV1},
    wp_color_management_surface_v1::{self, WpColorManagementSurfaceV1},
    wp_color_manager_v1::{self, WpColorManagerV1},
    wp_image_description_creator_icc_v1::{self, WpImageDescriptionCreatorIccV1},
    wp_image_description_creator_params_v1::{self, WpImageDescriptionCreatorParamsV1},
    wp_image_description_info_v1::WpImageDescriptionInfoV1,
    wp_image_description_reference_v1::{self, WpImageDescriptionReferenceV1},
    wp_image_description_v1::{self, WpImageDescriptionV1},
};
use smithay::reexports::wayland_server::backend::ClientId;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::reexports::wayland_server::{
    Client, DataInit, Dispatch, DisplayHandle, GlobalDispatch, New, Resource, WEnum, Weak,
};
use smithay::wayland::compositor::{with_states, Cacheable, SurfaceData};
use smithay::wayland::{Dispatch2, GlobalDispatch2};

use crate::color::{
    Chromaticity, ImageDescription, ImageDescriptionId, Luminances, MasteringMetadata,
    NamedPrimaries, Primaries, RenderIntent, TransferFunction, WindowsEncoding,
};
use crate::protocols::EmptyData;

const VERSION: u32 = 3;

/// Double-buffered color-management state committed onto a `wl_surface`.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct ColorManagementSurfaceCachedState {
    pub image_description: Option<Arc<ImageDescription>>,
    pub render_intent: RenderIntent,
}

impl Cacheable for ColorManagementSurfaceCachedState {
    fn commit(&mut self, _dh: &DisplayHandle) -> Self {
        self.clone()
    }

    fn merge_into(self, into: &mut Self, _dh: &DisplayHandle) {
        *into = self;
    }
}

/// Marker in `SurfaceData::data_map` enforcing single `wp_color_management_surface_v1` per surface.
#[derive(Default)]
struct ColorSurfaceExistsMarker(Mutex<bool>);

pub trait ColorManagementHandler {
    fn color_management_state(&mut self) -> &mut ColorManagementManagerState;
    fn output_image_description(&self, output: &Output) -> Option<Arc<ImageDescription>>;
    fn preferred_image_description_for_surface(&self, surface: &WlSurface)
        -> Arc<ImageDescription>;
}

pub struct ColorManagementManagerState {
    output_objects: HashMap<Output, Vec<WpColorManagementOutputV1>>,
    surface_feedbacks: HashMap<WlSurface, Vec<WpColorManagementSurfaceFeedbackV1>>,
}

pub struct ColorManagementGlobalData;

impl ColorManagementManagerState {
    pub fn new<D>(display: &DisplayHandle) -> Self
    where
        D: GlobalDispatch<WpColorManagerV1, ColorManagementGlobalData>
            + Dispatch<WpColorManagerV1, EmptyData>
            + ColorManagementHandler
            + 'static,
    {
        display.create_global::<D, WpColorManagerV1, _>(VERSION, ColorManagementGlobalData);
        Self {
            output_objects: HashMap::new(),
            surface_feedbacks: HashMap::new(),
        }
    }

    /// Notifies all `wp_color_management_output_v1` objects bound to `output` that its image
    /// description changed, followed by `wl_output.done` per protocol spec.
    pub fn notify_output_changed(&mut self, output: &Output) {
        if let Some(objects) = self.output_objects.get_mut(output) {
            objects.retain(|obj| obj.is_alive());
            for obj in objects.iter() {
                obj.image_description_changed();
            }
        }
        // Per wp_color_management_output_v1.image_description_changed: must be followed by
        // wl_output.done across all bound wl_output instances.
        output.change_current_state(None, None, None, None);
    }

    /// Removes tracking for a disconnected output (existing objects automatically become inert
    /// via `WeakOutput`).
    pub fn output_removed(&mut self, output: &Output) {
        self.output_objects.remove(output);
    }

    /// Notifies any `wp_color_management_surface_feedback_v1` bound to `surface` if its preferred
    /// image description ID has changed since the last event sent on that feedback object.
    pub fn notify_surface_preferred_changed(
        &mut self,
        surface: &WlSurface,
        preferred: &ImageDescription,
    ) {
        let Some(feedbacks) = self.surface_feedbacks.get_mut(surface) else {
            return;
        };
        feedbacks.retain(|fb| fb.is_alive());
        let id = preferred.id;
        for fb in feedbacks.iter() {
            let data = fb.data::<ColorSurfaceFeedbackData>().unwrap();
            let mut last_id = data.last_sent_id.lock().unwrap();
            if *last_id == Some(id) {
                continue;
            }
            *last_id = Some(id);
            send_preferred_changed(fb, id);
        }
        if feedbacks.is_empty() {
            self.surface_feedbacks.remove(surface);
        }
    }

    /// Broadcasts updated preferred image descriptions to all surfaces currently registered
    /// with feedback objects, using `resolve` to look up each surface's preferred description.
    pub fn refresh_all_surface_feedbacks<F>(&mut self, mut resolve: F)
    where
        F: FnMut(&WlSurface) -> Arc<ImageDescription>,
    {
        self.surface_feedbacks.retain(|surface, feedbacks| {
            if !surface.is_alive() {
                return false;
            }
            feedbacks.retain(|fb| fb.is_alive());
            if feedbacks.is_empty() {
                return false;
            }
            let preferred = resolve(surface);
            let id = preferred.id;
            for fb in feedbacks.iter() {
                let data = fb.data::<ColorSurfaceFeedbackData>().unwrap();
                let mut last_id = data.last_sent_id.lock().unwrap();
                if *last_id == Some(id) {
                    continue;
                }
                *last_id = Some(id);
                send_preferred_changed(fb, id);
            }
            true
        });
    }

    pub fn surface_destroyed(&mut self, surface: &WlSurface) {
        self.surface_feedbacks.remove(surface);
    }
}

/// Reads the currently committed color-management state of a surface.
pub fn get_surface_color_management(states: &SurfaceData) -> ColorManagementSurfaceCachedState {
    if states
        .cached_state
        .has::<ColorManagementSurfaceCachedState>()
    {
        states
            .cached_state
            .get::<ColorManagementSurfaceCachedState>()
            .current()
            .clone()
    } else {
        ColorManagementSurfaceCachedState::default()
    }
}

fn send_image_desc_ready(obj: &WpImageDescriptionV1, id: ImageDescriptionId) {
    let raw = id.get();
    if obj.version() >= 2 {
        obj.ready2((raw >> 32) as u32, raw as u32);
    } else {
        obj.ready(raw as u32);
    }
}

fn send_preferred_changed(fb: &WpColorManagementSurfaceFeedbackV1, id: ImageDescriptionId) {
    let raw = id.get();
    if fb.version() >= 2 {
        fb.preferred_changed2((raw >> 32) as u32, raw as u32);
    } else {
        fb.preferred_changed(raw as u32);
    }
}

// --- User Data Types ---

pub struct ColorOutputData {
    output: WeakOutput,
}

pub struct ColorSurfaceData {
    surface: Weak<WlSurface>,
    owns_surface: bool,
}

pub struct ColorSurfaceFeedbackData {
    surface: Weak<WlSurface>,
    last_sent_id: Mutex<Option<ImageDescriptionId>>,
}

#[derive(Default)]
struct ParamsCreatorInner {
    tf: Option<TransferFunction>,
    primaries: Option<(Primaries, Option<NamedPrimaries>)>,
    luminances: Option<Luminances>,
    mastering_primaries: Option<Primaries>,
    mastering_luminance: Option<(f32, f32)>,
    max_cll: Option<f32>,
    max_fall: Option<f32>,
}

pub struct ParamsCreatorData {
    inner: Mutex<ParamsCreatorInner>,
}

pub struct ImageDescriptionData {
    /// `Some(desc)` when `ready` / `ready2` was sent; `None` when `failed` was sent.
    desc: Option<Arc<ImageDescription>>,
    allow_get_information: bool,
}

pub struct ImageDescriptionReferenceData {
    pub desc: Arc<ImageDescription>,
    pub allow_get_information: bool,
}

// --- Conversions ---

fn named_primaries_from_proto(p: wp_color_manager_v1::Primaries) -> NamedPrimaries {
    match p {
        wp_color_manager_v1::Primaries::Srgb => NamedPrimaries::Srgb,
        wp_color_manager_v1::Primaries::PalM => NamedPrimaries::PalM,
        wp_color_manager_v1::Primaries::Pal => NamedPrimaries::Pal,
        wp_color_manager_v1::Primaries::Ntsc => NamedPrimaries::Ntsc,
        wp_color_manager_v1::Primaries::GenericFilm => NamedPrimaries::GenericFilm,
        wp_color_manager_v1::Primaries::Bt2020 => NamedPrimaries::Bt2020,
        wp_color_manager_v1::Primaries::Cie1931Xyz => NamedPrimaries::Cie1931Xyz,
        wp_color_manager_v1::Primaries::DciP3 => NamedPrimaries::DciP3,
        wp_color_manager_v1::Primaries::DisplayP3 => NamedPrimaries::DisplayP3,
        wp_color_manager_v1::Primaries::AdobeRgb => NamedPrimaries::AdobeRgb,
        _ => NamedPrimaries::Srgb,
    }
}

fn named_primaries_to_proto(p: NamedPrimaries) -> wp_color_manager_v1::Primaries {
    match p {
        NamedPrimaries::Srgb => wp_color_manager_v1::Primaries::Srgb,
        NamedPrimaries::PalM => wp_color_manager_v1::Primaries::PalM,
        NamedPrimaries::Pal => wp_color_manager_v1::Primaries::Pal,
        NamedPrimaries::Ntsc => wp_color_manager_v1::Primaries::Ntsc,
        NamedPrimaries::GenericFilm => wp_color_manager_v1::Primaries::GenericFilm,
        NamedPrimaries::Bt2020 => wp_color_manager_v1::Primaries::Bt2020,
        NamedPrimaries::Cie1931Xyz => wp_color_manager_v1::Primaries::Cie1931Xyz,
        NamedPrimaries::DciP3 => wp_color_manager_v1::Primaries::DciP3,
        NamedPrimaries::DisplayP3 => wp_color_manager_v1::Primaries::DisplayP3,
        NamedPrimaries::AdobeRgb => wp_color_manager_v1::Primaries::AdobeRgb,
    }
}

fn tf_from_proto(
    tf: wp_color_manager_v1::TransferFunction,
    version: u32,
) -> Option<TransferFunction> {
    match tf {
        wp_color_manager_v1::TransferFunction::Bt1886 => Some(TransferFunction::Bt1886),
        wp_color_manager_v1::TransferFunction::Gamma22 => Some(TransferFunction::Gamma22),
        wp_color_manager_v1::TransferFunction::Gamma28 => Some(TransferFunction::Gamma28),
        wp_color_manager_v1::TransferFunction::St240 => Some(TransferFunction::St240),
        wp_color_manager_v1::TransferFunction::ExtLinear => Some(TransferFunction::ExtLinear),
        wp_color_manager_v1::TransferFunction::Log100 => Some(TransferFunction::Log100),
        wp_color_manager_v1::TransferFunction::Log316 => Some(TransferFunction::Log316),
        wp_color_manager_v1::TransferFunction::Xvycc => Some(TransferFunction::Xvycc),
        wp_color_manager_v1::TransferFunction::Srgb if version == 1 => {
            Some(TransferFunction::CompoundPower24)
        }
        wp_color_manager_v1::TransferFunction::ExtSrgb if version == 1 => {
            Some(TransferFunction::ExtCompoundPower24)
        }
        wp_color_manager_v1::TransferFunction::St2084Pq => Some(TransferFunction::St2084Pq),
        wp_color_manager_v1::TransferFunction::St428 => Some(TransferFunction::St428),
        wp_color_manager_v1::TransferFunction::Hlg => Some(TransferFunction::Hlg),
        wp_color_manager_v1::TransferFunction::CompoundPower24 if version >= 2 => {
            Some(TransferFunction::CompoundPower24)
        }
        _ => None,
    }
}

fn render_intent_from_proto(
    intent: wp_color_manager_v1::RenderIntent,
    version: u32,
) -> Option<RenderIntent> {
    match intent {
        wp_color_manager_v1::RenderIntent::Perceptual => Some(RenderIntent::Perceptual),
        wp_color_manager_v1::RenderIntent::Relative => Some(RenderIntent::Relative),
        wp_color_manager_v1::RenderIntent::Saturation => Some(RenderIntent::Saturation),
        wp_color_manager_v1::RenderIntent::Absolute => Some(RenderIntent::Absolute),
        wp_color_manager_v1::RenderIntent::RelativeBpc => Some(RenderIntent::RelativeBpc),
        wp_color_manager_v1::RenderIntent::AbsoluteNoAdaptation if version >= 2 => {
            Some(RenderIntent::AbsoluteNoAdaptation)
        }
        _ => None,
    }
}

fn send_primaries_coords(info: &WpImageDescriptionInfoV1, p: Primaries, is_target: bool) {
    let scale = |v: f64| (v * 1_000_000.0).round() as i32;
    let r_x = scale(p.r.x);
    let r_y = scale(p.r.y);
    let g_x = scale(p.g.x);
    let g_y = scale(p.g.y);
    let b_x = scale(p.b.x);
    let b_y = scale(p.b.y);
    let w_x = scale(p.w.x);
    let w_y = scale(p.w.y);
    if is_target {
        info.target_primaries(r_x, r_y, g_x, g_y, b_x, b_y, w_x, w_y);
    } else {
        info.primaries(r_x, r_y, g_x, g_y, b_x, b_y, w_x, w_y);
    }
}

fn send_description_info(info: &WpImageDescriptionInfoV1, desc: &ImageDescription) {
    let ver = info.version();

    send_primaries_coords(info, desc.primaries, false);
    if let Some(named) = desc.named_primaries {
        info.primaries_named(named_primaries_to_proto(named));
    }

    match desc.tf {
        TransferFunction::Gamma22 => {
            info.tf_named(wp_color_manager_v1::TransferFunction::Gamma22);
            info.tf_power(22000);
        }
        TransferFunction::Gamma28 => {
            info.tf_named(wp_color_manager_v1::TransferFunction::Gamma28);
            info.tf_power(28000);
        }
        TransferFunction::ExtLinear => {
            info.tf_named(wp_color_manager_v1::TransferFunction::ExtLinear);
        }
        TransferFunction::St2084Pq => {
            info.tf_named(wp_color_manager_v1::TransferFunction::St2084Pq);
        }
        TransferFunction::Hlg => {
            info.tf_named(wp_color_manager_v1::TransferFunction::Hlg);
        }
        TransferFunction::CompoundPower24 => {
            if ver >= 2 {
                info.tf_named(wp_color_manager_v1::TransferFunction::CompoundPower24);
            } else {
                info.tf_named(wp_color_manager_v1::TransferFunction::Srgb);
            }
        }
        TransferFunction::ExtCompoundPower24 => {
            if ver == 1 {
                info.tf_named(wp_color_manager_v1::TransferFunction::ExtSrgb);
            } else {
                info.tf_named(wp_color_manager_v1::TransferFunction::CompoundPower24);
            }
        }
        TransferFunction::Bt1886 => {
            info.tf_named(wp_color_manager_v1::TransferFunction::Bt1886);
        }
        TransferFunction::St240 => {
            info.tf_named(wp_color_manager_v1::TransferFunction::St240);
        }
        TransferFunction::Log100 => {
            info.tf_named(wp_color_manager_v1::TransferFunction::Log100);
        }
        TransferFunction::Log316 => {
            info.tf_named(wp_color_manager_v1::TransferFunction::Log316);
        }
        TransferFunction::Xvycc => {
            info.tf_named(wp_color_manager_v1::TransferFunction::Xvycc);
        }
        TransferFunction::St428 => {
            info.tf_named(wp_color_manager_v1::TransferFunction::St428);
        }
        TransferFunction::Power(p) => {
            info.tf_power((p * 10000.0).round().clamp(10000.0, 100000.0) as u32);
        }
    }

    let min_u = (desc.luminances.min.max(0.0) * 10000.0).round() as u32;
    let max_u = desc.luminances.max.max(1.0).round() as u32;
    let ref_u = desc.luminances.reference.max(1.0).round() as u32;
    info.luminances(min_u, max_u, ref_u);

    let target_primaries = desc.mastering.primaries.unwrap_or(desc.primaries);
    send_primaries_coords(info, target_primaries, true);

    let t_min = desc
        .mastering
        .min_luminance
        .unwrap_or(desc.luminances.min)
        .max(0.0);
    let t_max = desc
        .mastering
        .max_luminance
        .unwrap_or(desc.luminances.max)
        .max(1.0);
    info.target_luminance((t_min * 10000.0).round() as u32, t_max.round() as u32);

    if let Some(cll) = desc.mastering.max_cll.filter(|&v| v > 0.0) {
        info.target_max_cll(cll.round() as u32);
    }
    if let Some(fall) = desc.mastering.max_fall.filter(|&v| v > 0.0) {
        info.target_max_fall(fall.round() as u32);
    }

    info.done();
}

// --- Protocol Dispatch Implementations ---

impl<D> GlobalDispatch2<WpColorManagerV1, D> for ColorManagementGlobalData
where
    D: Dispatch<WpColorManagerV1, EmptyData> + ColorManagementHandler + 'static,
{
    fn bind(
        &self,
        _state: &mut D,
        _handle: &DisplayHandle,
        _client: &Client,
        manager: New<WpColorManagerV1>,
        data_init: &mut DataInit<'_, D>,
    ) {
        let mgr = data_init.init(manager, EmptyData);
        let ver = mgr.version();

        // Supported rendering intents.
        mgr.supported_intent(wp_color_manager_v1::RenderIntent::Perceptual);
        mgr.supported_intent(wp_color_manager_v1::RenderIntent::Relative);
        mgr.supported_intent(wp_color_manager_v1::RenderIntent::Saturation);
        mgr.supported_intent(wp_color_manager_v1::RenderIntent::Absolute);
        mgr.supported_intent(wp_color_manager_v1::RenderIntent::RelativeBpc);
        if ver >= 2 {
            mgr.supported_intent(wp_color_manager_v1::RenderIntent::AbsoluteNoAdaptation);
        }

        // Supported features.
        mgr.supported_feature(wp_color_manager_v1::Feature::Parametric);
        mgr.supported_feature(wp_color_manager_v1::Feature::SetPrimaries);
        mgr.supported_feature(wp_color_manager_v1::Feature::SetTfPower);
        mgr.supported_feature(wp_color_manager_v1::Feature::SetLuminances);
        mgr.supported_feature(wp_color_manager_v1::Feature::SetMasteringDisplayPrimaries);
        mgr.supported_feature(wp_color_manager_v1::Feature::ExtendedTargetVolume);
        mgr.supported_feature(wp_color_manager_v1::Feature::WindowsScrgb);
        if ver >= 3 {
            mgr.supported_feature(wp_color_manager_v1::Feature::WindowsBt2100);
        }

        // Supported named transfer functions (never advertise deprecated enums for bound version).
        mgr.supported_tf_named(wp_color_manager_v1::TransferFunction::Bt1886);
        mgr.supported_tf_named(wp_color_manager_v1::TransferFunction::Gamma22);
        mgr.supported_tf_named(wp_color_manager_v1::TransferFunction::Gamma28);
        mgr.supported_tf_named(wp_color_manager_v1::TransferFunction::St240);
        mgr.supported_tf_named(wp_color_manager_v1::TransferFunction::ExtLinear);
        mgr.supported_tf_named(wp_color_manager_v1::TransferFunction::Log100);
        mgr.supported_tf_named(wp_color_manager_v1::TransferFunction::Log316);
        mgr.supported_tf_named(wp_color_manager_v1::TransferFunction::Xvycc);
        if ver == 1 {
            mgr.supported_tf_named(wp_color_manager_v1::TransferFunction::Srgb);
            mgr.supported_tf_named(wp_color_manager_v1::TransferFunction::ExtSrgb);
        } else {
            mgr.supported_tf_named(wp_color_manager_v1::TransferFunction::CompoundPower24);
        }
        mgr.supported_tf_named(wp_color_manager_v1::TransferFunction::St2084Pq);
        mgr.supported_tf_named(wp_color_manager_v1::TransferFunction::St428);
        mgr.supported_tf_named(wp_color_manager_v1::TransferFunction::Hlg);

        // Supported named primaries.
        mgr.supported_primaries_named(wp_color_manager_v1::Primaries::Srgb);
        mgr.supported_primaries_named(wp_color_manager_v1::Primaries::PalM);
        mgr.supported_primaries_named(wp_color_manager_v1::Primaries::Pal);
        mgr.supported_primaries_named(wp_color_manager_v1::Primaries::Ntsc);
        mgr.supported_primaries_named(wp_color_manager_v1::Primaries::GenericFilm);
        mgr.supported_primaries_named(wp_color_manager_v1::Primaries::Bt2020);
        mgr.supported_primaries_named(wp_color_manager_v1::Primaries::Cie1931Xyz);
        mgr.supported_primaries_named(wp_color_manager_v1::Primaries::DciP3);
        mgr.supported_primaries_named(wp_color_manager_v1::Primaries::DisplayP3);
        mgr.supported_primaries_named(wp_color_manager_v1::Primaries::AdobeRgb);

        mgr.done();
    }
}

impl<D> Dispatch2<WpColorManagerV1, D> for EmptyData
where
    D: Dispatch<WpColorManagementOutputV1, ColorOutputData>
        + Dispatch<WpColorManagementSurfaceV1, ColorSurfaceData>
        + Dispatch<WpColorManagementSurfaceFeedbackV1, ColorSurfaceFeedbackData>
        + Dispatch<WpImageDescriptionCreatorParamsV1, ParamsCreatorData>
        + Dispatch<WpImageDescriptionCreatorIccV1, EmptyData>
        + Dispatch<WpImageDescriptionV1, ImageDescriptionData>
        + ColorManagementHandler
        + 'static,
{
    fn request(
        &self,
        state: &mut D,
        _client: &Client,
        resource: &WpColorManagerV1,
        request: wp_color_manager_v1::Request,
        _dhandle: &DisplayHandle,
        data_init: &mut DataInit<'_, D>,
    ) {
        match request {
            wp_color_manager_v1::Request::Destroy => {}
            wp_color_manager_v1::Request::GetOutput { id, output } => {
                if let Some(out) = Output::from_resource(&output) {
                    let obj = data_init.init(
                        id,
                        ColorOutputData {
                            output: out.downgrade(),
                        },
                    );
                    state
                        .color_management_state()
                        .output_objects
                        .entry(out)
                        .or_default()
                        .push(obj);
                } else {
                    data_init.init(
                        id,
                        ColorOutputData {
                            output: WeakOutput::default(),
                        },
                    );
                }
            }
            wp_color_manager_v1::Request::GetSurface { id, surface } => {
                let already_exists = with_states(&surface, |states| {
                    let marker = states
                        .data_map
                        .get_or_insert_threadsafe(ColorSurfaceExistsMarker::default);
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
                        ColorSurfaceData {
                            surface: surface.downgrade(),
                            owns_surface: false,
                        },
                    );
                    resource.post_error(
                        wp_color_manager_v1::Error::SurfaceExists,
                        "wp_color_management_surface_v1 already exists for this wl_surface",
                    );
                } else {
                    let _ = data_init.init(
                        id,
                        ColorSurfaceData {
                            surface: surface.downgrade(),
                            owns_surface: true,
                        },
                    );
                }
            }
            wp_color_manager_v1::Request::GetSurfaceFeedback { id, surface } => {
                let fb = data_init.init(
                    id,
                    ColorSurfaceFeedbackData {
                        surface: surface.downgrade(),
                        last_sent_id: Mutex::new(None),
                    },
                );
                state
                    .color_management_state()
                    .surface_feedbacks
                    .entry(surface)
                    .or_default()
                    .push(fb);
            }
            wp_color_manager_v1::Request::CreateIccCreator { obj } => {
                let _ = data_init.init(obj, EmptyData);
                resource.post_error(
                    wp_color_manager_v1::Error::UnsupportedFeature,
                    "ICC image descriptions are not supported",
                );
            }
            wp_color_manager_v1::Request::CreateParametricCreator { obj } => {
                let _ = data_init.init(
                    obj,
                    ParamsCreatorData {
                        inner: Mutex::new(ParamsCreatorInner::default()),
                    },
                );
            }
            wp_color_manager_v1::Request::CreateWindowsScrgb { image_description } => {
                let desc = Arc::new(ImageDescription::windows_scrgb());
                let id = desc.id;
                let obj = data_init.init(
                    image_description,
                    ImageDescriptionData {
                        desc: Some(desc),
                        allow_get_information: false,
                    },
                );
                send_image_desc_ready(&obj, id);
            }
            wp_color_manager_v1::Request::CreateWindowsBt2100 { image_description } => {
                let desc = Arc::new(ImageDescription::windows_bt2100());
                let id = desc.id;
                let obj = data_init.init(
                    image_description,
                    ImageDescriptionData {
                        desc: Some(desc),
                        allow_get_information: false,
                    },
                );
                send_image_desc_ready(&obj, id);
            }
            wp_color_manager_v1::Request::GetImageDescription {
                image_description,
                reference,
            } => {
                let ref_data = reference.data::<ImageDescriptionReferenceData>().unwrap();
                let desc = ref_data.desc.clone();
                let id = desc.id;
                let obj = data_init.init(
                    image_description,
                    ImageDescriptionData {
                        desc: Some(desc),
                        allow_get_information: ref_data.allow_get_information,
                    },
                );
                send_image_desc_ready(&obj, id);
            }
            _ => unreachable!(),
        }
    }
}

impl<D> Dispatch2<WpImageDescriptionCreatorIccV1, D> for EmptyData
where
    D: 'static,
{
    fn request(
        &self,
        _state: &mut D,
        _client: &Client,
        _resource: &WpImageDescriptionCreatorIccV1,
        _request: wp_image_description_creator_icc_v1::Request,
        _dhandle: &DisplayHandle,
        _data_init: &mut DataInit<'_, D>,
    ) {
    }
}

impl<D> Dispatch2<WpColorManagementOutputV1, D> for ColorOutputData
where
    D: Dispatch<WpImageDescriptionV1, ImageDescriptionData> + ColorManagementHandler + 'static,
{
    fn request(
        &self,
        state: &mut D,
        _client: &Client,
        _resource: &WpColorManagementOutputV1,
        request: wp_color_management_output_v1::Request,
        _dhandle: &DisplayHandle,
        data_init: &mut DataInit<'_, D>,
    ) {
        match request {
            wp_color_management_output_v1::Request::Destroy => {}
            wp_color_management_output_v1::Request::GetImageDescription { image_description } => {
                if let Some(desc) = self
                    .output
                    .upgrade()
                    .and_then(|o| state.output_image_description(&o))
                {
                    let id = desc.id;
                    let obj = data_init.init(
                        image_description,
                        ImageDescriptionData {
                            desc: Some(desc),
                            allow_get_information: true,
                        },
                    );
                    send_image_desc_ready(&obj, id);
                } else {
                    let obj = data_init.init(
                        image_description,
                        ImageDescriptionData {
                            desc: None,
                            allow_get_information: false,
                        },
                    );
                    obj.failed(
                        wp_image_description_v1::Cause::NoOutput,
                        "output no longer exists".to_string(),
                    );
                }
            }
            _ => unreachable!(),
        }
    }

    fn destroyed(&self, state: &mut D, _client: ClientId, resource: &WpColorManagementOutputV1) {
        if let Some(output) = self.output.upgrade() {
            if let Some(list) = state
                .color_management_state()
                .output_objects
                .get_mut(&output)
            {
                list.retain(|o| o != resource);
            }
        }
    }
}

impl<D> Dispatch2<WpColorManagementSurfaceV1, D> for ColorSurfaceData
where
    D: ColorManagementHandler + 'static,
{
    fn request(
        &self,
        _state: &mut D,
        _client: &Client,
        resource: &WpColorManagementSurfaceV1,
        request: wp_color_management_surface_v1::Request,
        _dhandle: &DisplayHandle,
        _data_init: &mut DataInit<'_, D>,
    ) {
        match request {
            wp_color_management_surface_v1::Request::Destroy => {
                if self.owns_surface {
                    if let Ok(surface) = self.surface.upgrade() {
                        with_states(&surface, |states| {
                            let mut cached = states
                                .cached_state
                                .get::<ColorManagementSurfaceCachedState>();
                            let pending = cached.pending();
                            pending.image_description = None;
                            pending.render_intent = RenderIntent::Perceptual;
                        });
                    }
                }
            }
            wp_color_management_surface_v1::Request::SetImageDescription {
                image_description,
                render_intent,
            } => {
                let Ok(surface) = self.surface.upgrade() else {
                    resource.post_error(
                        wp_color_management_surface_v1::Error::Inert,
                        "wl_surface has been destroyed",
                    );
                    return;
                };

                let Some(desc) = image_description
                    .data::<ImageDescriptionData>()
                    .and_then(|d| d.desc.clone())
                else {
                    resource.post_error(
                        wp_color_management_surface_v1::Error::ImageDescription,
                        "image description is not ready",
                    );
                    return;
                };

                let intent = match render_intent {
                    WEnum::Value(v) => render_intent_from_proto(v, resource.version()),
                    WEnum::Unknown(_) => None,
                };
                let Some(intent) = intent else {
                    resource.post_error(
                        wp_color_management_surface_v1::Error::RenderIntent,
                        "unsupported rendering intent",
                    );
                    return;
                };

                with_states(&surface, |states| {
                    let mut cached = states
                        .cached_state
                        .get::<ColorManagementSurfaceCachedState>();
                    let pending = cached.pending();
                    pending.image_description = Some(desc);
                    pending.render_intent = intent;
                });
            }
            wp_color_management_surface_v1::Request::UnsetImageDescription => {
                let Ok(surface) = self.surface.upgrade() else {
                    resource.post_error(
                        wp_color_management_surface_v1::Error::Inert,
                        "wl_surface has been destroyed",
                    );
                    return;
                };

                with_states(&surface, |states| {
                    let mut cached = states
                        .cached_state
                        .get::<ColorManagementSurfaceCachedState>();
                    let pending = cached.pending();
                    pending.image_description = None;
                    pending.render_intent = RenderIntent::Perceptual;
                });
            }
            _ => unreachable!(),
        }
    }

    fn destroyed(&self, _state: &mut D, _client: ClientId, _resource: &WpColorManagementSurfaceV1) {
        if self.owns_surface {
            if let Ok(surface) = self.surface.upgrade() {
                with_states(&surface, |states| {
                    if let Some(marker) = states.data_map.get::<ColorSurfaceExistsMarker>() {
                        *marker.0.lock().unwrap() = false;
                    }
                    let mut cached = states
                        .cached_state
                        .get::<ColorManagementSurfaceCachedState>();
                    let pending = cached.pending();
                    pending.image_description = None;
                    pending.render_intent = RenderIntent::Perceptual;
                });
            }
        }
    }
}

impl<D> Dispatch2<WpColorManagementSurfaceFeedbackV1, D> for ColorSurfaceFeedbackData
where
    D: Dispatch<WpImageDescriptionV1, ImageDescriptionData> + ColorManagementHandler + 'static,
{
    fn request(
        &self,
        state: &mut D,
        _client: &Client,
        resource: &WpColorManagementSurfaceFeedbackV1,
        request: wp_color_management_surface_feedback_v1::Request,
        _dhandle: &DisplayHandle,
        data_init: &mut DataInit<'_, D>,
    ) {
        match request {
            wp_color_management_surface_feedback_v1::Request::Destroy => {}
            wp_color_management_surface_feedback_v1::Request::GetPreferred {
                image_description,
            }
            | wp_color_management_surface_feedback_v1::Request::GetPreferredParametric {
                image_description,
            } => {
                let Ok(surface) = self.surface.upgrade() else {
                    let _ = data_init.init(
                        image_description,
                        ImageDescriptionData {
                            desc: None,
                            allow_get_information: false,
                        },
                    );
                    resource.post_error(
                        wp_color_management_surface_feedback_v1::Error::Inert,
                        "wl_surface has been destroyed",
                    );
                    return;
                };

                let desc = state.preferred_image_description_for_surface(&surface);
                let id = desc.id;
                *self.last_sent_id.lock().unwrap() = Some(id);
                let obj = data_init.init(
                    image_description,
                    ImageDescriptionData {
                        desc: Some(desc),
                        allow_get_information: true,
                    },
                );
                send_image_desc_ready(&obj, id);
            }
            _ => unreachable!(),
        }
    }

    fn destroyed(
        &self,
        state: &mut D,
        _client: ClientId,
        resource: &WpColorManagementSurfaceFeedbackV1,
    ) {
        if let Ok(surface) = self.surface.upgrade() {
            if let Some(list) = state
                .color_management_state()
                .surface_feedbacks
                .get_mut(&surface)
            {
                list.retain(|fb| fb != resource);
                if list.is_empty() {
                    state
                        .color_management_state()
                        .surface_feedbacks
                        .remove(&surface);
                }
            }
        }
    }
}

impl<D> Dispatch2<WpImageDescriptionCreatorParamsV1, D> for ParamsCreatorData
where
    D: Dispatch<WpImageDescriptionV1, ImageDescriptionData> + ColorManagementHandler + 'static,
{
    fn request(
        &self,
        _state: &mut D,
        _client: &Client,
        resource: &WpImageDescriptionCreatorParamsV1,
        request: wp_image_description_creator_params_v1::Request,
        _dhandle: &DisplayHandle,
        data_init: &mut DataInit<'_, D>,
    ) {
        let mut inner = self.inner.lock().unwrap();
        match request {
            wp_image_description_creator_params_v1::Request::SetTfNamed { tf } => {
                if inner.tf.is_some() {
                    resource.post_error(
                        wp_image_description_creator_params_v1::Error::AlreadySet,
                        "transfer function already set",
                    );
                    return;
                }
                let parsed = match tf {
                    WEnum::Value(v) => tf_from_proto(v, resource.version()),
                    WEnum::Unknown(_) => None,
                };
                match parsed {
                    Some(t) => inner.tf = Some(t),
                    None => resource.post_error(
                        wp_image_description_creator_params_v1::Error::InvalidTf,
                        "invalid or unsupported transfer function",
                    ),
                }
            }
            wp_image_description_creator_params_v1::Request::SetTfPower { eexp } => {
                if inner.tf.is_some() {
                    resource.post_error(
                        wp_image_description_creator_params_v1::Error::AlreadySet,
                        "transfer function already set",
                    );
                    return;
                }
                if !(10000..=100000).contains(&eexp) {
                    resource.post_error(
                        wp_image_description_creator_params_v1::Error::InvalidTf,
                        "power exponent must be between 1.0 and 10.0",
                    );
                    return;
                }
                inner.tf = Some(TransferFunction::Power(eexp as f32 / 10000.0));
            }
            wp_image_description_creator_params_v1::Request::SetPrimariesNamed { primaries } => {
                if inner.primaries.is_some() {
                    resource.post_error(
                        wp_image_description_creator_params_v1::Error::AlreadySet,
                        "primaries already set",
                    );
                    return;
                }
                match primaries {
                    WEnum::Value(v) => {
                        let named = named_primaries_from_proto(v);
                        inner.primaries = Some((named.to_primaries(), Some(named)));
                    }
                    WEnum::Unknown(_) => {
                        resource.post_error(
                            wp_image_description_creator_params_v1::Error::InvalidPrimariesNamed,
                            "unknown named primaries",
                        );
                    }
                }
            }
            wp_image_description_creator_params_v1::Request::SetPrimaries {
                r_x,
                r_y,
                g_x,
                g_y,
                b_x,
                b_y,
                w_x,
                w_y,
            } => {
                if inner.primaries.is_some() {
                    resource.post_error(
                        wp_image_description_creator_params_v1::Error::AlreadySet,
                        "primaries already set",
                    );
                    return;
                }
                let p = Primaries {
                    r: Chromaticity::new(r_x as f64 / 1e6, r_y as f64 / 1e6),
                    g: Chromaticity::new(g_x as f64 / 1e6, g_y as f64 / 1e6),
                    b: Chromaticity::new(b_x as f64 / 1e6, b_y as f64 / 1e6),
                    w: Chromaticity::new(w_x as f64 / 1e6, w_y as f64 / 1e6),
                };
                inner.primaries = Some((p, None));
            }
            wp_image_description_creator_params_v1::Request::SetLuminances {
                min_lum,
                max_lum,
                reference_lum,
            } => {
                if inner.luminances.is_some() {
                    resource.post_error(
                        wp_image_description_creator_params_v1::Error::AlreadySet,
                        "luminances already set",
                    );
                    return;
                }
                if (max_lum as u64) * 10000 <= (min_lum as u64)
                    || (reference_lum as u64) * 10000 <= (min_lum as u64)
                {
                    resource.post_error(
                        wp_image_description_creator_params_v1::Error::InvalidLuminance,
                        "max_lum and reference_lum must be strictly greater than min_lum",
                    );
                    return;
                }
                inner.luminances = Some(Luminances {
                    min: min_lum as f32 / 10000.0,
                    max: max_lum as f32,
                    reference: reference_lum as f32,
                });
            }
            wp_image_description_creator_params_v1::Request::SetMasteringDisplayPrimaries {
                r_x,
                r_y,
                g_x,
                g_y,
                b_x,
                b_y,
                w_x,
                w_y,
            } => {
                if inner.mastering_primaries.is_some() {
                    resource.post_error(
                        wp_image_description_creator_params_v1::Error::AlreadySet,
                        "mastering display primaries already set",
                    );
                    return;
                }
                inner.mastering_primaries = Some(Primaries {
                    r: Chromaticity::new(r_x as f64 / 1e6, r_y as f64 / 1e6),
                    g: Chromaticity::new(g_x as f64 / 1e6, g_y as f64 / 1e6),
                    b: Chromaticity::new(b_x as f64 / 1e6, b_y as f64 / 1e6),
                    w: Chromaticity::new(w_x as f64 / 1e6, w_y as f64 / 1e6),
                });
            }
            wp_image_description_creator_params_v1::Request::SetMasteringLuminance {
                min_lum,
                max_lum,
            } => {
                if inner.mastering_luminance.is_some() {
                    resource.post_error(
                        wp_image_description_creator_params_v1::Error::AlreadySet,
                        "mastering luminance already set",
                    );
                    return;
                }
                if (max_lum as u64) * 10000 <= (min_lum as u64) {
                    resource.post_error(
                        wp_image_description_creator_params_v1::Error::InvalidLuminance,
                        "mastering max_lum must be strictly greater than min_lum",
                    );
                    return;
                }
                inner.mastering_luminance = Some((min_lum as f32 / 10000.0, max_lum as f32));
            }
            wp_image_description_creator_params_v1::Request::SetMaxCll { max_cll } => {
                if inner.max_cll.is_some() {
                    resource.post_error(
                        wp_image_description_creator_params_v1::Error::AlreadySet,
                        "max_cll already set",
                    );
                    return;
                }
                inner.max_cll = Some(max_cll as f32);
            }
            wp_image_description_creator_params_v1::Request::SetMaxFall { max_fall } => {
                if inner.max_fall.is_some() {
                    resource.post_error(
                        wp_image_description_creator_params_v1::Error::AlreadySet,
                        "max_fall already set",
                    );
                    return;
                }
                inner.max_fall = Some(max_fall as f32);
            }
            wp_image_description_creator_params_v1::Request::Create { image_description } => {
                let (Some(tf), Some((primaries, named_primaries))) = (inner.tf, inner.primaries)
                else {
                    let _ = data_init.init(
                        image_description,
                        ImageDescriptionData {
                            desc: None,
                            allow_get_information: false,
                        },
                    );
                    resource.post_error(
                        wp_image_description_creator_params_v1::Error::IncompleteSet,
                        "both transfer function and primaries must be set before create",
                    );
                    return;
                };

                let luminances_explicit = inner.luminances.is_some();
                let mut luminances = inner.luminances.unwrap_or_else(|| tf.default_luminances());
                // Per spec: with st2084_pq, max_lum in set_luminances is ignored and taken as
                // min_lum + 10000 cd/m².
                if tf == TransferFunction::St2084Pq && luminances_explicit {
                    luminances.max = luminances.min + 10000.0;
                }

                let max_cll = inner.max_cll.filter(|&v| v > 0.0);
                let max_fall = inner.max_fall.filter(|&v| v > 0.0);

                if let (Some(cll), Some(fall)) = (max_cll, max_fall) {
                    if fall > cll {
                        let _ = data_init.init(
                            image_description,
                            ImageDescriptionData {
                                desc: None,
                                allow_get_information: false,
                            },
                        );
                        resource.post_error(
                            wp_image_description_creator_params_v1::Error::InvalidLuminance,
                            "max_fall cannot exceed max_cll",
                        );
                        return;
                    }
                }

                // Version 1 requires max_cll and max_fall to lie within mastering luminance range.
                if resource.version() == 1 {
                    let (m_min, m_max) = inner
                        .mastering_luminance
                        .unwrap_or((luminances.min, luminances.max));
                    let invalid_v1 = max_cll.is_some_and(|v| v <= m_min || v > m_max)
                        || max_fall.is_some_and(|v| v <= m_min || v > m_max);
                    if invalid_v1 {
                        let _ = data_init.init(
                            image_description,
                            ImageDescriptionData {
                                desc: None,
                                allow_get_information: false,
                            },
                        );
                        resource.post_error(
                            wp_image_description_creator_params_v1::Error::InvalidLuminance,
                            "v1 requires max_cll and max_fall within mastering luminance range",
                        );
                        return;
                    }
                }

                if !primaries.is_valid()
                    || inner.mastering_primaries.is_some_and(|mp| !mp.is_valid())
                {
                    let obj = data_init.init(
                        image_description,
                        ImageDescriptionData {
                            desc: None,
                            allow_get_information: false,
                        },
                    );
                    obj.failed(
                        wp_image_description_v1::Cause::Unsupported,
                        "invalid or degenerate chromaticity primaries".to_string(),
                    );
                    return;
                }

                let desc = Arc::new(ImageDescription {
                    id: ImageDescriptionId::next(),
                    primaries,
                    named_primaries,
                    tf,
                    luminances,
                    luminances_explicit,
                    mastering: MasteringMetadata {
                        primaries: inner.mastering_primaries,
                        min_luminance: inner.mastering_luminance.map(|(min, _)| min),
                        max_luminance: inner.mastering_luminance.map(|(_, max)| max),
                        max_cll,
                        max_fall,
                    },
                    windows_encoding: WindowsEncoding::None,
                });
                let id = desc.id;
                let obj = data_init.init(
                    image_description,
                    ImageDescriptionData {
                        desc: Some(desc),
                        allow_get_information: false,
                    },
                );
                send_image_desc_ready(&obj, id);
            }
            _ => unreachable!(),
        }
    }
}

impl<D> Dispatch2<WpImageDescriptionV1, D> for ImageDescriptionData
where
    D: Dispatch<WpImageDescriptionInfoV1, EmptyData> + 'static,
{
    fn request(
        &self,
        _state: &mut D,
        _client: &Client,
        resource: &WpImageDescriptionV1,
        request: wp_image_description_v1::Request,
        _dhandle: &DisplayHandle,
        data_init: &mut DataInit<'_, D>,
    ) {
        match request {
            wp_image_description_v1::Request::Destroy => {}
            wp_image_description_v1::Request::GetInformation { information } => {
                let info = data_init.init(information, EmptyData);
                let Some(desc) = &self.desc else {
                    resource.post_error(
                        wp_image_description_v1::Error::NotReady,
                        "image description is not ready",
                    );
                    return;
                };
                if !self.allow_get_information {
                    resource.post_error(
                        wp_image_description_v1::Error::NoInformation,
                        "get_information is not allowed on client-created image descriptions",
                    );
                    return;
                }
                send_description_info(&info, desc);
            }
            _ => unreachable!(),
        }
    }
}

impl<D> Dispatch2<WpImageDescriptionInfoV1, D> for EmptyData
where
    D: 'static,
{
    fn request(
        &self,
        _state: &mut D,
        _client: &Client,
        _resource: &WpImageDescriptionInfoV1,
        _request: <WpImageDescriptionInfoV1 as Resource>::Request,
        _dhandle: &DisplayHandle,
        _data_init: &mut DataInit<'_, D>,
    ) {
    }
}

impl<D> Dispatch2<WpImageDescriptionReferenceV1, D> for ImageDescriptionReferenceData
where
    D: 'static,
{
    fn request(
        &self,
        _state: &mut D,
        _client: &Client,
        _resource: &WpImageDescriptionReferenceV1,
        request: wp_image_description_reference_v1::Request,
        _dhandle: &DisplayHandle,
        _data_init: &mut DataInit<'_, D>,
    ) {
        match request {
            wp_image_description_reference_v1::Request::Destroy => {}
            _ => unreachable!(),
        }
    }
}
