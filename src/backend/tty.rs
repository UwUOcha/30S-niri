use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::fmt::Write;
use std::iter::zip;
use std::num::NonZeroU64;
use std::os::fd::{AsFd, OwnedFd};
use std::path::Path;
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use std::{io, mem};

use anyhow::{anyhow, bail, ensure, Context};
use bytemuck::{bytes_of_mut, cast_slice_mut};
use drm_ffi::drm_mode_modeinfo;
use libc::dev_t;
use niri_config::output::{MaxBpc, Modeline};
use niri_config::{Config, OutputName};
use niri_ipc::{HSyncPolarity, VSyncPolarity};
use smithay::backend::allocator::dmabuf::Dmabuf;
use smithay::backend::allocator::format::FormatSet;
use smithay::backend::allocator::gbm::{GbmAllocator, GbmBufferFlags, GbmDevice};
use smithay::backend::allocator::Fourcc;
use smithay::backend::drm::colorop::DRM_CLIENT_CAP_PLANE_COLOR_PIPELINE;
use smithay::backend::drm::compositor::{
    AsyncCursorMove, DrmCompositor, FrameError, FrameFlags, PrimaryPlaneElement,
};
use smithay::backend::drm::exporter::gbm::GbmFramebufferExporter;
use smithay::backend::drm::{
    CrtcColor, DrmDevice, DrmDeviceFd, DrmEvent, DrmEventMetadata, DrmEventTime, DrmNode, NodeType,
    VrrSupport,
};
use smithay::backend::egl::context::ContextPriority;
use smithay::backend::egl::{EGLContext, EGLDevice, EGLDisplay};
use smithay::backend::input::InputTime;
use smithay::backend::libinput::{LibinputInputBackend, LibinputSessionInterface};
#[cfg(not(debug_assertions))]
use smithay::backend::renderer::gles::Capability;
use smithay::backend::renderer::gles::GlesRenderer;
use smithay::backend::renderer::multigpu::gbm::GbmGlesBackend;
use smithay::backend::renderer::multigpu::{GpuManager, MultiFrame, MultiRenderer};
use smithay::backend::renderer::utils::{CommitCounter, RendererSurfaceStateUserData};
use smithay::backend::renderer::{
    Bind as _, DebugFlags, ImportDma, ImportEgl, PresentationMode, RendererSuper,
};
use smithay::backend::session::libseat::LibSeatSession;
use smithay::backend::session::{Event as SessionEvent, Session};
use smithay::backend::udev::{self, UdevBackend, UdevEvent};
use smithay::backend::SwapBuffersError;
use smithay::desktop::utils::OutputPresentationFeedback;
use smithay::input::pointer::{CursorIcon, CursorImageStatus};
use smithay::output::{Mode, Output, OutputModeSource, PhysicalProperties};
use smithay::reexports::calloop::timer::{TimeoutAction, Timer};
use smithay::reexports::calloop::{Dispatcher, LoopHandle, RegistrationToken};
use smithay::reexports::drm::control::atomic::AtomicModeReq;
use smithay::reexports::drm::control::dumbbuffer::DumbBuffer;
use smithay::reexports::drm::control::{
    self, connector, crtc, plane, property, AtomicCommitFlags, Device, Mode as DrmMode, ModeFlags,
    ModeTypeFlags, PlaneType, ResourceHandle,
};
use smithay::reexports::drm::Device as _;
use smithay::reexports::gbm::Modifier;
use smithay::reexports::input::Libinput;
use smithay::reexports::rustix::fs::OFlags;
use smithay::reexports::wayland_protocols;
use smithay::reexports::wayland_server::backend::ObjectId;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::reexports::wayland_server::{Client, Resource as _};
use smithay::utils::{DeviceFd, Logical, Physical, Point, Scale, Transform};
use smithay::wayland::compositor::{with_states, Barrier};
use smithay::wayland::dmabuf::{DmabufFeedback, DmabufFeedbackBuilder, DmabufGlobal};
use smithay::wayland::drm_lease::{
    DrmLease, DrmLeaseBuilder, DrmLeaseRequest, DrmLeaseState, LeaseRejected,
};
use smithay::wayland::presentation::Refresh;
use smithay_drm_extras::drm_scanner::{DrmScanEvent, DrmScanner};
use wayland_protocols::wp::linux_dmabuf::zv1::server::zwp_linux_dmabuf_feedback_v1::TrancheFlags;
use wayland_protocols::wp::presentation_time::server::wp_presentation_feedback;

use super::{IpcOutputMap, RenderResult};
use crate::backend::OutputId;
use crate::color::{
    white_balance_from_gamma_ramp, EdidColorCaps, HdrStaticMetadataInfo, OutputColorCapabilities,
    OutputColorState, Primaries, SdrEotf, BT2408_REFERENCE_WHITE_NITS, DEFAULT_HDR_MAX_LUMINANCE,
};
use crate::cursor::{RenderCursor, XCursor};
use crate::frame_clock::{FrameClock, RenderTimeSample, ScheduledFrame};
use crate::niri::{cursor_margin_touches, Niri, RedrawState, State};
use crate::render_helpers::color_pipeline::{
    activate_linear_color_pipeline, set_overlay_plane_policy, set_scanout_color_policy,
    LinearSceneBuffer, OverlayPlanePolicy,
};
use crate::render_helpers::debug::draw_damage;
use crate::render_helpers::gpu_timer::GpuRenderTimer;
use crate::render_helpers::renderer::AsGlesRenderer;
use crate::render_helpers::{resources, shaders, RenderCtx, RenderTarget};
use crate::utils::{get_monotonic_time, is_laptop_panel, logical_output, PanelOrientation};

// When copying from rendering Nvidia dGPU to target iGPU,
// it only understands X/Abgr and not X/Argb.
const SUPPORTED_COLOR_FORMATS_10BIT: [Fourcc; 3] =
    [Fourcc::Abgr2101010, Fourcc::Argb8888, Fourcc::Abgr8888];

// Smithay should fall back to Xrgb/Xbgr automatically if needed.
const SUPPORTED_COLOR_FORMATS: [Fourcc; 2] = [Fourcc::Argb8888, Fourcc::Abgr8888];

pub struct Tty {
    config: Rc<RefCell<Config>>,
    session: LibSeatSession,
    udev_dispatcher: Dispatcher<'static, UdevBackend, State>,
    libinput: Libinput,
    gpu_manager: GpuManager<GbmGlesBackend<GlesRenderer, DeviceFd>>,
    // DRM node corresponding to the primary GPU. May or may not be the same as
    // primary_render_node.
    primary_node: DrmNode,
    // DRM render node corresponding to the primary GPU.
    primary_render_node: DrmNode,
    // Ignored DRM nodes.
    ignored_nodes: HashSet<DrmNode>,
    // Devices indexed by DRM node (not necessarily the render node).
    devices: HashMap<DrmNode, OutputDevice>,
    // The dma-buf global corresponds to the output device (the primary GPU). It is only `Some()`
    // if we have a device corresponding to the primary GPU.
    dmabuf_global: Option<DmabufGlobal>,
    // The output config had changed, but the session is paused, so we need to update it on resume.
    update_output_config_on_resume: bool,
    // Whether the debug tinting is enabled.
    debug_tint: bool,
    ipc_outputs: Arc<Mutex<IpcOutputMap>>,
}

pub type TtyRenderer<'render> = MultiRenderer<
    'render,
    'render,
    GbmGlesBackend<GlesRenderer, DeviceFd>,
    GbmGlesBackend<GlesRenderer, DeviceFd>,
>;

pub type TtyFrame<'render, 'frame, 'buffer> = MultiFrame<
    'render,
    'render,
    'frame,
    'buffer,
    GbmGlesBackend<GlesRenderer, DeviceFd>,
    GbmGlesBackend<GlesRenderer, DeviceFd>,
>;

pub type TtyRendererError<'render> = <TtyRenderer<'render> as RendererSuper>::Error;

#[derive(Default)]
enum SubmittedTiming {
    #[default]
    Unmeasured,
    Cpu(Duration),
    GpuQuery(usize),
}

struct SubmittedFrameData {
    presentation_feedbacks: OutputPresentationFeedback,
    target_presentation_time: Duration,
    scheduled_frame: Option<ScheduledFrame>,
    vrr_at_submit: bool,
    fifo_barriers: Vec<(Barrier, Client)>,
}

type GbmDrmCompositor = DrmCompositor<
    GbmAllocator<DeviceFd>,
    GbmFramebufferExporter<DeviceFd>,
    SubmittedFrameData,
    DeviceFd,
>;

pub struct OutputDevice {
    token: RegistrationToken,
    // Can be None for display-only devices such as DisplayLink.
    render_node: Option<DrmNode>,
    drm_scanner: DrmScanner,
    surfaces: HashMap<crtc::Handle, Surface>,
    known_crtcs: HashMap<crtc::Handle, CrtcInfo>,
    // SAFETY: drop after all the objects used with them are dropped.
    // See https://github.com/Smithay/smithay/issues/1102.
    drm: DrmDevice,
    gbm: GbmDevice<DeviceFd>,
    // For display-only devices this will be the allocator from the primary device.
    allocator: GbmAllocator<DeviceFd>,
    is_nvidia: bool,

    pub drm_lease_state: Option<DrmLeaseState>,
    non_desktop_connectors: HashSet<(connector::Handle, crtc::Handle)>,
    active_leases: Vec<DrmLease>,
}

// A connected, but not necessarily enabled, crtc.
#[derive(Debug, Clone)]
pub struct CrtcInfo {
    id: OutputId,
    name: OutputName,
}

impl OutputDevice {
    pub fn lease_request(
        &self,
        request: DrmLeaseRequest,
    ) -> Result<DrmLeaseBuilder, LeaseRejected> {
        let mut builder = DrmLeaseBuilder::new(&self.drm);
        for connector in request.connectors {
            let (_, crtc) = self
                .non_desktop_connectors
                .iter()
                .find(|(conn, _)| connector == *conn)
                .ok_or_else(|| {
                    warn!("Attempted to lease connector that is not non-desktop");
                    LeaseRejected::default()
                })?;
            builder.add_connector(connector);
            builder.add_crtc(*crtc);
            let planes = self.drm.planes(crtc).map_err(LeaseRejected::with_cause)?;
            let (primary_plane, primary_plane_claim) = planes
                .primary
                .iter()
                .find_map(|plane| {
                    self.drm
                        .claim_plane(plane.handle, *crtc)
                        .map(|claim| (plane, claim))
                })
                .ok_or_else(LeaseRejected::default)?;
            builder.add_plane(primary_plane.handle, primary_plane_claim);
        }
        Ok(builder)
    }

    pub fn new_lease(&mut self, lease: DrmLease) {
        self.active_leases.push(lease);
    }

    pub fn remove_lease(&mut self, lease_id: u32) {
        self.active_leases.retain(|l| l.id() != lease_id);
    }

    pub fn known_crtc_name(
        &self,
        crtc: &crtc::Handle,
        conn: &connector::Info,
        disable_monitor_names: bool,
    ) -> OutputName {
        if disable_monitor_names {
            let conn_name = format_connector_name(conn);
            return OutputName {
                connector: conn_name,
                make: None,
                model: None,
                serial: None,
            };
        }

        let Some(info) = self.known_crtcs.get(crtc) else {
            let conn_name = format_connector_name(conn);
            error!("crtc for connector {conn_name} missing from known");
            return OutputName {
                connector: conn_name,
                make: None,
                model: None,
                serial: None,
            };
        };
        info.name.clone()
    }

    fn cleanup_mismatching_resources(
        &self,
        should_be_off: &dyn Fn(crtc::Handle, &connector::Info) -> bool,
    ) -> anyhow::Result<()> {
        let _span = tracy_client::span!("OutputDevice::cleanup_disconnected_resources");

        let res_handles = self
            .drm
            .resource_handles()
            .context("error getting plane handles")?;
        let plane_handles = self
            .drm
            .plane_handles()
            .context("error getting plane handles")?;

        let mut req = AtomicModeReq::new();

        // We want to disable all CRTCs that do not correspond to a connector we're using.
        let mut cleanup = HashSet::<crtc::Handle>::new();
        cleanup.extend(res_handles.crtcs());

        for (conn, info) in self.drm_scanner.connectors() {
            // We only keep the connector if it has a CRTC and the output isn't off in niri.
            if let Some(crtc) = self.drm_scanner.crtc_for_connector(conn) {
                // Verify that the connector's current CRTC matches the CRTC we expect. If not,
                // clear the CRTC and the connector so that all connectors can get the expected
                // CRTCs afterwards. (We do this because we do not handle CRTC rotations across TTY
                // switches.)
                let mut has_different_crtc = false;
                if let Some(enc) = info.current_encoder() {
                    match self.drm.get_encoder(enc) {
                        Ok(enc) => {
                            if let Some(current_crtc) = enc.crtc() {
                                if current_crtc != crtc {
                                    has_different_crtc = true;
                                }
                            }
                        }
                        Err(err) => {
                            debug!("couldn't get encoder: {err:?}");
                            // Err on the safe side.
                            has_different_crtc = true;
                        }
                    }
                }

                if !has_different_crtc && !should_be_off(crtc, info) {
                    // Keep the corresponding CRTC.
                    cleanup.remove(&crtc);
                    continue;
                }
            }

            // Clear the connector.
            let Some((crtc_id, _, _)) = find_drm_property(&self.drm, *conn, "CRTC_ID") else {
                debug!("couldn't find connector CRTC_ID property");
                continue;
            };

            req.add_property(*conn, crtc_id, property::Value::CRTC(None));
        }

        // Legacy fallback.
        if !self.drm.is_atomic() {
            for crtc in res_handles.crtcs() {
                #[allow(deprecated)]
                let _ = self.drm.set_cursor(*crtc, Option::<&DumbBuffer>::None);
            }
            for crtc in cleanup {
                let _ = self.drm.set_crtc(crtc, None, (0, 0), &[], None);
            }
            return Ok(());
        }

        // Disable non-primary planes, and planes belonging to disabled CRTCs.
        let is_primary = |plane: plane::Handle| {
            if let Some((_, info, value)) = find_drm_property(&self.drm, plane, "type") {
                match info.value_type().convert_value(value) {
                    property::Value::Enum(Some(val)) => val.value() == PlaneType::Primary as u64,
                    _ => false,
                }
            } else {
                debug!("couldn't find plane type property");
                false
            }
        };

        for plane in plane_handles {
            let info = match self.drm.get_plane(plane) {
                Ok(x) => x,
                Err(err) => {
                    debug!("error getting plane: {err:?}");
                    continue;
                }
            };

            let Some(crtc) = info.crtc() else {
                continue;
            };

            if !cleanup.contains(&crtc) && is_primary(plane) {
                continue;
            }

            let Some((crtc_id, _, _)) = find_drm_property(&self.drm, plane, "CRTC_ID") else {
                debug!("couldn't find plane CRTC_ID property");
                continue;
            };

            let Some((fb_id, _, _)) = find_drm_property(&self.drm, plane, "FB_ID") else {
                debug!("couldn't find plane FB_ID property");
                continue;
            };

            req.add_property(plane, crtc_id, property::Value::CRTC(None));
            req.add_property(plane, fb_id, property::Value::Framebuffer(None));
        }

        // Disable the CRTCs.
        for crtc in cleanup {
            let Some((mode_id, _, _)) = find_drm_property(&self.drm, crtc, "MODE_ID") else {
                debug!("couldn't find CRTC MODE_ID property");
                continue;
            };

            let Some((active, _, _)) = find_drm_property(&self.drm, crtc, "ACTIVE") else {
                debug!("couldn't find CRTC ACTIVE property");
                continue;
            };

            req.add_property(crtc, mode_id, property::Value::Unknown(0));
            req.add_property(crtc, active, property::Value::Boolean(false));
        }

        self.drm
            .atomic_commit(AtomicCommitFlags::ALLOW_MODESET, req)
            .context("error doing atomic commit")?;

        Ok(())
    }
}

fn should_keep_previous_frame_buffer(config: &niri_config::Debug, is_nvidia: bool) -> bool {
    !config.disable_keep_previous_frame_buffer && (config.keep_previous_frame_buffer || is_nvidia)
}

#[derive(Debug, Clone, Copy)]
struct TtyOutputState {
    node: DrmNode,
    crtc: crtc::Handle,
}

/// Minimum interval between asynchronous DRM `move_cursor` ioctls on a single CRTC.
/// Prevents high-polling-rate mice (e.g. 4–8 kHz) from hammering DRM/NVKMS locks while still
/// updating well above monitor refresh rates (up to 1000 Hz).
const ASYNC_CURSOR_MOVE_MIN_INTERVAL: Duration = Duration::from_millis(1);

#[derive(Debug, Clone, PartialEq, Eq)]
enum CursorFingerprint {
    Named {
        icon: CursorIcon,
        scale: i32,
        frame_idx: usize,
    },
    Surface {
        id: ObjectId,
        commit: CommitCounter,
        hotspot: Point<i32, Logical>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct LastCursorState {
    fingerprint: CursorFingerprint,
    hotspot: Point<i32, Logical>,
}

struct ComputedCursorState {
    fingerprint: CursorFingerprint,
    hotspot: Point<i32, Logical>,
    local_pos: Point<f64, Logical>,
    frac_scale: Scale<f64>,
}

impl ComputedCursorState {
    fn last_state(&self) -> LastCursorState {
        LastCursorState {
            fingerprint: self.fingerprint.clone(),
            hotspot: self.hotspot,
        }
    }

    fn location_for_hotspot(&self, hotspot: Point<i32, Logical>) -> Point<i32, Physical> {
        (self.local_pos - hotspot.to_f64()).to_physical_precise_round(self.frac_scale)
    }

    fn location(&self) -> Point<i32, Physical> {
        self.location_for_hotspot(self.hotspot)
    }
}

fn compute_cursor_state(niri: &Niri, output: &Output) -> Option<ComputedCursorState> {
    let output_scale = output.current_scale();
    let output_geo = niri.global_space.output_geometry(output)?;
    let pointer_pos = niri
        .tablet_cursor_location
        .unwrap_or_else(|| niri.seat.get_pointer().unwrap().current_location());
    let local_pos = pointer_pos - output_geo.loc.to_f64();

    let cursor_scale = output_scale.integer_scale();
    let render_cursor = niri.cursor_manager.get_render_cursor(cursor_scale);
    let frac_scale = Scale::from(output_scale.fractional_scale());

    match render_cursor {
        RenderCursor::Hidden => None,
        RenderCursor::Surface { surface, hotspot } => {
            let commit = with_states(&surface, |states| {
                states
                    .data_map
                    .get::<RendererSurfaceStateUserData>()
                    .map(|d| d.lock().unwrap().current_commit())
            })?;
            Some(ComputedCursorState {
                fingerprint: CursorFingerprint::Surface {
                    id: surface.id(),
                    commit,
                    hotspot,
                },
                hotspot,
                local_pos,
                frac_scale,
            })
        }
        RenderCursor::Named {
            icon,
            scale,
            cursor,
        } => {
            let (frame_idx, frame) = cursor.frame(niri.start_time.elapsed().as_millis() as u32);
            let hotspot = XCursor::hotspot(frame).to_logical(scale);
            Some(ComputedCursorState {
                fingerprint: CursorFingerprint::Named {
                    icon,
                    scale,
                    frame_idx,
                },
                hotspot,
                local_pos,
                frac_scale,
            })
        }
    }
}

/// Per-CRTC SDR LUT. Updating the saved ramp invalidates its generation without
/// comparing (or hashing) ramp entries in the redraw path.
#[derive(Default)]
struct SdrKmsLut {
    ramp: Option<Vec<u16>>,
    cached: Option<(u32, SdrEotf, Arc<[[u16; 3]]>)>,
}

impl SdrKmsLut {
    fn set_ramp(&mut self, ramp: &Option<Vec<u16>>) {
        if self.ramp != *ramp {
            self.ramp.clone_from(ramp);
            self.cached = None;
        }
    }

    fn get(&mut self, size: u32, color: &OutputColorState) -> Arc<[[u16; 3]]> {
        if let Some((cached_size, eotf, lut)) = &self.cached {
            if (*cached_size, *eotf) == (size, color.sdr_eotf) {
                return lut.clone();
            }
        }
        let lut = color.sdr_crtc_regamma_lut(size, self.ramp.as_deref());
        self.cached = Some((size, color.sdr_eotf, lut.clone()));
        lut
    }
}

struct Surface {
    name: OutputName,
    compositor: GbmDrmCompositor,
    connector: connector::Handle,
    dmabuf_feedback: Option<SurfaceDmabufFeedback>,
    color_caps: OutputColorCapabilities,
    linear_scene: LinearSceneBuffer,
    hdr_metadata_blob: Option<NonZeroU64>,
    applied_hdr_active: bool,
    applied_hdr_metadata: Option<HdrStaticMetadataInfo>,
    /// HDR can run in KMS color pipeline mode (FP16 scanout, CRTC PQ encoding).
    kms_hdr_supported: bool,
    /// SDR linear compositing can run in KMS color pipeline mode (FP16 scanout, CRTC regamma LUT).
    kms_sdr_supported: bool,
    /// Number of entries accepted by `NV_CRTC_REGAMMA_LUT` on this CRTC (`0` if unsupported).
    crtc_regamma_lut_size: u32,
    /// KMS color pipeline mode failed on this output; fall back to the Output Finalize pass.
    kms_color_failed: bool,
    /// The committed output state uses KMS color pipeline mode (HDR or SDR).
    applied_kms_color: bool,
    /// The committed post-blending CRTC color stage.
    applied_crtc_color: CrtcColor,
    /// Swapchain format and modifiers outside KMS color pipeline mode.
    sdr_format: (Fourcc, Vec<Modifier>),
    /// FP16 modifiers the renderer can draw to, for KMS color pipeline mode.
    fp16_modifiers: Vec<Modifier>,
    gamma_suspended_for_color_pipeline: bool,
    sdr_lut: SdrKmsLut,
    gamma_props: Option<GammaProps>,
    /// Gamma change to apply upon session resume.
    pending_gamma_change: Option<Option<Vec<u16>>>,
    /// Timer to release a retired direct-scanout Wayland buffer after one refresh interval
    /// so double-buffered or idle clients never stall when `keep_previous_frame_buffer` is active.
    previous_wayland_buffer_timer: Option<RegistrationToken>,
    /// Non-blocking GPU timestamp timer measuring compositor render duration.
    gpu_timer: GpuRenderTimer,
    /// Timing of the frame queued to KMS, distinct from older, still-pending queries.
    submitted_timing: SubmittedTiming,
    /// Cursor content fingerprint last scanned out on the hardware cursor plane (`None` when the
    /// cursor was hidden, software-composited, or not on this output).
    last_cursor_state: Option<LastCursorState>,
    /// Monotonic timestamp of the last asynchronous DRM `move_cursor` ioctl on this CRTC.
    last_async_cursor_move: Option<Duration>,
    /// Deferred timer scheduled when an async cursor move is throttled by
    /// `ASYNC_CURSOR_MOVE_MIN_INTERVAL`, ensuring the final resting position is never dropped.
    async_cursor_move_timer: Option<RegistrationToken>,
    /// Tracy frame that goes from vblank to vblank.
    vblank_frame: Option<tracy_client::Frame>,
    /// Frame name for the VBlank frame.
    vblank_frame_name: tracy_client::FrameName,
    /// Plot name for the time since presentation plot.
    time_since_presentation_plot_name: tracy_client::PlotName,
    /// Plot name for the presentation misprediction plot.
    presentation_misprediction_plot_name: tracy_client::PlotName,
    sequence_delta_plot_name: tracy_client::PlotName,
}

pub struct SurfaceDmabufFeedback {
    pub render: DmabufFeedback,
    pub scanout: DmabufFeedback,
    pub r#async: DmabufFeedback,
}

struct GammaProps {
    crtc: crtc::Handle,
    mode: GammaMode,
}

enum GammaMode {
    /// GAMMA_LUT property.
    Lut {
        gamma_lut: property::Handle,
        gamma_lut_size: u32,
        previous_blob: Option<NonZeroU64>,
    },
    /// Legacy set_gamma() call.
    Legacy {
        gamma_size: u32,
        previous_ramp: Option<Vec<u16>>,
    },
    /// Approximation through the CTM property.
    ///
    /// This is both less accurate (3×3 matrix instead of a LUT), and I think applies per-plane
    /// pre-blending on some drivers, as opposed to the post-blending gamma transform. So it's used
    /// only as the last resort fallback for Asahi.
    Ctm {
        ctm: property::Handle,
        previous_blob: Option<NonZeroU64>,
    },
}

struct ConnectorProperties<'a> {
    device: &'a DrmDevice,
    connector: connector::Handle,
    properties: Vec<(property::Info, property::RawValue)>,
    has_change: bool,
    requests: AtomicModeReq,
}

impl Tty {
    pub fn new(
        config: Rc<RefCell<Config>>,
        event_loop: LoopHandle<'static, State>,
    ) -> anyhow::Result<Self> {
        let _span = tracy_client::span!("Tty::new");

        let (session, notifier) = LibSeatSession::new().context(
            "Error creating a session. This might mean that you're trying to run niri on a TTY \
             that is already busy, for example if you're running this inside tmux that had been \
             originally started on a different TTY",
        )?;
        let seat_name = session.seat();

        let udev_backend =
            UdevBackend::new(session.seat()).context("error creating a udev backend")?;
        let udev_dispatcher = Dispatcher::new(udev_backend, move |event, _, state: &mut State| {
            state.backend.tty().on_udev_event(&mut state.niri, event);
        });
        event_loop
            .register_dispatcher(udev_dispatcher.clone())
            .unwrap();

        let mut libinput = Libinput::new_with_udev(LibinputSessionInterface::from(session.clone()));
        unsafe { init_libinput_plugin_system(&libinput) };
        {
            let _span = tracy_client::span!("Libinput::udev_assign_seat");
            libinput.udev_assign_seat(&seat_name)
        }
        .map_err(|()| anyhow!("error assigning the seat to libinput"))?;

        // If the session is not active at startup (e.g. niri was launched from a different TTY),
        // suspend libinput now so that when ActivateSession fires, libinput.resume() performs a
        // full re-enumeration of input devices instead of being a no-op.
        if !session.is_active() {
            debug!("session is not active, starting libinput in paused state");
            libinput.suspend();
        }

        let input_backend = LibinputInputBackend::new(libinput.clone());
        event_loop
            .insert_source(input_backend, |mut event, _, state| {
                state.process_libinput_event(&mut event);
                state.process_input_event(event);
            })
            .unwrap();

        event_loop
            .insert_source(notifier, move |event, _, state| {
                state.backend.tty().on_session_event(&mut state.niri, event);
            })
            .unwrap();

        let api = GbmGlesBackend::with_factory(|display| {
            let context = EGLContext::new_with_priority(display, ContextPriority::High)?;
            #[allow(unused_mut)]
            let mut capabilities = unsafe { GlesRenderer::supported_capabilities(&context)? };
            // GL_DEBUG_OUTPUT_SYNCHRONOUS serializes GL calls on NVIDIA; skip it in release builds.
            #[cfg(not(debug_assertions))]
            capabilities.retain(|&cap| cap != Capability::Debug);
            unsafe { GlesRenderer::with_capabilities(context, capabilities).map_err(Into::into) }
        });
        let gpu_manager = GpuManager::new(api).context("error creating the GPU manager")?;

        let (primary_node, primary_render_node) = primary_node_from_config(&config.borrow())
            .ok_or(())
            .or_else(|()| {
                let primary_gpu_path = udev::primary_gpu(&seat_name)
                    .context("error getting the primary GPU")?
                    .context("couldn't find a GPU")?;
                let primary_node = DrmNode::from_path(primary_gpu_path)
                    .context("error opening the primary GPU DRM node")?;
                let primary_render_node = primary_node
                    .node_with_type(NodeType::Render)
                    .and_then(Result::ok)
                    .unwrap_or_else(|| {
                        warn!(
                            "error getting the render node for the primary GPU; proceeding anyway"
                        );
                        primary_node
                    });

                Ok::<_, anyhow::Error>((primary_node, primary_render_node))
            })?;

        let mut node_path = String::new();
        if let Some(path) = primary_render_node.dev_path() {
            write!(node_path, "{path:?}").unwrap();
        } else {
            write!(node_path, "{primary_render_node}").unwrap();
        }
        info!("using as the render node: {node_path}");

        Ok(Self {
            config,
            session,
            udev_dispatcher,
            libinput,
            gpu_manager,
            primary_node,
            primary_render_node,
            ignored_nodes: HashSet::new(),
            devices: HashMap::new(),
            dmabuf_global: None,
            update_output_config_on_resume: false,
            debug_tint: false,
            ipc_outputs: Arc::new(Mutex::new(HashMap::new())),
        })
    }

    pub fn init(&mut self, niri: &mut Niri) {
        // If the session is inactive, skip initialization because we won't be able to do much with
        // the devices anyway. We'll get ActivateSession and add the devices there instead.
        //
        // This can happen when starting niri while having a different TTY active (e.g. via tmux).
        if !self.session.is_active() {
            return;
        }

        // Initialize the ignored nodes.
        self.ignored_nodes = self.compute_ignored_nodes();

        let udev = self.udev_dispatcher.clone();
        let udev = udev.as_source_ref();

        // Initialize the primary node first as later nodes might depend on the primary render node
        // being available.
        if let Some((primary_device_id, primary_device_path)) = udev
            .device_list()
            .find(|&(device_id, _)| device_id == self.primary_node.dev_id())
        {
            if let Err(err) = self.device_added(primary_device_id, primary_device_path, niri) {
                warn!(
                    "error adding primary node device, display-only devices may not work: {err:?}"
                );
            }
        } else {
            warn!("primary node is missing, display-only devices may not work");
        };

        for (device_id, path) in udev.device_list() {
            if device_id == self.primary_node.dev_id() {
                continue;
            }

            if let Err(err) = self.device_added(device_id, path, niri) {
                warn!("error adding device: {err:?}");
            }
        }
    }

    fn on_udev_event(&mut self, niri: &mut Niri, event: UdevEvent) {
        let _span = tracy_client::span!("Tty::on_udev_event");

        match event {
            UdevEvent::Added { device_id, path } => {
                if !self.session.is_active() {
                    debug!("skipping UdevEvent::Added as session is inactive");
                    return;
                }

                // Recompute ignored nodes to resolve symlinks (like /dev/dri/by-path/...) to their
                // new underlying device IDs.
                self.ignored_nodes = self.compute_ignored_nodes();

                if let Err(err) = self.device_added(device_id, &path, niri) {
                    warn!("error adding device: {err:?}");
                }
            }
            UdevEvent::Changed { device_id } => {
                if !self.session.is_active() {
                    debug!("skipping UdevEvent::Changed as session is inactive");
                    return;
                }

                self.device_changed(device_id, niri, false)
            }
            UdevEvent::Removed { device_id } => {
                if !self.session.is_active() {
                    debug!("skipping UdevEvent::Removed as session is inactive");
                    return;
                }

                self.device_removed(device_id, niri)
            }
        }
    }

    fn on_session_event(&mut self, niri: &mut Niri, event: SessionEvent) {
        let _span = tracy_client::span!("Tty::on_session_event");

        match event {
            SessionEvent::PauseSession => {
                debug!("pausing session");

                // We won't receive key or button releases for whatever is held down while the
                // session is paused, so forget about all of it.
                //
                // Slightly cursed to do from an idle... But we don't have State here conveniently,
                // and it should be fine to delay this until the loop callback.
                niri.event_loop
                    .insert_idle(|state| state.release_held_inputs(InputTime::now()));

                self.libinput.suspend();

                for device in self.devices.values_mut() {
                    device.drm.pause();

                    if let Some(lease_state) = &mut device.drm_lease_state {
                        lease_state.suspend();
                    }
                }
            }
            SessionEvent::ActivateSession => {
                debug!("resuming session");

                if self.libinput.resume().is_err() {
                    warn!("error resuming libinput");
                }

                // While the session was suspended, GPUs could have been added, so
                // /dev/dri/by-path/... symlinks need to be re-resolved.
                self.ignored_nodes = self.compute_ignored_nodes();

                let mut device_list = self
                    .udev_dispatcher
                    .as_source_ref()
                    .device_list()
                    .map(|(device_id, path)| (device_id, path.to_owned()))
                    .collect::<HashMap<_, _>>();

                let removed_devices = self
                    .devices
                    .keys()
                    .filter(|node| {
                        !device_list.contains_key(&node.dev_id())
                            || self.ignored_nodes.contains(node)
                    })
                    .copied()
                    .collect::<Vec<_>>();

                let remained_devices = self
                    .devices
                    .keys()
                    .filter(|node| {
                        device_list.contains_key(&node.dev_id())
                            && !self.ignored_nodes.contains(node)
                    })
                    .copied()
                    .collect::<Vec<_>>();

                // Remove removed devices.
                for node in removed_devices {
                    device_list.remove(&node.dev_id());
                    self.device_removed(node.dev_id(), niri);
                }

                // Update remained devices.
                for node in remained_devices {
                    device_list.remove(&node.dev_id());

                    // It hasn't been removed, update its state as usual.
                    let device = self.devices.get_mut(&node).unwrap();

                    // Someone on an old device hit what seems to be a driver bug without this:
                    // https://github.com/niri-wm/niri/issues/3048
                    let force_disable = self
                        .config
                        .borrow()
                        .debug
                        .force_disable_connectors_on_resume;

                    if let Err(err) = device.drm.activate(force_disable) {
                        warn!("error activating DRM device: {err:?}");
                    }
                    if let Some(lease_state) = &mut device.drm_lease_state {
                        lease_state.resume::<State>();
                    }

                    // Refresh the connectors.
                    self.device_changed(node.dev_id(), niri, true);

                    // Apply pending gamma changes and restore our existing gamma / HDR state.
                    let device = self.devices.get_mut(&node).unwrap();
                    for surface in device.surfaces.values_mut() {
                        // Mark HDR / KMS color pipeline state as needing re-application after VT
                        // switch so `apply_output_hdr` re-commits connector and CRTC properties.
                        let was_hdr = surface.applied_hdr_active;
                        let was_color_pipeline = was_hdr || surface.applied_kms_color;
                        surface.applied_hdr_active = false;
                        surface.applied_hdr_metadata = None;
                        surface.applied_kms_color = false;
                        surface.kms_color_failed = false;
                        surface.applied_crtc_color = CrtcColor::default();
                        surface.linear_scene.clear();

                        if let Ok(mut props) =
                            ConnectorProperties::try_new(&device.drm, surface.connector)
                        {
                            let max_bpc = self
                                .config
                                .borrow()
                                .outputs
                                .find(&surface.name)
                                .and_then(|o| o.max_bpc);
                            set_connector_properties(&mut props, max_bpc, !was_hdr);
                        } else {
                            warn!("failed to get connector properties");
                        }

                        if let Some(gamma_props) = &mut surface.gamma_props {
                            if let Some(ramp) = surface.pending_gamma_change.take() {
                                surface.sdr_lut.set_ramp(&ramp);
                                if was_color_pipeline {
                                    let _ = gamma_props.set_gamma(&device.drm, ramp);
                                    let _ = gamma_props.clear_temporary(&device.drm);
                                    surface.gamma_suspended_for_color_pipeline = true;
                                } else if let Err(err) = gamma_props.set_gamma(&device.drm, ramp) {
                                    warn!("error applying pending gamma change: {err:?}");
                                }
                            } else if !was_color_pipeline {
                                if let Err(err) = gamma_props.restore_gamma(&device.drm) {
                                    warn!("error restoring gamma: {err:?}");
                                }
                            }
                        }
                    }
                }

                // Add new devices.
                //
                // Add the primary node first as later nodes might depend on the primary render
                // node being available.
                let primary_device_id = self.primary_node.dev_id();
                let primary_device_path = device_list.remove(&primary_device_id);
                let primary = primary_device_path.map(|path| (primary_device_id, path));

                for (device_id, path) in primary.into_iter().chain(device_list) {
                    if let Err(err) = self.device_added(device_id, &path, niri) {
                        warn!("error adding device: {err:?}");
                    }
                }

                if self.update_output_config_on_resume {
                    self.on_output_config_changed(niri);
                }

                self.refresh_ipc_outputs(niri);

                niri.notify_activity();
                for state in niri.output_state.values_mut() {
                    state.frame_clock.invalidate_phase();
                }
                niri.monitors_active = true;
                self.set_monitors_active(true);

                // Re-apply HDR and SDR KMS color pipeline properties before the first resumed
                // frame so the CRTC OLUT/CTM and HDR metadata land atomically with it.
                let outputs: Vec<Output> = niri.global_space.outputs().cloned().collect();
                for output in outputs {
                    let (want_hdr, passthrough) = niri
                        .output_state
                        .get(&output)
                        .map(|s| {
                            (
                                s.color_state.hdr_active,
                                s.color_state.passthrough_hdr_metadata,
                            )
                        })
                        .unwrap_or((false, None));
                    self.apply_output_hdr(niri, &output, want_hdr, passthrough);
                }

                niri.queue_redraw_all();
            }
        }
    }

    fn device_added(
        &mut self,
        device_id: dev_t,
        path: &Path,
        niri: &mut Niri,
    ) -> anyhow::Result<()> {
        debug!("adding device: {device_id} {path:?}");

        let node = DrmNode::from_dev_id(device_id)?;

        if node == self.primary_node {
            debug!("this is the primary node");
        }

        // Only consider primary node on udev event
        // https://gitlab.freedesktop.org/wlroots/wlroots/-/commit/768fbaad54027f8dd027e7e015e8eeb93cb38c52
        if node.ty() != NodeType::Primary {
            debug!("not a primary node, skipping");
            return Ok(());
        }

        if self.ignored_nodes.contains(&node) {
            debug!("node is ignored, skipping");
            return Ok(());
        }

        let _span = tracy_client::span!("Tty::device_added");

        let open_flags = OFlags::RDWR | OFlags::CLOEXEC | OFlags::NOCTTY | OFlags::NONBLOCK;
        let fd = {
            let _span = tracy_client::span!("LibSeatSession::open");
            self.session.open(path, open_flags)
        }?;
        let device_fd = DrmDeviceFd::new(DeviceFd::from(fd));

        // KMS plane color pipelines are only visible to clients that ask for them before the
        // device's properties are read. They also replace COLOR_ENCODING / COLOR_RANGE, so only
        // opt in where the YCbCr path through the pipeline is known to work.
        let color_pipeline_cap = !self.config.borrow().debug.disable_kms_color_pipeline
            && is_nvidia_drm(&device_fd)
            && enable_plane_color_pipeline_cap(&device_fd);
        if color_pipeline_cap {
            debug!("enabled KMS plane color pipelines on {node}");
        }

        let (drm, drm_notifier) = {
            let _span = tracy_client::span!("DrmDevice::new");
            DrmDevice::new(device_fd.clone(), false)
        }?;
        let is_nvidia = drm
            .get_driver()
            .map(|driver| {
                driver.name().to_string_lossy() == "nvidia-drm"
                    || driver
                        .name()
                        .to_string_lossy()
                        .to_ascii_lowercase()
                        .contains("nvidia")
            })
            .unwrap_or(false);
        if is_nvidia {
            info!("detected NVIDIA DRM device on {node}");
        }
        let gbm = {
            let _span = tracy_client::span!("GbmDevice::new");
            GbmDevice::new(device_fd.device_fd())
        }?;

        let mut try_initialize_gpu = || {
            let display = unsafe { EGLDisplay::new(gbm.clone())? };
            let egl_device = EGLDevice::device_for_display(&display)?;

            // Software EGL devices (e.g., llvmpipe/softpipe) are rejected for now. They have some
            // problems (segfault on importing dmabufs from other renderers) and need to be
            // excluded from some places like DRM leasing.
            ensure!(
                !egl_device.is_software(),
                "software EGL renderers are skipped"
            );

            let render_node = egl_device
                .try_get_render_node()
                .ok()
                .flatten()
                .unwrap_or(node);
            self.gpu_manager
                .as_mut()
                .add_node(render_node, gbm.clone())
                .context("error adding render node to GPU manager")?;

            Ok(render_node)
        };

        let render_node = match try_initialize_gpu() {
            Ok(render_node) => {
                debug!("got render node: {render_node}");
                Some(render_node)
            }
            Err(err) => {
                debug!("failed to initialize renderer, falling back to primary gpu: {err:?}");
                None
            }
        };

        if render_node == Some(self.primary_render_node) && self.dmabuf_global.is_none() {
            let render_node = self.primary_render_node;
            debug!("initializing the primary renderer");

            let mut renderer = self
                .gpu_manager
                .single_renderer(&render_node)
                .context("error creating renderer")?;

            if let Err(err) = renderer.bind_wl_display(&niri.display_handle) {
                // wl_drm is on its way out so this is expected on most modern distros.
                trace!("error binding legacy EGL to wl_display: {err}");
            } else {
                debug!("bound legacy EGL to wl_display");
            }

            let gles_renderer = renderer.as_gles_renderer();
            resources::init(gles_renderer);
            shaders::init(gles_renderer);

            let config = self.config.borrow();
            if let Some(src) = config.animations.window_resize.custom_shader.as_deref() {
                shaders::set_custom_resize_program(gles_renderer, Some(src));
            }
            if let Some(src) = config.animations.window_close.custom_shader.as_deref() {
                shaders::set_custom_close_program(gles_renderer, Some(src));
            }
            if let Some(src) = config.animations.window_open.custom_shader.as_deref() {
                shaders::set_custom_open_program(gles_renderer, Some(src));
            }
            drop(config);

            niri.update_shaders();

            // Create the dmabuf global.
            let primary_formats = renderer.dmabuf_formats();
            let default_feedback =
                DmabufFeedbackBuilder::new(render_node.dev_id(), primary_formats.clone())
                    .build()
                    .context("error building default dmabuf feedback")?;
            let dmabuf_global = niri
                .dmabuf_state
                .create_global_with_default_feedback::<State>(
                    &niri.display_handle,
                    &default_feedback,
                );
            assert!(self.dmabuf_global.replace(dmabuf_global).is_none());

            // DRM syncobj applies to dmabuf-backed buffers, so expose it alongside
            // dmabuf using the same primary DRM import device.
            niri.update_drm_syncobj_state(drm.device_fd().clone());

            // Update the dmabuf feedbacks for all surfaces.
            for (node, device) in self.devices.iter_mut() {
                for surface in device.surfaces.values_mut() {
                    match surface_dmabuf_feedback(
                        &surface.compositor,
                        primary_formats.clone(),
                        self.primary_render_node,
                        device.render_node,
                        *node,
                    ) {
                        Ok(feedback) => {
                            surface.dmabuf_feedback = Some(feedback);
                        }
                        Err(err) => {
                            warn!("error building dmabuf feedback: {err:?}");
                        }
                    }
                }
            }
        }

        let allocator_gbm = if render_node.is_some() {
            gbm.clone()
        } else if let Some(primary_device) = self.devices.get(&self.primary_node) {
            primary_device.gbm.clone()
        } else {
            bail!("no allocator available for device");
        };
        let gbm_flags = GbmBufferFlags::RENDERING | GbmBufferFlags::SCANOUT;
        let allocator = GbmAllocator::new(allocator_gbm, gbm_flags);

        let token = niri
            .event_loop
            .insert_source(drm_notifier, move |event, meta, state| {
                let tty = state.backend.tty();
                match event {
                    DrmEvent::VBlank(crtc) => {
                        let meta = meta.expect("VBlank events must have metadata");
                        tty.on_vblank(&mut state.niri, node, crtc, meta);
                    }
                    DrmEvent::Error(error) => warn!("DRM error: {error}"),
                };
            })
            .unwrap();

        let drm_lease_state = DrmLeaseState::new::<State>(&niri.display_handle, &node)
            .map_err(|err| warn!("error initializing DRM leasing for {node}: {err:?}"))
            .ok();

        let device = OutputDevice {
            token,
            render_node,
            drm,
            gbm,
            allocator,
            is_nvidia,
            drm_scanner: DrmScanner::new(),
            surfaces: HashMap::new(),
            known_crtcs: HashMap::new(),
            drm_lease_state,
            active_leases: Vec::new(),
            non_desktop_connectors: HashSet::new(),
        };
        assert!(self.devices.insert(node, device).is_none());

        self.device_changed(device_id, niri, true);

        Ok(())
    }

    fn device_changed(&mut self, device_id: dev_t, niri: &mut Niri, cleanup: bool) {
        debug!("device changed: {device_id}");

        let Ok(node) = DrmNode::from_dev_id(device_id) else {
            warn!("error creating DrmNode");
            return;
        };

        if node.ty() != NodeType::Primary {
            debug!("not a primary node, skipping");
            return;
        }

        if self.ignored_nodes.contains(&node) {
            debug!("node is ignored, skipping");
            return;
        }

        let Some(device) = self.devices.get_mut(&node) else {
            if let Some(path) = node.dev_path() {
                warn!("unknown device; trying to add");

                if let Err(err) = self.device_added(device_id, &path, niri) {
                    warn!("error adding device: {err:?}");
                }
            } else {
                warn!("unknown device");
            }

            return;
        };

        // DrmScanner will preserve any existing connector-CRTC mapping.
        let scan_result = match device.drm_scanner.scan_connectors(&device.drm) {
            Ok(x) => x,
            Err(err) => {
                warn!("error scanning connectors: {err:?}");
                return;
            }
        };

        let mut added = Vec::new();
        let mut removed = Vec::new();
        for event in scan_result {
            match event {
                DrmScanEvent::Connected {
                    connector,
                    crtc: Some(crtc),
                } => {
                    let connector_name = format_connector_name(&connector);
                    let name = make_output_name(&device.drm, connector.handle(), connector_name);
                    debug!(
                        "new connector: {} \"{}\"",
                        &name.connector,
                        name.format_make_model_serial(),
                    );

                    // Assign an id to this crtc.
                    let id = OutputId::next();
                    added.push((crtc, CrtcInfo { id, name }));
                }
                DrmScanEvent::Disconnected {
                    crtc: Some(crtc), ..
                } => {
                    removed.push(crtc);
                }
                // Emitted when the list of connector modes changes at runtime.
                //
                // Some devices, notably USB-C docks with DP-MST/alt-mode, report Connected before
                // the EDID has been read, with an empty mode list. Then, at a later point, the
                // modes will be populated, at which point we'll get this Changed event.
                DrmScanEvent::Changed {
                    connector,
                    crtc: Some(crtc),
                } => {
                    let connector_name = format_connector_name(&connector);
                    let name = make_output_name(&device.drm, connector.handle(), connector_name);
                    debug!(
                        "connector changed: {} \"{}\"",
                        &name.connector,
                        name.format_make_model_serial(),
                    );

                    if !device.known_crtcs.contains_key(&crtc) {
                        // I guess this can happen if the connector initially wasn't mapped to a
                        // CRTC but then got mapped before being changed.
                        warn!("changed connector missing from known crtcs");
                    }

                    // We don't actually need to do anything here; on_output_config_changed() will
                    // take care of picking a new mode if needed.
                }
                _ => (),
            }
        }

        for crtc in &removed {
            self.connector_disconnected(niri, node, *crtc);
        }

        let Some(device) = self.devices.get_mut(&node) else {
            error!("device disappeared");
            return;
        };

        for crtc in removed {
            if device.known_crtcs.remove(&crtc).is_none() {
                error!("output ID missing for disconnected crtc: {crtc:?}");
            }
        }

        for (crtc, mut info) in added {
            // Make/model/serial can match exactly between different physical monitors. This doesn't
            // happen often, but our Layout does not support such duplicates and will panic.
            //
            // As a workaround, search for duplicates, and unname the new connectors if one is
            // found. Connector names are always unique.
            let name = &mut info.name;
            let formatted = name.format_make_model_serial_or_connector();
            for info in self.devices.values().flat_map(|d| d.known_crtcs.values()) {
                if info.name.matches(&formatted) {
                    let connector = mem::take(&mut name.connector);
                    warn!(
                        "new connector {connector} duplicates make/model/serial \
                         of existing connector {}, unnaming",
                        info.name.connector,
                    );
                    *name = OutputName {
                        connector,
                        make: None,
                        model: None,
                        serial: None,
                    };
                    break;
                }
            }

            // Insert it right away so next added connector will check against this one too.
            let device = self.devices.get_mut(&node).unwrap();
            device.known_crtcs.insert(crtc, info);
        }

        // If the device was just added or resumed, we need to cleanup any disconnected connectors
        // and planes.
        if cleanup {
            let device = self.devices.get(&node).unwrap();

            // Follow the logic in on_output_config_changed().
            let disable_laptop_panels = self.should_disable_laptop_panels(niri.is_lid_closed);
            let should_disable = |conn: &str| disable_laptop_panels && is_laptop_panel(conn);

            let config = self.config.borrow();
            let disable_monitor_names = config.debug.disable_monitor_names;

            let should_be_off = |crtc, conn: &connector::Info| {
                let output_name = device.known_crtc_name(&crtc, conn, disable_monitor_names);

                let config = config
                    .outputs
                    .find(&output_name)
                    .cloned()
                    .unwrap_or_default();

                config.off || should_disable(&output_name.connector)
            };

            if let Err(err) = device.cleanup_mismatching_resources(&should_be_off) {
                warn!("error cleaning up connectors: {err:?}");
            }

            let device = self.devices.get_mut(&node).unwrap();
            for surface in device.surfaces.values_mut() {
                // We aren't force-clearing the CRTCs, so we need to make the surfaces read the
                // updated state after a session resume. This also causes a full damage for the
                // next redraw.
                if let Err(err) = surface.compositor.reset_state() {
                    warn!("error resetting DrmCompositor state: {err:?}");
                }
                surface.compositor.reset_buffers();
                surface.last_cursor_state = None;
                if let Some(token) = surface.async_cursor_move_timer.take() {
                    niri.event_loop.remove(token);
                }
            }
        }

        // This will connect any new connectors if needed, and apply other changes, such as
        // connecting back the internal laptop monitor once it becomes the only monitor left.
        //
        // It will also call refresh_ipc_outputs(), which will catch the disconnected connectors
        // above.
        self.on_output_config_changed(niri);
    }

    fn device_removed(&mut self, device_id: dev_t, niri: &mut Niri) {
        debug!("removing device: {device_id}");

        let Ok(node) = DrmNode::from_dev_id(device_id) else {
            warn!("error creating DrmNode");
            return;
        };

        if node.ty() != NodeType::Primary {
            debug!("not a primary node, skipping");
            return;
        }

        let Some(device) = self.devices.get_mut(&node) else {
            warn!("unknown device");
            return;
        };

        let crtcs: Vec<_> = device
            .drm_scanner
            .crtcs()
            .map(|(_info, crtc)| crtc)
            .collect();

        for crtc in crtcs {
            self.connector_disconnected(niri, node, crtc);
        }

        let mut device = self.devices.remove(&node).unwrap();
        let device_fd = device.drm.device_fd().device_fd();

        if let Some(lease_state) = &mut device.drm_lease_state {
            lease_state.disable_global::<State>();
        }

        if let Some(render_node) = device.render_node {
            // Sometimes (Asahi DisplayLink), multiple primary nodes will correspond to the same
            // render node. In this case, we want to keep the render node active until the last
            // primary node that uses it is gone.
            let was_last = !self
                .devices
                .values()
                .any(|device| device.render_node == Some(render_node));

            if was_last && render_node == self.primary_render_node {
                debug!("destroying the primary renderer");

                match self.gpu_manager.single_renderer(&self.primary_render_node) {
                    Ok(mut renderer) => renderer.unbind_wl_display(),
                    Err(err) => {
                        warn!("error creating renderer during device removal: {err}");
                    }
                }

                // Disable and destroy the dmabuf global.
                if let Some(global) = self.dmabuf_global.take() {
                    niri.disable_drm_syncobj_state();

                    niri.dmabuf_state
                        .disable_global::<State>(&niri.display_handle, &global);
                    niri.event_loop
                        .insert_source(
                            Timer::from_duration(Duration::from_secs(10)),
                            move |_, _, state| {
                                state
                                    .niri
                                    .dmabuf_state
                                    .destroy_global::<State>(&state.niri.display_handle, global);
                                TimeoutAction::Drop
                            },
                        )
                        .unwrap();

                    // Clear the dmabuf feedbacks for all surfaces.
                    for device in self.devices.values_mut() {
                        for surface in device.surfaces.values_mut() {
                            surface.dmabuf_feedback = None;
                        }
                    }
                } else {
                    error!("dmabuf global was already missing");
                }
            }

            if was_last {
                self.gpu_manager.as_mut().remove_node(&render_node);
                // Trigger re-enumeration in order to remove the device from gpu_manager.
                let _ = self.gpu_manager.devices();
            }
        }

        niri.event_loop.remove(device.token);

        self.refresh_ipc_outputs(niri);

        drop(device);

        match TryInto::<OwnedFd>::try_into(device_fd) {
            Ok(fd) => {
                if let Err(err) = self.session.close(fd) {
                    warn!("error closing DRM device fd: {err:?}");
                }
            }
            Err(_) => {
                error!("unable to close DRM device cleanly: fd has unexpected references");
            }
        }
    }

    fn connector_connected(
        &mut self,
        niri: &mut Niri,
        node: DrmNode,
        connector: connector::Info,
        crtc: crtc::Handle,
    ) -> anyhow::Result<()> {
        let connector_name = format_connector_name(&connector);
        debug!("connecting connector: {connector_name}");

        let device = self.devices.get_mut(&node).context("missing device")?;

        let disable_monitor_names = self.config.borrow().debug.disable_monitor_names;
        let output_name = device.known_crtc_name(&crtc, &connector, disable_monitor_names);

        let non_desktop_prop = find_drm_property(&device.drm, connector.handle(), "non-desktop")
            .and_then(|(_, info, value)| info.value_type().convert_value(value).as_boolean())
            .unwrap_or(false);

        let config_drm_lease = self
            .config
            .borrow()
            .outputs
            .find(&output_name)
            .is_some_and(|o| o.drm_lease);

        if non_desktop_prop || config_drm_lease {
            debug!("output is non desktop");

            let description = output_name.format_description();
            if let Some(lease_state) = &mut device.drm_lease_state {
                lease_state.add_connector::<State>(connector.handle(), connector_name, description);
            }
            device
                .non_desktop_connectors
                .insert((connector.handle(), crtc));
            return Ok(());
        }

        let config = self
            .config
            .borrow()
            .outputs
            .find(&output_name)
            .cloned()
            .unwrap_or_default();

        for m in connector.modes() {
            trace!("{m:?}");
        }

        let mut mode = None;
        if let Some(modeline) = &config.modeline {
            match calculate_drm_mode_from_modeline(modeline) {
                Ok(x) => mode = Some(x),
                Err(err) => {
                    warn!("invalid custom modeline; falling back to advertised modes: {err:?}");
                }
            }
        }

        let (mode, fallback) = match mode {
            Some(x) => (x, false),
            None => pick_mode(&connector, config.mode).ok_or_else(|| anyhow!("no mode"))?,
        };

        if fallback {
            let target = config.mode.unwrap();
            warn!(
                "configured mode {}x{}{} could not be found, falling back to preferred",
                target.mode.width,
                target.mode.height,
                if let Some(refresh) = target.mode.refresh {
                    format!("@{refresh}")
                } else {
                    String::new()
                },
            );
        }

        debug!("picking mode: {mode:?}");

        let mut orientation = None;
        let mut color_caps = OutputColorCapabilities::default();
        if let Ok(mut props) = ConnectorProperties::try_new(&device.drm, connector.handle()) {
            color_caps = props.query_color_capabilities();
            set_connector_properties(&mut props, config.max_bpc, true);

            match props.get_panel_orientation() {
                Ok(x) => orientation = Some(x),
                Err(err) => {
                    trace!("couldn't get panel orientation: {err:?}");
                }
            }
        } else {
            warn!("failed to get connector properties");
        }

        debug!(
            "output {}: HDR supported={} (edid pq={}, type1={}, bt2020_rgb={}, max_lum={:?}, min_lum={:?}, drm_bt2020_cs={:?}, hdr_meta_prop={})",
            connector_name,
            color_caps.supports_hdr(),
            color_caps.edid.hdr_pq,
            color_caps.edid.hdr_type1,
            color_caps.edid.bt2020_rgb,
            color_caps.edid.desired_max_luminance,
            color_caps.edid.desired_min_luminance,
            color_caps.colorspace_bt2020_rgb,
            color_caps.has_hdr_metadata_prop,
        );

        let mut gamma_props = GammaProps::new(&device.drm, crtc)
            .map_err(|err| debug!("couldn't get gamma properties: {err:?}"))
            .ok();

        // Reset gamma in case it was set before.
        if let Some(gamma_props) = &mut gamma_props {
            if let Err(err) = gamma_props.set_gamma(&device.drm, None) {
                debug!("couldn't reset gamma: {err:?}");
            }
        }

        let surface = device
            .drm
            .create_surface(crtc, mode, &[connector.handle()])?;

        // Try to enable VRR if requested.
        match surface.vrr_supported(connector.handle()) {
            Ok(VrrSupport::Supported | VrrSupport::RequiresModeset) => {
                // Even if on-demand, we still disable it until later checks.
                let vrr = config.is_vrr_always_on();
                let word = if vrr { "enabling" } else { "disabling" };

                if let Err(err) = surface.use_vrr(vrr) {
                    warn!("error {} VRR: {err:?}", word);
                }
            }
            Ok(VrrSupport::NotSupported) => {
                if !config.is_vrr_always_off() {
                    warn!("cannot enable VRR because connector does not support it");
                }

                // Try to disable it anyway to work around a bug where resetting DRM state causes
                // vrr_capable to be reset to 0, potentially leaving VRR_ENABLED at 1.
                let _ = surface.use_vrr(false);
            }
            Err(err) => {
                warn!("error querying for VRR support: {err:?}");
            }
        }

        // Update the output mode.
        let (physical_width, physical_height) = connector.size().unwrap_or((0, 0));

        let output = Output::new(
            connector_name.clone(),
            PhysicalProperties {
                size: (physical_width as i32, physical_height as i32).into(),
                subpixel: connector.subpixel().into(),
                model: output_name.model.as_deref().unwrap_or("Unknown").to_owned(),
                make: output_name.make.as_deref().unwrap_or("Unknown").to_owned(),
                serial_number: output_name
                    .serial
                    .as_deref()
                    .unwrap_or("Unknown")
                    .to_owned(),
            },
        );

        let wl_mode = Mode::from(mode);
        output.change_current_state(Some(wl_mode), None, None, None);
        output.set_preferred(wl_mode);

        output
            .user_data()
            .insert_if_missing(|| TtyOutputState { node, crtc });
        output.user_data().insert_if_missing(|| output_name.clone());
        if let Some(x) = orientation {
            output.user_data().insert_if_missing(|| PanelOrientation(x));
        }

        let render_node = device.render_node.unwrap_or(self.primary_render_node);
        let renderer = self.gpu_manager.single_renderer(&render_node)?;
        let egl_context = renderer.as_ref().egl_context();
        let render_formats = egl_context.dmabuf_render_formats();

        // Filter out the CCS modifiers as they have increased bandwidth, causing some monitor
        // configurations to stop working.
        //
        // For display only devices, restrict to linear buffers for best compatibility.
        //
        // The invalid modifier attempt below should make this unnecessary in some cases, but it
        // would still be a bad idea to remove this until Smithay has some kind of full-device
        // modesetting test that is able to "downgrade" existing connector modifiers to get enough
        // bandwidth for a newly connected one.
        let render_formats = render_formats
            .iter()
            .copied()
            .filter(|format| {
                if device.render_node.is_none() {
                    return format.modifier == Modifier::Linear;
                }

                let is_ccs = matches!(
                    format.modifier,
                    Modifier::I915_y_tiled_ccs
                    // I915_FORMAT_MOD_Yf_TILED_CCS
                    | Modifier::Unrecognized(0x100000000000005)
                    | Modifier::I915_y_tiled_gen12_rc_ccs
                    | Modifier::I915_y_tiled_gen12_mc_ccs
                    // I915_FORMAT_MOD_Y_TILED_GEN12_RC_CCS_CC
                    | Modifier::Unrecognized(0x100000000000008)
                    // I915_FORMAT_MOD_4_TILED_DG2_RC_CCS
                    | Modifier::Unrecognized(0x10000000000000a)
                    // I915_FORMAT_MOD_4_TILED_DG2_MC_CCS
                    | Modifier::Unrecognized(0x10000000000000b)
                    // I915_FORMAT_MOD_4_TILED_DG2_RC_CCS_CC
                    | Modifier::Unrecognized(0x10000000000000c)
                );

                !is_ccs
            })
            .collect::<FormatSet>();

        let color_formats = if self.config.borrow().debug.disable_10bit_output {
            &SUPPORTED_COLOR_FORMATS[..]
        } else {
            &SUPPORTED_COLOR_FORMATS_10BIT[..]
        }
        .iter()
        .copied();

        // Create the compositor.
        let res = DrmCompositor::new(
            OutputModeSource::Auto(output.downgrade()),
            surface,
            None,
            device.allocator.clone(),
            GbmFramebufferExporter::new(device.gbm.clone(), device.render_node.into()),
            color_formats.clone(),
            // This is only used to pick a good internal format, so it can use the surface's render
            // formats, even though we only ever render on the primary GPU.
            render_formats.clone(),
            device.drm.cursor_size(),
            Some(device.gbm.clone()),
        );

        let mut compositor = match res {
            Ok(x) => x,
            Err(err) => {
                warn!("error creating DRM compositor, will try with invalid modifier: {err:?}");

                let render_formats = render_formats
                    .iter()
                    .copied()
                    .filter(|format| format.modifier == Modifier::Invalid)
                    .collect::<FormatSet>();

                // DrmCompositor::new() consumed the surface...
                let surface = device
                    .drm
                    .create_surface(crtc, mode, &[connector.handle()])?;

                DrmCompositor::new(
                    OutputModeSource::Auto(output.downgrade()),
                    surface,
                    None,
                    device.allocator.clone(),
                    GbmFramebufferExporter::new(device.gbm.clone(), device.render_node.into()),
                    color_formats,
                    render_formats,
                    device.drm.cursor_size(),
                    Some(device.gbm.clone()),
                )
                .context("error creating DRM compositor")?
            }
        };

        if self.debug_tint {
            compositor.set_debug_flags(DebugFlags::TINT);
        }
        compositor.set_keep_previous_frame_buffer(should_keep_previous_frame_buffer(
            &self.config.borrow().debug,
            device.is_nvidia,
        ));

        let mut dmabuf_feedback = None;
        if let Ok(primary_renderer) = self.gpu_manager.single_renderer(&self.primary_render_node) {
            let primary_formats = primary_renderer.dmabuf_formats();

            match surface_dmabuf_feedback(
                &compositor,
                primary_formats,
                self.primary_render_node,
                device.render_node,
                node,
            ) {
                Ok(feedback) => {
                    dmabuf_feedback = Some(feedback);
                }
                Err(err) => {
                    warn!("error building dmabuf feedback: {err:?}");
                }
            }
        }

        // Some buggy monitors replug upon powering off, so powering on here would prevent such
        // monitors from powering off. Therefore, we avoid unconditionally powering on.
        if !niri.monitors_active {
            if let Err(err) = compositor.clear() {
                warn!("error clearing drm surface: {err:?}");
            }
        }

        let vrr_enabled = compositor.vrr_enabled();

        let sdr_format = (compositor.format(), compositor.modifiers().to_vec());
        let fp16_modifiers: Vec<Modifier> = render_formats
            .iter()
            .filter(|format| format.code == Fourcc::Abgr16161616f)
            .map(|format| format.modifier)
            .collect();
        let crtc_color_caps = compositor.crtc_color_caps();
        let kms_color_base = !self.config.borrow().debug.disable_kms_color_pipeline
            && crtc_color_caps.pq_encode
            && compositor.primary_plane_has_color_pipeline()
            && !fp16_modifiers.is_empty();
        let kms_hdr_supported = kms_color_base;
        let kms_sdr_supported = kms_color_base && crtc_color_caps.regamma_lut_size >= 256;
        info!(
            "output {connector_name}: KMS color pipeline HDR {} / SDR {} (CRTC PQ encode: {}, \
             regamma LUT: {}, CTM: {}, primary plane pipelines: {}, FP16 render modifiers: {})",
            if kms_hdr_supported {
                "available"
            } else {
                "unavailable"
            },
            if kms_sdr_supported {
                "available"
            } else {
                "unavailable"
            },
            crtc_color_caps.pq_encode,
            crtc_color_caps.regamma_lut_size,
            crtc_color_caps.ctm,
            compositor.primary_plane_has_color_pipeline(),
            fp16_modifiers.len(),
        );

        let vblank_frame_name =
            tracy_client::FrameName::new_leak(format!("vblank on {connector_name}"));
        let time_since_presentation_plot_name = tracy_client::PlotName::new_leak(format!(
            "{connector_name} time since presentation, ms"
        ));
        let presentation_misprediction_plot_name = tracy_client::PlotName::new_leak(format!(
            "{connector_name} presentation misprediction, ms"
        ));
        let sequence_delta_plot_name =
            tracy_client::PlotName::new_leak(format!("{connector_name} sequence delta"));

        let surface = Surface {
            name: output_name,
            connector: connector.handle(),
            compositor,
            dmabuf_feedback,
            color_caps,
            linear_scene: LinearSceneBuffer::new(),
            hdr_metadata_blob: None,
            applied_hdr_active: false,
            applied_hdr_metadata: None,
            kms_hdr_supported,
            kms_sdr_supported,
            crtc_regamma_lut_size: crtc_color_caps.regamma_lut_size,
            kms_color_failed: false,
            applied_kms_color: false,
            applied_crtc_color: CrtcColor::default(),
            sdr_format,
            fp16_modifiers,
            gamma_suspended_for_color_pipeline: false,
            sdr_lut: SdrKmsLut::default(),
            gamma_props,
            pending_gamma_change: None,
            previous_wayland_buffer_timer: None,
            gpu_timer: GpuRenderTimer::new(),
            submitted_timing: SubmittedTiming::Unmeasured,
            last_cursor_state: None,
            last_async_cursor_move: None,
            async_cursor_move_timer: None,
            vblank_frame: None,
            vblank_frame_name,
            time_since_presentation_plot_name,
            presentation_misprediction_plot_name,
            sequence_delta_plot_name,
        };

        let res = device.surfaces.insert(crtc, surface);
        assert!(res.is_none(), "crtc must not have already existed");

        niri.add_output(output.clone(), Some(refresh_interval(mode)), vrr_enabled);

        // Initialize output color capabilities & apply HDR immediately if configured `hdr "on"`.
        let initial_hdr = config.hdr.0 == niri_ipc::HdrMode::On;
        self.apply_output_hdr(niri, &output, initial_hdr, None);

        if niri.monitors_active {
            // Redraw the new monitor.
            niri.event_loop.insert_idle(move |state| {
                // Guard against output disconnecting before the idle has a chance to run.
                if state.niri.output_state.contains_key(&output) {
                    state.niri.queue_redraw(&output);
                }
            });
        }

        Ok(())
    }

    fn connector_disconnected(&mut self, niri: &mut Niri, node: DrmNode, crtc: crtc::Handle) {
        let Some(device) = self.devices.get_mut(&node) else {
            debug!("disconnecting connector for crtc: {crtc:?}");
            error!("missing device");
            return;
        };

        let Some(mut surface) = device.surfaces.remove(&crtc) else {
            debug!("disconnecting connector for crtc: {crtc:?}");

            if let Some((conn, _)) = device
                .non_desktop_connectors
                .iter()
                .find(|(_, crtc_)| *crtc_ == crtc)
            {
                debug!("withdrawing non-desktop connector from DRM leasing");

                // Revoke any ongoing lease.
                device
                    .active_leases
                    .retain(|l| !l.connectors().any(|connector| connector == conn));

                let conn = *conn;
                device.non_desktop_connectors.remove(&(conn, crtc));

                if let Some(lease_state) = &mut device.drm_lease_state {
                    lease_state.withdraw_connector(conn);
                }
            } else {
                debug!("crtc wasn't enabled");
            }

            return;
        };

        debug!("disconnecting connector: {:?}", surface.name.connector);

        if let Some(token) = surface.previous_wayland_buffer_timer {
            niri.event_loop.remove(token);
        }
        if let Some(token) = surface.async_cursor_move_timer {
            niri.event_loop.remove(token);
        }
        if let Some(blob) = surface.hdr_metadata_blob {
            let _ = device.drm.destroy_property_blob(blob.get());
        }
        if let Ok(mut renderer) = self.gpu_manager.single_renderer(&self.primary_render_node) {
            surface.gpu_timer.cleanup(renderer.as_gles_renderer());
        }

        let output = niri
            .global_space
            .outputs()
            .find(|output| {
                let tty_state: &TtyOutputState = output.user_data().get().unwrap();
                tty_state.node == node && tty_state.crtc == crtc
            })
            .cloned();
        if let Some(output) = output {
            niri.remove_output(&output);
        } else {
            error!("missing output for crtc {crtc:?}");
        };
    }

    fn on_vblank(
        &mut self,
        niri: &mut Niri,
        node: DrmNode,
        crtc: crtc::Handle,
        meta: DrmEventMetadata,
    ) {
        let span = tracy_client::span!("Tty::on_vblank");

        let now = get_monotonic_time();

        let Some(device) = self.devices.get_mut(&node) else {
            // I've seen it happen.
            error!("missing device in vblank callback for crtc {crtc:?}");
            return;
        };

        let Some(surface) = device.surfaces.get_mut(&crtc) else {
            error!("missing surface in vblank callback for crtc {crtc:?}");
            return;
        };

        // Finish the Tracy frame, if any.
        drop(surface.vblank_frame.take());

        let name = &surface.name.connector;
        trace!("vblank on {name} {meta:?}");
        span.emit_text(name);

        let presentation_time = match meta.time {
            DrmEventTime::Monotonic(time) => time,
            DrmEventTime::Realtime(_) => {
                // Not supported.

                // This value will be ignored in the frame clock code.
                Duration::ZERO
            }
        };
        let presentation_time = if niri.config.borrow().debug.emulate_zero_presentation_time {
            Duration::ZERO
        } else {
            presentation_time
        };

        let message = if presentation_time.is_zero() {
            format!("vblank on {name}, presentation time unknown")
        } else if presentation_time > now {
            let diff = presentation_time - now;
            tracy_client::Client::running().unwrap().plot(
                surface.time_since_presentation_plot_name,
                -diff.as_secs_f64() * 1000.,
            );
            format!("vblank on {name}, presentation is {diff:?} later")
        } else {
            let diff = now - presentation_time;
            tracy_client::Client::running().unwrap().plot(
                surface.time_since_presentation_plot_name,
                diff.as_secs_f64() * 1000.,
            );
            format!("vblank on {name}, presentation was {diff:?} ago")
        };
        tracy_client::Client::running()
            .unwrap()
            .message(&message, 0);

        let Some(output) = niri
            .global_space
            .outputs()
            .find(|output| {
                let tty_state: &TtyOutputState = output.user_data().get().unwrap();
                tty_state.node == node && tty_state.crtc == crtc
            })
            .cloned()
        else {
            error!("missing output in global space for {name}");
            return;
        };

        let Some(output_state) = niri.output_state.get_mut(&output) else {
            error!("missing output state for {name}");
            return;
        };

        let refresh_interval = output_state.frame_clock.refresh_interval();

        let presentation_time = output_state
            .vblank_throttle
            .sanitize_presentation_time(presentation_time, now, refresh_interval);

        let time = if presentation_time.is_zero() {
            now
        } else {
            presentation_time
        };

        let presentation_mode = surface
            .compositor
            .pending_frame()
            .map(|frame| frame.presentation_mode);

        if presentation_mode != Some(PresentationMode::Async)
            && output_state
                .vblank_throttle
                .throttle(refresh_interval, time, move |state| {
                    let meta = DrmEventMetadata {
                        sequence: meta.sequence,
                        time: DrmEventTime::Monotonic(Duration::ZERO),
                    };

                    let tty = state.backend.tty();
                    tty.on_vblank(&mut state.niri, node, crtc, meta);
                })
        {
            // Throttled.
            return;
        }

        let redraw_needed = match mem::replace(&mut output_state.redraw_state, RedrawState::Idle) {
            RedrawState::WaitingForVBlank { redraw_needed } => redraw_needed,
            state @ (RedrawState::Idle
            | RedrawState::Queued { .. }
            | RedrawState::WaitingForEstimatedVBlank(_)
            | RedrawState::WaitingForEstimatedVBlankAndQueued(_)
            | RedrawState::WaitingForRenderTimer { .. }) => {
                // This is an error!() because it shouldn't happen, but on some systems it somehow
                // does. Kernel sending rogue vblank events?
                //
                // https://github.com/niri-wm/niri/issues/556
                // https://github.com/niri-wm/niri/issues/615
                error!(
                    "unexpected redraw state for output {name} (should be WaitingForVBlank); \
                     can happen when resuming from sleep or powering on monitors: {state:?}"
                );

                // Remove the leftover timer.
                if let RedrawState::WaitingForEstimatedVBlank(token)
                | RedrawState::WaitingForEstimatedVBlankAndQueued(token)
                | RedrawState::WaitingForRenderTimer { token, .. } = state
                {
                    niri.event_loop.remove(token);
                }

                true
            }
        };

        // Mark the last frame as submitted.
        let mut submitted_meta = None;
        match surface.compositor.frame_submitted() {
            Ok(SubmittedFrameData {
                presentation_feedbacks: mut feedback,
                target_presentation_time,
                scheduled_frame,
                vrr_at_submit,
                fifo_barriers,
            }) => {
                submitted_meta = Some((scheduled_frame, vrr_at_submit));

                let refresh = match refresh_interval {
                    Some(refresh) => {
                        if output_state.frame_clock.vrr() {
                            Refresh::Variable(refresh)
                        } else {
                            Refresh::Fixed(refresh)
                        }
                    }
                    None => Refresh::Unknown,
                };

                // FIXME: ideally should be monotonically increasing for a surface.
                let seq = meta.sequence as u64;
                let mut flags = wp_presentation_feedback::Kind::HwCompletion;

                if presentation_mode != Some(PresentationMode::Async) {
                    flags.insert(wp_presentation_feedback::Kind::Vsync);
                }

                if !presentation_time.is_zero() {
                    flags.insert(wp_presentation_feedback::Kind::HwClock);
                }

                feedback.presented::<_, smithay::utils::Monotonic>(time, refresh, seq, flags);

                if !presentation_time.is_zero() {
                    let misprediction_s =
                        presentation_time.as_secs_f64() - target_presentation_time.as_secs_f64();
                    tracy_client::Client::running().unwrap().plot(
                        surface.presentation_misprediction_plot_name,
                        misprediction_s * 1000.,
                    );
                }

                for (barrier, client) in fifo_barriers {
                    barrier.signal();
                    let _ = niri.blocker_cleared_tx.send(client);
                }
            }
            Err(FrameError::EmptyFrame) => (),
            Err(err) => {
                let err: SwapBuffersError = err.into();
                warn!("error marking frame as submitted: {err:?}");
            }
        }

        if let Some(token) = surface.previous_wayland_buffer_timer.take() {
            niri.event_loop.remove(token);
        }
        if surface.compositor.has_previous_wayland_buffer() {
            let delay = refresh_interval.unwrap_or(Duration::from_millis(8));
            let token = niri
                .event_loop
                .insert_source(Timer::from_duration(delay), move |_, _, state| {
                    let tty = state.backend.tty();
                    if let Some(device) = tty.devices.get_mut(&node) {
                        if let Some(surface) = device.surfaces.get_mut(&crtc) {
                            surface.previous_wayland_buffer_timer = None;
                            surface.compositor.release_previous_wayland_buffer();
                        }
                    }
                    TimeoutAction::Drop
                })
                .unwrap();
            surface.previous_wayland_buffer_timer = Some(token);
        }

        if let Some(last_sequence) = output_state.last_drm_sequence {
            let delta = meta.sequence as f64 - last_sequence as f64;
            tracy_client::Client::running()
                .unwrap()
                .plot(surface.sequence_delta_plot_name, delta);
        }
        output_state.last_drm_sequence = Some(meta.sequence);

        // Collect completed GPU render timestamps before updating the frame clock and scheduling
        // the next frame so the just-presented frame's GPU time is already accounted for.
        let timing = mem::take(&mut surface.submitted_timing);
        let actual_render_time = match timing {
            SubmittedTiming::Cpu(d) => RenderTimeSample::Measured(d),
            SubmittedTiming::Unmeasured => RenderTimeSample::Unmeasured,
            SubmittedTiming::GpuQuery(submitted) => {
                let mut sample = RenderTimeSample::Unmeasured;
                if let Ok(mut renderer) =
                    self.gpu_manager.single_renderer(&self.primary_render_node)
                {
                    surface
                        .gpu_timer
                        .collect(renderer.as_gles_renderer(), |slot, d| {
                            output_state.frame_clock.record_render_time(d);
                            if slot == submitted {
                                sample = RenderTimeSample::Measured(d);
                            }
                        });
                }
                if surface.gpu_timer.is_pending(submitted) {
                    RenderTimeSample::InFlight
                } else {
                    sample
                }
            }
        };

        let (scheduled_frame, vrr_at_submit) =
            submitted_meta.unwrap_or((None, output_state.frame_clock.vrr()));
        output_state.frame_clock.presented(
            presentation_time,
            scheduled_frame,
            actual_render_time,
            vrr_at_submit,
            presentation_mode == Some(PresentationMode::Async),
        );

        // A vblank moves the next presentation time on by a refresh, which may make pending
        // `wp_commit_timer_v1` commits due. Release them before this vblank's redraw instead of
        // racing their wake-up timer against it: if the redraw won, the commit would miss this
        // frame and its frame callback would go out a refresh late.
        if !niri.commit_timer_surfaces.is_empty() {
            niri.commit_timers_dirty = true;
        }

        if redraw_needed || output_state.unfinished_animations_remain {
            let vblank_frame = tracy_client::Client::running()
                .unwrap()
                .non_continuous_frame(surface.vblank_frame_name);
            surface.vblank_frame = Some(vblank_frame);

            niri.queue_redraw(&output);
        } else {
            let monitors_active = niri.monitors_active && self.is_active();
            niri.send_frame_callbacks(&output, monitors_active);
        }
    }

    pub fn seat_name(&self) -> String {
        self.session.seat()
    }

    pub fn with_primary_renderer<T>(
        &mut self,
        f: impl FnOnce(&mut GlesRenderer) -> T,
    ) -> Option<T> {
        let mut renderer = self
            .gpu_manager
            .single_renderer(&self.primary_render_node)
            .ok()?;
        Some(f(renderer.as_gles_renderer()))
    }

    pub fn primary_render_node(&mut self) -> Option<DrmNode> {
        // Only meaningful while the primary renderer exists.
        self.gpu_manager
            .single_renderer(&self.primary_render_node)
            .ok()
            .map(|_| self.primary_render_node)
    }

    pub fn render(
        &mut self,
        niri: &mut Niri,
        output: &Output,
        target_presentation_time: Duration,
        scheduled_frame: Option<ScheduledFrame>,
        redraw_start: Duration,
        shared_gpu_busy: &mut bool,
    ) -> RenderResult {
        let span = tracy_client::span!("Tty::render");

        let mut rv = RenderResult::Skipped;

        let tty_state: &TtyOutputState = output.user_data().get().unwrap();
        let Some(device) = self.devices.get_mut(&tty_state.node) else {
            error!("missing output device");
            return rv;
        };

        let Some(surface) = device.surfaces.get_mut(&tty_state.crtc) else {
            error!("missing surface");
            return rv;
        };

        span.emit_text(&surface.name.connector);

        // We'll put it back after successfully submitting a frame.
        // Otherwise, we won't be expecting a VBlank.
        let vblank_frame = surface.vblank_frame.take();
        if let Some(token) = surface.async_cursor_move_timer.take() {
            niri.event_loop.remove(token);
        }

        if !device.drm.is_active() {
            // This branch hits any time we try to render while the user had switched to a
            // different VT, so don't print anything here.
            return rv;
        }

        let mut renderer = match self.gpu_manager.renderer(
            &self.primary_render_node,
            &device.render_node.unwrap_or(self.primary_render_node),
            surface.compositor.format(),
        ) {
            Ok(renderer) => renderer,
            Err(err) => {
                warn!("error creating renderer for primary GPU: {err:?}");
                return rv;
            }
        };

        let output_color = niri.output_state.get(output).unwrap().color_state.clone();
        // HDR always needs the linear pipeline: the direct path cannot encode PQ, so a failure
        // there keeps the previous frame until `apply_output_hdr` falls back to SDR. SDR extras
        // are optional and degrade to the direct path when the pipeline is unusable.
        let linear_available = shaders::Shaders::get(&mut renderer).has_color_pipeline()
            && !surface.linear_scene.is_unavailable();
        if output_color.kms_color_pipeline && !linear_available {
            // Without the color programs the FP16 scene would be filled with unconverted
            // buffers; drop out of KMS color pipeline mode before rendering.
            if output_color.hdr_active {
                if !surface.linear_scene.is_unavailable() {
                    warn!("color programs unavailable, cannot composite the linear HDR scene");
                    surface.linear_scene.mark_unavailable();
                }
            } else {
                fall_back_from_kms_color_pipeline(
                    niri,
                    output,
                    &surface.name.connector,
                    &mut surface.kms_color_failed,
                );
            }
            return rv;
        }
        let use_linear_pipeline = output_color.hdr_active
            || output_color.kms_color_pipeline
            || (linear_available
                && (output_color.linear_compositing
                    || output_color.adjusts_sdr_saturation()
                    || niri.output_has_color_managed_surfaces(output)));

        // Render the elements with scanout color policy active so each WaylandSurfaceRenderElement
        // gets accurate zero-copy direct-scanout eligibility for this output's wire color space.
        // Also activate the linear color pipeline while collecting elements so EffectBuffer (xray),
        // OffscreenBuffer, and resize snapshots render directly in linear FP16 matching the scene.
        // Overlay planes take media surfaces by default (see OverlayPlanePolicy); the debug
        // options switch to every surface or turn overlays off.
        let overlay_policy = {
            let debug = &self.config.borrow().debug;
            if debug.disable_overlay_planes || debug.disable_direct_scanout {
                None
            } else if debug.enable_overlay_planes {
                Some(OverlayPlanePolicy::AllSurfaces)
            } else {
                Some(OverlayPlanePolicy::Media)
            }
        };

        set_scanout_color_policy(renderer.as_gles_renderer(), Some(output_color.clone()));
        set_overlay_plane_policy(renderer.as_gles_renderer(), overlay_policy);
        if use_linear_pipeline {
            activate_linear_color_pipeline(
                renderer.as_gles_renderer(),
                Arc::new(output_color.clone()),
            );
        }
        let mut elements = {
            let ctx = RenderCtx {
                renderer: &mut renderer,
                target: RenderTarget::Output,
                xray: None,
            };
            niri.render_to_vec(ctx, output, true)
        };
        if use_linear_pipeline {
            renderer.as_gles_renderer().clear_color_pipeline();
        }
        set_scanout_color_policy(renderer.as_gles_renderer(), None);
        set_overlay_plane_policy(renderer.as_gles_renderer(), None);

        // Visualize the damage, if enabled.
        if niri.debug_draw_damage {
            let output_state = niri.output_state.get_mut(output).unwrap();
            draw_damage(&mut output_state.debug_damage_tracker, &mut elements);
        }

        let (flags, presentation_mode) = {
            let debug = &self.config.borrow().debug;

            let primary_scanout_flag = if debug.restrict_primary_scanout_to_matching_format {
                FrameFlags::ALLOW_PRIMARY_PLANE_SCANOUT
            } else {
                FrameFlags::ALLOW_PRIMARY_PLANE_SCANOUT_ANY
            };
            let mut flags = primary_scanout_flag | FrameFlags::ALLOW_CURSOR_PLANE_SCANOUT;

            let presentation_mode = if debug.force_tearing || niri.output_allows_tearing(output) {
                PresentationMode::Async
            } else {
                PresentationMode::VSync
            };

            if overlay_policy.is_some() {
                flags.insert(FrameFlags::ALLOW_OVERLAY_PLANE_SCANOUT);
            }
            if debug.disable_direct_scanout {
                flags.remove(primary_scanout_flag);
                flags.remove(FrameFlags::ALLOW_OVERLAY_PLANE_SCANOUT);
            }
            let cursor_has_custom_color = matches!(
                niri.cursor_manager.cursor_image(),
                CursorImageStatus::Surface(s) if with_states(s, |states| {
                    crate::protocols::color_representation::get_surface_color_state(states)
                        .needs_color_pipeline()
                })
            );
            if debug.disable_cursor_plane
                || cursor_has_custom_color
                || niri.cursor_effects_active_on(output)
            {
                flags.remove(FrameFlags::ALLOW_CURSOR_PLANE_SCANOUT);
            }
            if debug.skip_cursor_only_updates_during_vrr {
                let output_state = niri.output_state.get(output).unwrap();
                if output_state.frame_clock.vrr() {
                    flags.insert(FrameFlags::SKIP_CURSOR_ONLY_UPDATES);
                }
            }

            (flags, presentation_mode)
        };

        // Hand them over to the DRM.
        let rendered_cursor_state = compute_cursor_state(niri, output).map(|s| s.last_state());
        let kms_color_pipeline = output_color.kms_color_pipeline;
        let drm_compositor = &mut surface.compositor;
        drm_compositor.set_cursor_color_transform(output_color.cursor_color_transform());
        let linear_scene = &mut surface.linear_scene;
        let queue_was_busy = *shared_gpu_busy;
        let mut did_gpu_composite = false;
        let mut gpu_frame = None;
        match drm_compositor.render_frame_with::<_, _, _>(
            &mut renderer,
            &elements,
            [0.; 4],
            flags,
            presentation_mode,
            |renderer, damage_tracker, dmabuf, age, elements, clear_color| {
                let mut on_render = |renderer: &mut TtyRenderer<'_>| {
                    // The linear pipeline can issue both scene and finalize passes.
                    if !mem::replace(&mut did_gpu_composite, true) {
                        *shared_gpu_busy = true;
                        // Retire stragglers from earlier vblanks only when compositing again.
                        let timer = &mut surface.gpu_timer;
                        if timer.has_pending() {
                            let clock = &mut niri.output_state.get_mut(output).unwrap().frame_clock;
                            timer.collect(renderer.as_gles_renderer(), |_, d| {
                                clock.record_render_time(d)
                            });
                        }
                        gpu_frame =
                            timer.begin(renderer.as_gles_renderer(), redraw_start, queue_was_busy);
                    }
                };
                let res = if kms_color_pipeline {
                    // The display engine encodes PQ, so the linear scene goes straight into the
                    // FP16 swapchain buffer without an Output Finalize pass.
                    linear_scene.clear();
                    activate_linear_color_pipeline(
                        renderer.as_gles_renderer(),
                        Arc::new(output_color.clone()),
                    );
                    let res = match renderer.bind(dmabuf) {
                        Ok(mut fb) => crate::render_helpers::on_render::render_output(
                            damage_tracker,
                            renderer,
                            &mut fb,
                            age,
                            elements,
                            clear_color,
                            None,
                            &mut on_render,
                        ),
                        Err(err) => Err(smithay::backend::renderer::damage::Error::Rendering(err)),
                    };
                    renderer.as_gles_renderer().clear_color_pipeline();
                    res
                } else if use_linear_pipeline {
                    // Use static TPDF IGN spatial dithering (frame_index = 0) so dark desktop UI
                    // never shimmers temporally on high-refresh OLED panels.
                    linear_scene.render_and_finalize(
                        renderer,
                        damage_tracker,
                        dmabuf,
                        age,
                        elements,
                        clear_color,
                        &output_color,
                        0,
                        &mut on_render,
                    )
                } else {
                    linear_scene.clear();
                    let mut fb = renderer
                        .bind(dmabuf)
                        .map_err(smithay::backend::renderer::damage::Error::Rendering)?;
                    crate::render_helpers::on_render::render_output(
                        damage_tracker,
                        renderer,
                        &mut fb,
                        age,
                        elements,
                        clear_color,
                        None,
                        &mut on_render,
                    )
                };
                // End on the same context before DRM bookkeeping or a synchronous fence wait.
                gpu_frame = gpu_frame.take().filter(|start| {
                    surface
                        .gpu_timer
                        .end_gpu(renderer.as_gles_renderer(), start)
                });
                res
            },
        ) {
            Ok(res) => {
                let next_cursor_state = if res.cursor_element.is_some() {
                    rendered_cursor_state
                } else {
                    None
                };

                let is_direct_scanout =
                    matches!(res.primary_element, PrimaryPlaneElement::Element(_));
                let needs_sync = res.needs_sync()
                    || self
                        .config
                        .borrow()
                        .debug
                        .wait_for_frame_completion_before_queueing;
                let mut sync_wait = None;
                if needs_sync {
                    if let PrimaryPlaneElement::Swapchain(element) = &res.primary_element {
                        let _span = tracy_client::span!("wait for completion");
                        let before_wait = get_monotonic_time();
                        match element.sync.wait() {
                            Ok(()) => {
                                sync_wait = Some(get_monotonic_time().saturating_sub(before_wait))
                            }
                            Err(err) => warn!("error waiting for frame completion: {err:?}"),
                        }
                    }
                }

                niri.update_primary_scanout_output(output, &res.states);
                if let Some(dmabuf_feedback) = surface.dmabuf_feedback.as_ref() {
                    niri.send_dmabuf_feedbacks(output, dmabuf_feedback, &res.states);
                }

                if !res.is_empty {
                    let presentation_feedbacks =
                        niri.take_presentation_feedbacks(output, &res.states);
                    let fifo_barriers = niri.get_fifo_barriers(output);
                    let vrr_at_submit = niri.output_state.get(output).unwrap().frame_clock.vrr();
                    let data = SubmittedFrameData {
                        presentation_feedbacks,
                        target_presentation_time,
                        scheduled_frame,
                        vrr_at_submit,
                        fifo_barriers,
                    };

                    match drm_compositor.queue_frame(data) {
                        Ok(()) => {
                            surface.last_cursor_state = next_cursor_state;
                            let cpu_total = get_monotonic_time().saturating_sub(redraw_start);
                            let output_state = niri.output_state.get_mut(output).unwrap();
                            surface.submitted_timing = if is_direct_scanout
                                || (did_gpu_composite && sync_wait.is_some() && !queue_was_busy)
                            {
                                // CPU wall time is complete when there was no composition or
                                // we synchronously waited for it; no query needs collecting.
                                output_state.frame_clock.record_render_time(cpu_total);
                                SubmittedTiming::Cpu(cpu_total)
                            } else if let Some(start) = gpu_frame {
                                // A contended fence can wait for the other output too. Its
                                // GPU work is already excluded by our start/end markers.
                                let cpu_submit =
                                    cpu_total.saturating_sub(sync_wait.unwrap_or_default());
                                SubmittedTiming::GpuQuery(
                                    surface.gpu_timer.commit_pending(start, cpu_submit),
                                )
                            } else {
                                // Don't evict compositing samples with cursor-plane-only updates.
                                SubmittedTiming::Unmeasured
                            };

                            let new_state = RedrawState::WaitingForVBlank {
                                redraw_needed: false,
                            };
                            match mem::replace(&mut output_state.redraw_state, new_state) {
                                RedrawState::Idle => unreachable!(),
                                RedrawState::Queued { .. } => (),
                                RedrawState::WaitingForVBlank { .. } => unreachable!(),
                                RedrawState::WaitingForEstimatedVBlank(_) => unreachable!(),
                                RedrawState::WaitingForEstimatedVBlankAndQueued(token) => {
                                    niri.event_loop.remove(token);
                                }
                                RedrawState::WaitingForRenderTimer { .. } => unreachable!(),
                            };

                            // We queued this frame successfully, so the current client buffers were
                            // latched. We can send frame callbacks now, since a new client commit
                            // will no longer overwrite this frame and will wait for a VBlank.
                            output_state.frame_callback_sequence =
                                output_state.frame_callback_sequence.wrapping_add(1);

                            // Put the Tracy frame back since we are expecting a VBlank.
                            surface.vblank_frame = vblank_frame;

                            return RenderResult::Submitted;
                        }
                        Err(err) => {
                            warn!("error queueing frame: {err}");
                            if kms_color_pipeline {
                                fall_back_from_kms_color_pipeline(
                                    niri,
                                    output,
                                    &surface.name.connector,
                                    &mut surface.kms_color_failed,
                                );
                            }

                            // This error can happen when we're trying to lock the session while on
                            // another TTY, switch to this TTY, then try to draw the first red
                            // background frame, and it fails to queue. In this case, the
                            // framebuffer is not cleared, and we must attempt to queue the frame
                            // again. Reset the buffer ages, so that the damage tracker doesn't
                            // prevent us from submitting the same red frame.
                            linear_scene.clear();
                            drm_compositor.reset_buffer_ages();
                            surface.last_cursor_state = None;
                        }
                    }
                } else {
                    surface.last_cursor_state = next_cursor_state;
                    rv = RenderResult::NoDamage;
                }
            }
            Err(err) => {
                surface.last_cursor_state = None;
                // Can fail if we switched to a different TTY.
                warn!("error rendering frame: {err}");
                if kms_color_pipeline && device.drm.is_active() {
                    fall_back_from_kms_color_pipeline(
                        niri,
                        output,
                        &surface.name.connector,
                        &mut surface.kms_color_failed,
                    );
                }
            }
        }

        rv
    }

    pub fn change_vt(&mut self, vt: i32) {
        if let Err(err) = self.session.change_vt(vt) {
            warn!("error changing VT: {err}");
        }
    }

    pub fn suspend(&self) {
        #[cfg(feature = "dbus")]
        if let Err(err) = suspend() {
            warn!("error suspending: {err:?}");
        }
    }

    pub fn toggle_debug_tint(&mut self) {
        self.debug_tint = !self.debug_tint;

        for device in self.devices.values_mut() {
            for surface in device.surfaces.values_mut() {
                let compositor = &mut surface.compositor;

                let mut flags = compositor.debug_flags();
                flags.set(DebugFlags::TINT, self.debug_tint);
                compositor.set_debug_flags(flags);
            }
        }
    }

    pub fn import_dmabuf(&mut self, dmabuf: &Dmabuf) -> bool {
        let mut renderer = match self.gpu_manager.single_renderer(&self.primary_render_node) {
            Ok(renderer) => renderer,
            Err(err) => {
                debug!("error creating renderer for primary GPU: {err:?}");
                return false;
            }
        };

        match renderer.import_dmabuf(dmabuf, None) {
            Ok(_texture) => {
                if dmabuf.node().is_none() {
                    dmabuf.set_node(Some(self.primary_render_node));
                }
                true
            }
            Err(err) => {
                debug!("error importing dmabuf: {err:?}");
                false
            }
        }
    }

    pub fn early_import(&mut self, surface: &WlSurface) {
        if let Err(err) = self.gpu_manager.early_import(
            // We always render on the primary GPU.
            self.primary_render_node,
            surface,
        ) {
            warn!("error doing early import: {err:?}");
        }
    }

    pub fn cleanup_texture_cache(&mut self) {
        if let Err(err) = self.gpu_manager.cleanup_texture_cache() {
            warn!("error cleaning up renderer cache: {err:?}");
        }
    }

    pub fn get_gamma_size(&self, output: &Output) -> anyhow::Result<u32> {
        let tty_state = output.user_data().get::<TtyOutputState>().unwrap();
        let crtc = tty_state.crtc;

        let device = self
            .devices
            .get(&tty_state.node)
            .context("missing device")?;

        let surface = device.surfaces.get(&crtc).context("missing surface")?;
        if let Some(gamma_props) = &surface.gamma_props {
            Ok(gamma_props.gamma_size())
        } else {
            // Setting gamma is not supported.
            Ok(0)
        }
    }

    pub fn set_gamma(&mut self, output: &Output, ramp: Option<Vec<u16>>) -> anyhow::Result<()> {
        let tty_state = output.user_data().get::<TtyOutputState>().unwrap();
        let crtc = tty_state.crtc;

        let device = self
            .devices
            .get_mut(&tty_state.node)
            .context("missing device")?;
        let surface = device.surfaces.get_mut(&crtc).context("missing surface")?;

        // Cannot change properties while the device is inactive.
        if !self.session.is_active() {
            surface.pending_gamma_change = Some(ramp);
            return Ok(());
        }

        surface.sdr_lut.set_ramp(&ramp);

        // While HDR or the KMS color pipeline is active, legacy CRTC GAMMA_LUT is kept cleared:
        // HDR applies white balance via CRTC CTM or Output Finalize, and SDR KMS composes the
        // full gamma ramp into NV_CRTC_REGAMMA_LUT. The saved ramp is restored when leaving both.
        if surface.applied_hdr_active || surface.applied_kms_color {
            if let Some(gamma_props) = surface.gamma_props.as_mut() {
                // Keep GammaProps' saved blob/ramp up to date while keeping CRTC LUT cleared.
                let _ = gamma_props.set_gamma(&device.drm, ramp);
                let _ = gamma_props.clear_temporary(&device.drm);
                surface.gamma_suspended_for_color_pipeline = true;
            }
            return Ok(());
        }

        let gamma_props = surface
            .gamma_props
            .as_mut()
            .context("setting gamma is not supported")?;
        gamma_props.set_gamma(&device.drm, ramp)
    }

    fn refresh_ipc_outputs(&self, niri: &mut Niri) {
        let _span = tracy_client::span!("Tty::refresh_ipc_outputs");

        let mut ipc_outputs = HashMap::new();
        let disable_monitor_names = self.config.borrow().debug.disable_monitor_names;

        for (node, device) in &self.devices {
            for (connector, crtc) in device.drm_scanner.crtcs() {
                let connector_name = format_connector_name(connector);
                let physical_size = connector.size();
                let output_name = device.known_crtc_name(&crtc, connector, disable_monitor_names);

                let surface = device.surfaces.get(&crtc);
                let current_crtc_mode = surface.map(|surface| surface.compositor.pending_mode());
                let mut current_mode = None;
                let mut is_custom_mode = false;

                let mut modes: Vec<niri_ipc::Mode> = connector
                    .modes()
                    .iter()
                    .filter(|m| !m.flags().contains(ModeFlags::INTERLACE))
                    .enumerate()
                    .map(|(idx, m)| {
                        if Some(*m) == current_crtc_mode {
                            current_mode = Some(idx);
                        }

                        niri_ipc::Mode {
                            width: m.size().0,
                            height: m.size().1,
                            refresh_rate: Mode::from(*m).refresh as u32,
                            is_preferred: m.mode_type().contains(ModeTypeFlags::PREFERRED),
                        }
                    })
                    .collect();

                if let Some(crtc_mode) = current_crtc_mode {
                    // Custom mode
                    if crtc_mode.mode_type().contains(ModeTypeFlags::USERDEF) {
                        modes.insert(
                            0,
                            niri_ipc::Mode {
                                width: crtc_mode.size().0,
                                height: crtc_mode.size().1,
                                refresh_rate: Mode::from(crtc_mode).refresh as u32,
                                is_preferred: false,
                            },
                        );
                        current_mode = Some(0);
                        is_custom_mode = true;
                    }

                    if current_mode.is_none() {
                        if crtc_mode.flags().contains(ModeFlags::INTERLACE) {
                            warn!("connector mode list missing current mode (interlaced)");
                        } else {
                            error!("connector mode list missing current mode");
                        }
                    }
                }

                let vrr_supported = surface
                    .map(|surface| {
                        matches!(
                            surface.compositor.vrr_supported(connector.handle()),
                            Ok(VrrSupport::Supported | VrrSupport::RequiresModeset)
                        )
                    })
                    .unwrap_or_else(|| {
                        is_vrr_capable(&device.drm, connector.handle()) == Some(true)
                    });
                let vrr_enabled = surface.is_some_and(|surface| surface.compositor.vrr_enabled());

                let logical = niri
                    .global_space
                    .outputs()
                    .find(|output| {
                        let tty_state: &TtyOutputState = output.user_data().get().unwrap();
                        tty_state.node == *node && tty_state.crtc == crtc
                    })
                    .map(logical_output);

                let id = device.known_crtcs.get(&crtc).map(|info| info.id);
                let id = id.unwrap_or_else(|| {
                    error!("crtc for connector {connector_name} missing from known");
                    OutputId::next()
                });

                let props = ConnectorProperties::try_new(&device.drm, connector.handle()).ok();
                let max_bpc = props.as_ref().and_then(|p| p.get_max_bpc());

                let output_obj = niri.global_space.outputs().find(|output| {
                    let tty_state: &TtyOutputState = output.user_data().get().unwrap();
                    tty_state.node == *node && tty_state.crtc == crtc
                });
                let output_color_state =
                    output_obj.and_then(|o| niri.output_state.get(o).map(|s| &s.color_state));

                let hdr_supported = surface
                    .map(|s| s.color_caps.supports_hdr())
                    .or_else(|| {
                        props
                            .as_ref()
                            .map(|p| p.query_color_capabilities().supports_hdr())
                    })
                    .unwrap_or(false);
                let hdr_enabled = output_color_state.is_some_and(|c| c.hdr_active);
                let hdr_mode = self
                    .config
                    .borrow()
                    .outputs
                    .find(&output_name)
                    .map(|o| o.hdr.0)
                    .unwrap_or_default();
                let max_luminance = output_color_state
                    .filter(|c| c.hdr_supported)
                    .map(|c| c.max_luminance);
                let sdr_max_luminance = output_color_state
                    .filter(|c| c.hdr_supported)
                    .map(|c| c.sdr_max_luminance);

                let ipc_output = niri_ipc::Output {
                    name: connector_name,
                    make: output_name.make.unwrap_or_else(|| "Unknown".into()),
                    model: output_name.model.unwrap_or_else(|| "Unknown".into()),
                    serial: output_name.serial,
                    physical_size,
                    modes,
                    current_mode,
                    is_custom_mode,
                    vrr_supported,
                    vrr_enabled,
                    logical,
                    max_bpc,
                    hdr_supported,
                    hdr_enabled,
                    hdr_mode,
                    max_luminance,
                    sdr_max_luminance,
                };

                ipc_outputs.insert(id, ipc_output);
            }
        }

        let mut guard = self.ipc_outputs.lock().unwrap();
        *guard = ipc_outputs;
        niri.ipc_outputs_changed = true;
    }

    pub fn ipc_outputs(&self) -> Arc<Mutex<IpcOutputMap>> {
        self.ipc_outputs.clone()
    }

    #[cfg(feature = "xdp-gnome-screencast")]
    pub fn primary_gbm_device(&self) -> Option<GbmDevice<DeviceFd>> {
        // Try to find a device corresponding to the primary render node.
        let device = self
            .devices
            .values()
            .find(|d| d.render_node == Some(self.primary_render_node));
        // Otherwise, try to get the device corresponding to the primary node.
        let device = device.or_else(|| self.devices.get(&self.primary_node));

        Some(device?.gbm.clone())
    }

    pub fn set_monitors_active(&mut self, active: bool) {
        // We only disable the CRTC here, this will also reset the
        // surface state so that the next call to `render_frame` will
        // always produce a new frame and `queue_frame` will change
        // the CRTC to active. This makes sure we always enable a CRTC
        // within an atomic operation.
        if active {
            return;
        }

        for device in self.devices.values_mut() {
            for surface in device.surfaces.values_mut() {
                surface.last_cursor_state = None;
                if let Err(err) = surface.compositor.clear() {
                    warn!("error clearing drm surface: {err:?}");
                }
            }
        }
    }

    pub fn is_active(&self) -> bool {
        self.session.is_active()
    }

    pub fn handle_cursor_move(&mut self, niri: &mut Niri) {
        let _span = tracy_client::span!("Tty::handle_cursor_move");

        if !self.is_active()
            || !niri.monitors_active
            || niri.dnd_icon.is_some()
            || niri.screenshot_ui.is_open()
            || niri.window_mru_ui.is_open()
            || !niri.pointer_visibility.is_visible()
            || niri.config.borrow().debug.disable_cursor_plane
        {
            niri.queue_redraw_all();
            return;
        }

        let Some(pointer) = niri.seat.get_pointer() else {
            niri.queue_redraw_all();
            return;
        };
        if pointer.is_grabbed() {
            niri.queue_redraw_all();
            return;
        }

        if niri.screencopy_state.queues().any(|q| !q.is_empty())
            || !niri.image_copy_capture_state.sessions().is_empty()
            || !niri.image_copy_capture_state.cursor_sessions().is_empty()
        {
            niri.queue_redraw_all();
            return;
        }
        #[cfg(feature = "xdp-gnome-screencast")]
        if !niri.casting.casts.is_empty() {
            niri.queue_redraw_all();
            return;
        }

        let pointer_pos = niri
            .tablet_cursor_location
            .unwrap_or_else(|| pointer.current_location());
        let Some((output, _)) = niri.output_under(pointer_pos) else {
            niri.queue_redraw_all();
            return;
        };
        let output = output.clone();
        // A normal redraw is needed on neighboring outputs the cursor can straddle, and
        // on any old CRTC whose hardware cursor must be cleared after a jump. An outer
        // edge has no such neighbor and stays on the async move path.
        let peers: Vec<_> = niri
            .global_space
            .outputs()
            .filter(|&peer| {
                peer != &output
                    && (niri
                        .global_space
                        .output_geometry(peer)
                        .is_some_and(|geo| cursor_margin_touches(pointer_pos, geo))
                        || niri.outputs_overlapping_pointer.contains(peer)
                        || peer
                            .user_data()
                            .get::<TtyOutputState>()
                            .and_then(|state| {
                                self.devices.get(&state.node)?.surfaces.get(&state.crtc)
                            })
                            .is_some_and(|surface| surface.last_cursor_state.is_some()))
            })
            .cloned()
            .collect();
        // refresh_pointer_outputs already queued the old and new software-effect
        // footprints. Still clear any hardware cursor left behind on a peer.
        if niri.cursor_effects_active_on(&output) || !peers.is_empty() {
            for peer in peers {
                niri.queue_redraw(&peer);
            }
            niri.queue_redraw(&output);
            return;
        }

        let Some(cursor_state) = compute_cursor_state(niri, &output) else {
            niri.queue_redraw_all();
            return;
        };

        let Some(tty_state) = output.user_data().get::<TtyOutputState>() else {
            niri.queue_redraw_all();
            return;
        };
        let node = tty_state.node;
        let crtc = tty_state.crtc;

        let Some(device) = self.devices.get_mut(&node) else {
            niri.queue_redraw(&output);
            return;
        };
        let Some(surface) = device.surfaces.get_mut(&crtc) else {
            niri.queue_redraw(&output);
            return;
        };

        let Some(last_cursor) = surface.last_cursor_state.as_ref() else {
            if let Some(token) = surface.async_cursor_move_timer.take() {
                niri.event_loop.remove(token);
            }
            niri.queue_redraw(&output);
            return;
        };

        let element_location = if last_cursor.fingerprint != cursor_state.fingerprint {
            // Queue a redraw to upload the new cursor image, but keep moving the currently
            // scanned-out hardware cursor via PIO with its own hotspot until the new frame flips.
            niri.queue_redraw(&output);
            cursor_state.location_for_hotspot(last_cursor.hotspot)
        } else {
            cursor_state.location()
        };

        if !niri.output_state.contains_key(&output) {
            return;
        }

        let now = get_monotonic_time();
        if let Some(last) = surface.last_async_cursor_move {
            let elapsed = now.saturating_sub(last);
            if elapsed < ASYNC_CURSOR_MOVE_MIN_INTERVAL {
                if surface.async_cursor_move_timer.is_none() {
                    let delay = ASYNC_CURSOR_MOVE_MIN_INTERVAL - elapsed;
                    let token = niri
                        .event_loop
                        .insert_source(Timer::from_duration(delay), move |_, _, state| {
                            if let Some(tty) = state.backend.tty_checked() {
                                if let Some(device) = tty.devices.get_mut(&node) {
                                    if let Some(surface) = device.surfaces.get_mut(&crtc) {
                                        surface.async_cursor_move_timer = None;
                                    }
                                }
                            }
                            state.niri.cursor_move_pending = true;
                            TimeoutAction::Drop
                        })
                        .unwrap();
                    surface.async_cursor_move_timer = Some(token);
                }
                return;
            }
        }

        if let Some(token) = surface.async_cursor_move_timer.take() {
            niri.event_loop.remove(token);
        }

        match surface.compositor.try_move_cursor_async(element_location) {
            AsyncCursorMove::Moved => {
                surface.last_async_cursor_move = Some(now);
            }
            AsyncCursorMove::Unchanged => (),
            AsyncCursorMove::NeedsRedraw => {
                niri.queue_redraw(&output);
            }
        }
    }

    pub fn set_output_on_demand_vrr(&mut self, niri: &mut Niri, output: &Output, enable_vrr: bool) {
        let _span = tracy_client::span!("Tty::set_output_on_demand_vrr");

        let output_state = niri.output_state.get_mut(output).unwrap();
        output_state.on_demand_vrr_enabled = enable_vrr;
        if output_state.frame_clock.vrr() == enable_vrr {
            return;
        }
        for (&node, device) in self.devices.iter_mut() {
            for (&crtc, surface) in device.surfaces.iter_mut() {
                let tty_state: &TtyOutputState = output.user_data().get().unwrap();
                if tty_state.node == node && tty_state.crtc == crtc {
                    let word = if enable_vrr { "enabling" } else { "disabling" };
                    if let Err(err) = surface.compositor.use_vrr(enable_vrr) {
                        warn!(
                            "output {:?}: error {} VRR: {err:?}",
                            surface.name.connector, word
                        );
                    }
                    output_state
                        .frame_clock
                        .set_vrr(surface.compositor.vrr_enabled());

                    self.refresh_ipc_outputs(niri);
                    return;
                }
            }
        }
    }

    pub fn apply_output_hdr(
        &mut self,
        niri: &mut Niri,
        output: &Output,
        requested_hdr: bool,
        passthrough_meta: Option<HdrStaticMetadataInfo>,
    ) {
        let _span = tracy_client::span!("Tty::apply_output_hdr");

        let Some(tty_state) = output.user_data().get::<TtyOutputState>() else {
            return;
        };
        let node = tty_state.node;
        let crtc = tty_state.crtc;

        let Some(device) = self.devices.get_mut(&node) else {
            return;
        };
        let Some(surface) = device.surfaces.get_mut(&crtc) else {
            return;
        };
        let Some(output_state) = niri.output_state.get_mut(output) else {
            return;
        };

        let caps = surface.color_caps.clone();
        // A failed HDR frame (missing color programs, FP16 refused) marks the scene buffer
        // unavailable; the next refresh then switches the connector back to SDR so the direct
        // path can render again with matching wire encoding.
        let hdr_supported = caps.supports_hdr() && !surface.linear_scene.is_unavailable();
        if requested_hdr && caps.supports_hdr() && !hdr_supported && surface.applied_hdr_active {
            warn!(
                "output {}: linear color pipeline unavailable, falling back to SDR",
                surface.name.connector
            );
        }
        let target_hdr = requested_hdr && hdr_supported;

        let config = self
            .config
            .borrow()
            .outputs
            .find(&surface.name)
            .cloned()
            .unwrap_or_default();

        // The wire depth follows the SDR swapchain: KMS color pipeline mode scans out FP16 but
        // the connector keeps its bit depth.
        let output_bpc: u8 = match surface.sdr_format.0 {
            Fourcc::Abgr2101010
            | Fourcc::Xbgr2101010
            | Fourcc::Argb2101010
            | Fourcc::Xrgb2101010 => 10,
            Fourcc::Abgr16161616f | Fourcc::Xbgr16161616f => 16,
            _ => 8,
        };

        let max_luminance = config
            .max_luminance
            .map(|x| x.0 as f32)
            .or(caps.edid.desired_max_luminance)
            .unwrap_or(DEFAULT_HDR_MAX_LUMINANCE)
            .clamp(100.0, 10000.0);
        let min_luminance = config
            .min_luminance
            .map(|x| x.0 as f32)
            .or(caps.edid.desired_min_luminance)
            .unwrap_or(0.0)
            .clamp(0.0, 50.0);
        let max_fall = config
            .max_frame_average_luminance
            .map(|x| x.0 as f32)
            .or(caps.edid.desired_max_fall)
            .unwrap_or(max_luminance)
            .clamp(min_luminance + 1.0, max_luminance);
        let sdr_max_luminance = config
            .sdr_max_luminance
            .map(|x| x.0 as f32)
            .unwrap_or(BT2408_REFERENCE_WHITE_NITS)
            .clamp(10.0, max_luminance);
        let sdr_min_luminance = config
            .sdr_min_luminance
            .map(|x| x.0 as f32)
            .unwrap_or(0.0)
            .clamp(0.0, sdr_max_luminance * 0.5);
        let sdr_eotf = match config.sdr_eotf {
            niri_ipc::SdrEotf::Gamma22 => SdrEotf::Gamma22,
            niri_ipc::SdrEotf::Srgb => SdrEotf::Srgb,
        };
        let sdr_saturation = config
            .sdr_saturation
            .map(|x| x.0 as f32)
            .unwrap_or(1.0)
            .clamp(0.0, 2.0);
        let dithering = config.dithering.unwrap_or(true);
        let linear_compositing = config.linear_compositing.unwrap_or(false);

        let mut color = output_state.color_state.clone();
        color.hdr_supported = hdr_supported;
        color.hdr_active = target_hdr;
        color.target_primaries = if target_hdr {
            Primaries::BT2020
        } else {
            Primaries::SRGB
        };
        color.max_luminance = max_luminance;
        color.min_luminance = min_luminance;
        color.max_fall = max_fall;
        color.sdr_max_luminance = sdr_max_luminance;
        color.sdr_min_luminance = sdr_min_luminance;
        color.sdr_eotf = sdr_eotf;
        color.sdr_saturation = sdr_saturation;
        color.dithering = dithering;
        color.linear_compositing = linear_compositing;
        color.output_bpc = output_bpc;
        color.gamma_white_balance =
            white_balance_from_gamma_ramp(surface.sdr_lut.ramp.as_deref());
        // The display re-evaluates its HDR mode (blanking on many monitors and TVs) whenever the
        // infoframe changes, so content metadata is only passed through when HDR turns on. While
        // HDR stays active (a fullscreen video on an output that was already in HDR, SDR white or
        // night light changes) the metadata sent at that point is kept.
        color.passthrough_hdr_metadata = if !target_hdr {
            None
        } else if surface.applied_hdr_active {
            output_state.color_state.passthrough_hdr_metadata
        } else {
            passthrough_meta
        };

        let desired_drm_meta = color.drm_hdr_metadata();

        // KMS color pipeline mode:
        // - HDR: the display engine encodes linear FP16 straight to ST 2084 PQ (+ CTM white balance).
        // - SDR with linear-compositing / saturation: the display engine encodes linear FP16
        //   straight to Gamma 2.2 / sRGB (and any active wlr-gamma-control ramp) via its
        //   logarithmic PQ VSS OLUT + NV_CRTC_REGAMMA_LUT, eliminating the Output Finalize pass.
        let want_kms_hdr = target_hdr && surface.kms_hdr_supported && !surface.kms_color_failed;
        let want_kms_sdr = !target_hdr
            && !surface.linear_scene.is_unavailable()
            && (linear_compositing || color.adjusts_sdr_saturation())
            && surface.kms_sdr_supported
            && !surface.kms_color_failed;
        let want_kms = want_kms_hdr || want_kms_sdr;
        let desired_crtc_color = if want_kms_hdr {
            CrtcColor {
                pq_divisor: Some(color.crtc_pq_divisor()),
                regamma_lut: None,
                ctm: color.crtc_ctm(),
            }
        } else if want_kms_sdr {
            CrtcColor {
                pq_divisor: Some(crate::color::SDR_CRTC_PQ_DIVISOR),
                regamma_lut: Some(surface.sdr_lut.get(surface.crtc_regamma_lut_size, &color)),
                ctm: None,
            }
        } else {
            CrtcColor::default()
        };

        let mut drm_changed = false;
        let needs_drm_update = self.session.is_active()
            && (target_hdr != surface.applied_hdr_active
                || (target_hdr && desired_drm_meta != surface.applied_hdr_metadata)
                || want_kms != surface.applied_kms_color
                || desired_crtc_color != surface.applied_crtc_color);

        if needs_drm_update {
            if target_hdr {
                let meta = desired_drm_meta.unwrap();
                let metadata_changed =
                    !surface.applied_hdr_active || surface.applied_hdr_metadata != Some(meta);
                // Keep the connector state as is when only the CRTC color changes.
                let reused_blob = surface
                    .hdr_metadata_blob
                    .filter(|_| !metadata_changed)
                    .map(|blob| property::Value::Blob(blob.get()));
                let blob_created = reused_blob.is_none();
                let blob = match reused_blob {
                    Some(blob) => Ok(blob),
                    None => device.drm.create_property_blob(&meta.to_drm_blob_struct()),
                };
                match blob {
                    Ok(property::Value::Blob(new_blob_id)) => {
                        let mut result = None;
                        if want_kms {
                            match apply_wire_encoding(
                                surface,
                                &device.allocator,
                                true,
                                caps.colorspace_bt2020_rgb,
                                Some(new_blob_id),
                                desired_crtc_color.clone(),
                            ) {
                                Ok(needs_modeset) => result = Some(Ok((needs_modeset, true))),
                                Err(err) => {
                                    warn!(
                                        "output {}: KMS color pipeline HDR failed, encoding on the GPU instead: {err:?}",
                                        surface.name.connector
                                    );
                                    surface.kms_color_failed = true;
                                }
                            }
                        }
                        let result = result.unwrap_or_else(|| {
                            apply_wire_encoding(
                                surface,
                                &device.allocator,
                                false,
                                caps.colorspace_bt2020_rgb,
                                Some(new_blob_id),
                                CrtcColor::default(),
                            )
                            .map(|needs_modeset| (needs_modeset, false))
                        });

                        match result {
                            Ok((needs_modeset, kms)) => {
                                if let Some(old_blob) = surface
                                    .hdr_metadata_blob
                                    .replace(NonZeroU64::new(new_blob_id).unwrap())
                                    .filter(|old| old.get() != new_blob_id)
                                {
                                    if let Err(err) =
                                        device.drm.destroy_property_blob(old_blob.get())
                                    {
                                        warn!("error destroying previous HDR_OUTPUT_METADATA blob: {err:?}");
                                    }
                                }
                                let encoding = if kms {
                                    "display engine (KMS color pipeline)"
                                } else {
                                    "GPU"
                                };
                                if !surface.applied_hdr_active {
                                    // Clear hardware CRTC gamma LUT while HDR is active so it does
                                    // not distort PQ wire encoding; white balance moves to the CRTC
                                    // CTM or the Output Finalize pass.
                                    if !surface.gamma_suspended_for_color_pipeline {
                                        if let Some(gamma_props) = surface.gamma_props.as_ref() {
                                            if let Err(err) =
                                                gamma_props.clear_temporary(&device.drm)
                                            {
                                                debug!(
                                                    "failed to clear gamma LUT entering HDR: {err:?}"
                                                );
                                            } else {
                                                surface.gamma_suspended_for_color_pipeline = true;
                                            }
                                        }
                                    }
                                    info!(
                                        "output {}: HDR enabled (BT.2020 PQ, {} bpc, peak {:.0} cd/m², SDR white {:.0} cd/m², encoding on {}, modeset={})",
                                        surface.name.connector,
                                        output_bpc,
                                        max_luminance,
                                        sdr_max_luminance,
                                        encoding,
                                        needs_modeset,
                                    );
                                } else if kms != surface.applied_kms_color {
                                    info!(
                                        "output {}: HDR encoding moved to {}",
                                        surface.name.connector, encoding
                                    );
                                } else if needs_modeset {
                                    warn!(
                                        "output {}: HDR output update needs a modeset (metadata changed: {metadata_changed})",
                                        surface.name.connector
                                    );
                                } else {
                                    debug!(
                                        "output {}: HDR output updated (metadata changed: {metadata_changed}, SDR white {:.0} cd/m²)",
                                        surface.name.connector, sdr_max_luminance
                                    );
                                }
                                surface.applied_hdr_active = true;
                                surface.applied_hdr_metadata = Some(meta);
                                surface.applied_kms_color = kms;
                                surface.applied_crtc_color = if kms {
                                    desired_crtc_color
                                } else {
                                    CrtcColor::default()
                                };
                                surface.linear_scene.clear();
                                drm_changed = true;
                            }
                            Err(err) => {
                                warn!(
                                    "output {}: failed to enable HDR via atomic DRM commit: {err:?}",
                                    surface.name.connector
                                );
                                if blob_created {
                                    let _ = device.drm.destroy_property_blob(new_blob_id);
                                }
                            }
                        }
                    }
                    Ok(_) => {
                        warn!("unexpected property value returned when creating HDR metadata blob");
                    }
                    Err(err) => {
                        warn!(
                            "output {}: failed to create HDR_OUTPUT_METADATA blob: {err:?}",
                            surface.name.connector
                        );
                    }
                }
            } else {
                let default_cs = caps.colorspace_default.or(Some(0));
                let mut result = None;
                if want_kms_sdr {
                    match apply_wire_encoding(
                        surface,
                        &device.allocator,
                        true,
                        default_cs,
                        Some(0),
                        desired_crtc_color.clone(),
                    ) {
                        Ok(needs_modeset) => result = Some(Ok((needs_modeset, true))),
                        Err(err) => {
                            warn!(
                                "output {}: KMS color pipeline SDR failed, encoding on the GPU instead: {err:?}",
                                surface.name.connector
                            );
                            surface.kms_color_failed = true;
                        }
                    }
                }
                let result = result.unwrap_or_else(|| {
                    apply_wire_encoding(
                        surface,
                        &device.allocator,
                        false,
                        default_cs,
                        Some(0),
                        CrtcColor::default(),
                    )
                    .map(|needs_modeset| (needs_modeset, false))
                });

                match result {
                    Ok((needs_modeset, kms)) => {
                        if let Some(old_blob) = surface.hdr_metadata_blob.take() {
                            if let Err(err) = device.drm.destroy_property_blob(old_blob.get()) {
                                warn!("error destroying HDR_OUTPUT_METADATA blob: {err:?}");
                            }
                        }
                        if kms {
                            if !surface.gamma_suspended_for_color_pipeline {
                                if let Some(gamma_props) = surface.gamma_props.as_ref() {
                                    if let Err(err) = gamma_props.clear_temporary(&device.drm) {
                                        debug!(
                                            "failed to clear legacy gamma LUT entering SDR KMS: {err:?}"
                                        );
                                    } else {
                                        surface.gamma_suspended_for_color_pipeline = true;
                                    }
                                }
                            }
                        } else if surface.gamma_suspended_for_color_pipeline {
                            surface.gamma_suspended_for_color_pipeline = false;
                            if let Some(gamma_props) = surface.gamma_props.as_ref() {
                                if let Err(err) = gamma_props.restore_gamma(&device.drm) {
                                    warn!("failed to restore gamma LUT exiting color pipeline: {err:?}");
                                }
                            }
                        }
                        let encoding = if kms {
                            "display engine (KMS color pipeline)"
                        } else {
                            "GPU"
                        };
                        if surface.applied_hdr_active {
                            info!(
                                "output {}: HDR disabled (SDR, encoding on {}, modeset={})",
                                surface.name.connector, encoding, needs_modeset
                            );
                        } else if kms != surface.applied_kms_color {
                            info!(
                                "output {}: SDR encoding moved to {} ({:?}, {} bpc, modeset={})",
                                surface.name.connector,
                                encoding,
                                sdr_eotf,
                                output_bpc,
                                needs_modeset,
                            );
                        }
                        surface.applied_hdr_active = false;
                        surface.applied_hdr_metadata = None;
                        surface.applied_kms_color = kms;
                        surface.applied_crtc_color = if kms {
                            desired_crtc_color
                        } else {
                            CrtcColor::default()
                        };
                        surface.linear_scene.clear();
                        drm_changed = true;
                    }
                    Err(err) => {
                        warn!(
                            "output {}: failed to configure SDR color state via atomic DRM commit: {err:?}",
                            surface.name.connector
                        );
                    }
                }
            }
        }

        // Do not publish the proposed wire encoding (or its image description)
        // until DRM accepts it. This also covers failed metadata-only updates.
        if target_hdr != surface.applied_hdr_active
            || (target_hdr && desired_drm_meta != surface.applied_hdr_metadata)
        {
            return;
        }
        color.kms_color_pipeline = surface.applied_kms_color;
        let desc_changed = color.rebuild_image_descriptions();
        let visual_changed = color != output_state.color_state;
        output_state.color_state = color;

        if desc_changed {
            niri.color_management_state.notify_output_changed(output);
            let output_state_ref = &niri.output_state;
            let layout_ref = &niri.layout;
            let root_map = &niri.root_surface;
            let default_desc = Arc::new(crate::color::ImageDescription::sdr_default(
                crate::color::TransferFunction::Gamma22,
            ));
            niri.color_management_state
                .refresh_all_surface_feedbacks(|surface| {
                    let root = root_map.get(surface).unwrap_or(surface);
                    let surf_out = layout_ref
                        .find_window_and_output(root)
                        .and_then(|(_, o)| o)
                        .or_else(|| layout_ref.active_output());
                    surf_out
                        .and_then(|o| output_state_ref.get(o))
                        .map(|s| s.color_state.preferred_image_desc.clone())
                        .unwrap_or_else(|| default_desc.clone())
                });
        }

        if drm_changed || visual_changed {
            self.refresh_ipc_outputs(niri);
            niri.queue_redraw(output);
        }
    }

    fn compute_ignored_nodes(&self) -> HashSet<DrmNode> {
        let mut ignored_nodes = ignored_nodes_from_config(&self.config.borrow());
        if ignored_nodes.remove(&self.primary_node)
            || ignored_nodes.remove(&self.primary_render_node)
        {
            warn!("ignoring the primary node or render node is not allowed");
        }
        ignored_nodes
    }

    pub fn update_ignored_nodes_config(&mut self, niri: &mut Niri) {
        let _span = tracy_client::span!("Tty::update_ignored_nodes_config");

        // If we're inactive, we can't do anything, but we'll recompute in ActivateSession.
        if !self.session.is_active() {
            return;
        }

        let ignored_nodes = self.compute_ignored_nodes();
        if ignored_nodes == self.ignored_nodes {
            return;
        }
        self.ignored_nodes = ignored_nodes;

        let mut device_list = self
            .udev_dispatcher
            .as_source_ref()
            .device_list()
            .map(|(device_id, path)| (device_id, path.to_owned()))
            .collect::<HashMap<_, _>>();

        let removed_devices = self
            .devices
            .keys()
            .filter(|node| {
                self.ignored_nodes.contains(node) || !device_list.contains_key(&node.dev_id())
            })
            .copied()
            .collect::<Vec<_>>();

        for node in removed_devices {
            device_list.remove(&node.dev_id());
            self.device_removed(node.dev_id(), niri);
        }

        for node in self.devices.keys() {
            device_list.remove(&node.dev_id());
        }

        for (device_id, path) in device_list {
            if let Err(err) = self.device_added(device_id, &path, niri) {
                warn!("error adding device {path:?}: {err:?}");
            }
        }
    }

    fn should_disable_laptop_panels(&self, is_lid_closed: bool) -> bool {
        if !is_lid_closed {
            return false;
        }

        let config = self.config.borrow();
        if !config.debug.keep_laptop_panel_on_when_lid_is_closed {
            // Check if any external monitor is connected.
            for device in self.devices.values() {
                for (connector, _crtc) in device.drm_scanner.crtcs() {
                    if !is_laptop_panel(&format_connector_name(connector)) {
                        return true;
                    }
                }
            }
        }

        false
    }

    pub fn on_output_config_changed(&mut self, niri: &mut Niri) {
        let _span = tracy_client::span!("Tty::on_output_config_changed");

        // If we're inactive, we can't do anything, so just set a flag for later.
        if !self.session.is_active() {
            self.update_output_config_on_resume = true;
            return;
        }
        self.update_output_config_on_resume = false;

        // Figure out if we should disable laptop panels.
        let disable_laptop_panels = self.should_disable_laptop_panels(niri.is_lid_closed);
        let should_disable = |connector: &str| disable_laptop_panels && is_laptop_panel(connector);

        let mut to_disconnect = vec![];
        let mut to_connect = vec![];

        for (&node, device) in &mut self.devices {
            let keep_prev_buf =
                should_keep_previous_frame_buffer(&self.config.borrow().debug, device.is_nvidia);
            for (&crtc, surface) in device.surfaces.iter_mut() {
                surface
                    .compositor
                    .set_keep_previous_frame_buffer(keep_prev_buf);
                if !keep_prev_buf {
                    if let Some(token) = surface.previous_wayland_buffer_timer.take() {
                        niri.event_loop.remove(token);
                    }
                }
                let config = self
                    .config
                    .borrow()
                    .outputs
                    .find(&surface.name)
                    .cloned()
                    .unwrap_or_default();
                if config.off || should_disable(&surface.name.connector) {
                    to_disconnect.push((node, crtc));
                    continue;
                }

                // Check if we need to change the mode.
                let Some(connector) = device.drm_scanner.connectors().get(&surface.connector)
                else {
                    error!("missing enabled connector in drm_scanner");
                    continue;
                };

                if config.drm_lease {
                    debug!(
                        "output {:?}: drm-lease enabled, reinitializing for leasing",
                        surface.name.connector
                    );
                    to_disconnect.push((node, crtc));
                    to_connect.push((node, connector.clone(), crtc, surface.name.clone()));
                    continue;
                }

                let mut mode = None;
                if let Some(modeline) = &config.modeline {
                    match calculate_drm_mode_from_modeline(modeline) {
                        Ok(x) => mode = Some(x),
                        Err(err) => {
                            warn!(
                                "output {:?}: invalid custom modeline; \
                                 falling back to advertised modes: {err:?}",
                                surface.name.connector
                            );
                        }
                    }
                }

                let (mode, fallback) = match mode {
                    Some(x) => (x, false),
                    None => match pick_mode(connector, config.mode) {
                        Some(result) => result,
                        None => {
                            warn!("couldn't pick mode for enabled connector");
                            continue;
                        }
                    },
                };

                if let Ok(mut props) = ConnectorProperties::try_new(&device.drm, surface.connector)
                {
                    set_connector_properties(&mut props, config.max_bpc, false);
                } else {
                    warn!("failed to get connector properties");
                }

                let change_mode = surface.compositor.pending_mode() != mode;

                let vrr_enabled = surface.compositor.vrr_enabled();
                let change_always_vrr = vrr_enabled != config.is_vrr_always_on();
                let is_on_demand_vrr = config.is_vrr_on_demand();

                if !change_mode && !change_always_vrr && !is_on_demand_vrr {
                    continue;
                }

                let output = niri
                    .global_space
                    .outputs()
                    .find(|output| {
                        let tty_state: &TtyOutputState = output.user_data().get().unwrap();
                        tty_state.node == node && tty_state.crtc == crtc
                    })
                    .cloned();
                let Some(output) = output else {
                    error!("missing output for crtc: {crtc:?}");
                    continue;
                };
                let Some(output_state) = niri.output_state.get_mut(&output) else {
                    error!("missing state for output {:?}", surface.name.connector);
                    continue;
                };

                if (is_on_demand_vrr && vrr_enabled != output_state.on_demand_vrr_enabled)
                    || (!is_on_demand_vrr && change_always_vrr)
                {
                    let vrr = !vrr_enabled;
                    let word = if vrr { "enabling" } else { "disabling" };
                    if let Err(err) = surface.compositor.use_vrr(vrr) {
                        warn!(
                            "output {:?}: error {} VRR: {err:?}",
                            surface.name.connector, word
                        );
                    }
                    output_state
                        .frame_clock
                        .set_vrr(surface.compositor.vrr_enabled());
                }

                if change_mode {
                    if fallback {
                        let target = config.mode.unwrap();
                        warn!(
                            "output {:?}: configured mode {}x{}{} could not be found, \
                             falling back to preferred",
                            surface.name.connector,
                            target.mode.width,
                            target.mode.height,
                            if let Some(refresh) = target.mode.refresh {
                                format!("@{refresh}")
                            } else {
                                String::new()
                            },
                        );
                    }

                    debug!(
                        "output {:?}: picking mode: {mode:?}",
                        surface.name.connector
                    );
                    if let Err(err) = surface.compositor.use_mode(mode) {
                        warn!("error changing mode: {err:?}");
                        continue;
                    }

                    let wl_mode = Mode::from(mode);
                    output.change_current_state(Some(wl_mode), None, None, None);
                    output.set_preferred(wl_mode);
                    output_state.frame_clock = FrameClock::new(
                        Some(refresh_interval(mode)),
                        surface.compositor.vrr_enabled(),
                    );
                    niri.output_resized(&output);
                }
            }

            let config = self.config.borrow();
            let disable_monitor_names = config.debug.disable_monitor_names;

            // stop leasing connectors iff presently leased & no longer configured for lease
            for &(conn, crtc) in &device.non_desktop_connectors {
                let Some(connector) = device.drm_scanner.connectors().get(&conn) else {
                    continue;
                };

                let output_name = device.known_crtc_name(&crtc, connector, disable_monitor_names);
                let output_config = config.outputs.find(&output_name);

                // Check if the output was disabled in the config.
                let off = output_config.is_some_and(|c| c.off);
                if off || should_disable(&output_name.connector) {
                    to_disconnect.push((node, crtc));
                    continue;
                }

                let non_desktop_prop = find_drm_property(&device.drm, conn, "non-desktop")
                    .and_then(|(_, info, value)| {
                        info.value_type().convert_value(value).as_boolean()
                    })
                    .unwrap_or(false);
                if non_desktop_prop {
                    continue; // always lease connectors w/ non-desktop prop
                }

                if output_config.is_some_and(|c| c.drm_lease) {
                    continue;
                }

                debug!(
                    "output {:?}: drm-lease disabled, reinitializing as desktop output",
                    output_name.connector
                );
                to_disconnect.push((node, crtc));
                to_connect.push((node, connector.clone(), crtc, output_name));
            }

            for (connector, crtc) in device.drm_scanner.crtcs() {
                // Check if connected.
                if connector.state() != connector::State::Connected {
                    continue;
                }

                // Check if already enabled.
                if device.surfaces.contains_key(&crtc)
                    || device
                        .non_desktop_connectors
                        .contains(&(connector.handle(), crtc))
                {
                    continue;
                }

                let output_name = device.known_crtc_name(&crtc, connector, disable_monitor_names);

                let config = config
                    .outputs
                    .find(&output_name)
                    .cloned()
                    .unwrap_or_default();

                if !(config.off || should_disable(&output_name.connector)) {
                    to_connect.push((node, connector.clone(), crtc, output_name));
                }
            }
        }

        for (node, crtc) in to_disconnect {
            self.connector_disconnected(niri, node, crtc);
        }

        // Sort by output name to get more predictable first focused output at initial compositor
        // startup, when multiple connectors appear at once.
        to_connect.sort_unstable_by(|a, b| a.3.compare(&b.3));

        for (node, connector, crtc, _name) in to_connect {
            if let Err(err) = self.connector_connected(niri, node, connector, crtc) {
                warn!("error connecting connector: {err:?}");
            }
        }

        self.refresh_ipc_outputs(niri);
    }

    pub fn get_device_from_node(&mut self, node: DrmNode) -> Option<&mut OutputDevice> {
        self.devices.get_mut(&node)
    }

    pub fn disconnected_connector_name_by_name_match(&self, target: &str) -> Option<OutputName> {
        let disable_monitor_names = self.config.borrow().debug.disable_monitor_names;
        for device in self.devices.values() {
            for (connector, crtc) in device.drm_scanner.crtcs() {
                // Check if connected.
                if connector.state() != connector::State::Connected {
                    continue;
                }

                // Check if already enabled.
                if device.surfaces.contains_key(&crtc)
                    || device
                        .non_desktop_connectors
                        .contains(&(connector.handle(), crtc))
                {
                    continue;
                }

                let output_name = device.known_crtc_name(&crtc, connector, disable_monitor_names);
                if output_name.matches(target) {
                    return Some(output_name);
                }
            }
        }

        None
    }
}

impl GammaProps {
    fn new(device: &DrmDevice, crtc: crtc::Handle) -> anyhow::Result<Self> {
        let mut gamma_lut = None;
        let mut gamma_lut_size = None;
        let mut ctm = None;

        let props = device
            .get_properties(crtc)
            .context("error getting properties")?;
        for (prop, value) in props {
            let Ok(info) = device.get_property(prop) else {
                continue;
            };

            let Ok(name) = info.name().to_str() else {
                continue;
            };

            match name {
                "GAMMA_LUT" => {
                    if matches!(info.value_type(), property::ValueType::Blob) {
                        gamma_lut = Some(prop);
                    } else {
                        debug!("wrong GAMMA_LUT value type");
                    }
                }
                "GAMMA_LUT_SIZE" => {
                    if matches!(info.value_type(), property::ValueType::UnsignedRange(_, _)) {
                        gamma_lut_size = Some(value as u32);
                    } else {
                        debug!("wrong GAMMA_LUT_SIZE value type");
                    }
                }
                "CTM" => {
                    if matches!(info.value_type(), property::ValueType::Blob) {
                        ctm = Some(prop);
                    } else {
                        debug!("wrong CTM value type");
                    }
                }
                _ => (),
            }
        }

        let mode = if let (Some(gamma_lut), Some(gamma_lut_size)) = (gamma_lut, gamma_lut_size) {
            GammaMode::Lut {
                gamma_lut,
                gamma_lut_size,
                previous_blob: None,
            }
        } else {
            // Try legacy gamma first.
            let info = device.get_crtc(crtc).context("error getting crtc info")?;
            let gamma_size = info.gamma_length();
            if gamma_size != 0 {
                GammaMode::Legacy {
                    gamma_size,
                    previous_ramp: None,
                }
            } else {
                let ctm = ctm.context("setting gamma is not supported")?;
                debug!(
                    "missing GAMMA_LUT and legacy gamma; using less accurate CTM for gamma control"
                );
                GammaMode::Ctm {
                    ctm,
                    previous_blob: None,
                }
            }
        };

        Ok(Self { crtc, mode })
    }

    fn gamma_size(&self) -> u32 {
        match &self.mode {
            GammaMode::Lut { gamma_lut_size, .. } => *gamma_lut_size,
            GammaMode::Legacy { gamma_size, .. } => *gamma_size,
            GammaMode::Ctm { .. } => 256, // Smallest size used by drivers.
        }
    }

    fn set_gamma(&mut self, device: &DrmDevice, gamma: Option<Vec<u16>>) -> anyhow::Result<()> {
        let _span = tracy_client::span!("GammaProps::set_gamma");

        let (prop, prop_name) = match &mut self.mode {
            GammaMode::Lut { gamma_lut, .. } => (*gamma_lut, "GAMMA_LUT"),
            GammaMode::Ctm { ctm, .. } => (*ctm, "CTM"),
            GammaMode::Legacy {
                gamma_size,
                previous_ramp,
            } => {
                set_gamma_for_crtc(device, self.crtc, *gamma_size, gamma.as_deref())?;
                *previous_ramp = gamma;
                return Ok(());
            }
        };

        let blob = if let Some(gamma) = gamma {
            let gamma_size = self.gamma_size() as usize;

            ensure!(gamma.len() == gamma_size * 3, "wrong gamma length");

            #[allow(non_camel_case_types)]
            #[repr(C)]
            #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
            pub struct drm_color_lut {
                pub red: u16,
                pub green: u16,
                pub blue: u16,
                pub reserved: u16,
            }
            #[allow(non_camel_case_types)]
            #[repr(C)]
            #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
            pub struct drm_color_ctm {
                pub matrix: [u64; 9],
            }

            let (red, rest) = gamma.split_at(gamma_size);
            let (green, blue) = rest.split_at(gamma_size);
            let blob = if let GammaMode::Lut { .. } = self.mode {
                let mut data = zip(zip(red, green), blue)
                    .map(|((&red, &green), &blue)| drm_color_lut {
                        red,
                        green,
                        blue,
                        reserved: 0,
                    })
                    .collect::<Vec<_>>();

                drm_ffi::mode::create_property_blob(device.as_fd(), cast_slice_mut(&mut data))
                    .context("error creating property blob")?
            } else {
                /// Transforms a u16 gamma value into a S31.32 value for the CTM matrix.
                fn from_u16_to_s31_32(value: u16) -> u64 {
                    let normalized = value as f64 / u16::MAX as f64;
                    (normalized * (1u64 << 32) as f64) as u64
                }

                // See https://invent.kde.org/plasma/kwin/-/commit/f2417a85233e1b7c1c68039230c45554f1069694
                // and https://melissawen.github.io/blog/2023/08/21/amd-steamdeck-colors
                // for context. Create an approximation for color conversion based on
                // a linear interpretation of the gamma ramp received.
                let mut data = drm_color_ctm {
                    matrix: [
                        from_u16_to_s31_32(red[gamma_size - 1]),
                        0,
                        0,
                        0,
                        from_u16_to_s31_32(green[gamma_size - 1]),
                        0,
                        0,
                        0,
                        from_u16_to_s31_32(blue[gamma_size - 1]),
                    ],
                };

                drm_ffi::mode::create_property_blob(device.as_fd(), bytes_of_mut(&mut data))
                    .context("error creating property blob")?
            };
            NonZeroU64::new(u64::from(blob.blob_id))
        } else {
            None
        };

        {
            let _span = tracy_client::span!("set_property");

            let blob = blob.map(NonZeroU64::get).unwrap_or(0);
            device
                .set_property(self.crtc, prop, property::Value::Blob(blob).into())
                .with_context(|| format!("error setting {prop_name}"))
                .inspect_err(|_| {
                    if blob != 0 {
                        // Destroy the blob we just allocated.
                        if let Err(err) = device.destroy_property_blob(blob) {
                            warn!("error destroying {prop_name} property blob: {err:?}");
                        }
                    }
                })?;
        }

        if let GammaMode::Lut { previous_blob, .. } | GammaMode::Ctm { previous_blob, .. } =
            &mut self.mode
        {
            if let Some(blob) = mem::replace(previous_blob, blob) {
                if let Err(err) = device.destroy_property_blob(blob.get()) {
                    warn!("error destroying previous {prop_name} blob: {err:?}");
                }
            }
        } else {
            // Legacy early-returns at the start of the function.
            unreachable!();
        }

        Ok(())
    }

    fn restore_gamma(&self, device: &DrmDevice) -> anyhow::Result<()> {
        let _span = tracy_client::span!("GammaProps::restore_gamma");

        match &self.mode {
            GammaMode::Lut {
                gamma_lut,
                previous_blob,
                ..
            } => {
                let blob = previous_blob.map(NonZeroU64::get).unwrap_or(0);
                device
                    .set_property(self.crtc, *gamma_lut, property::Value::Blob(blob).into())
                    .context("error setting GAMMA_LUT")?;
            }
            GammaMode::Ctm { ctm, previous_blob } => {
                let blob = previous_blob.map(NonZeroU64::get).unwrap_or(0);
                device
                    .set_property(self.crtc, *ctm, property::Value::Blob(blob).into())
                    .context("error setting CTM")?;
            }
            GammaMode::Legacy {
                gamma_size,
                previous_ramp,
            } => {
                set_gamma_for_crtc(device, self.crtc, *gamma_size, previous_ramp.as_deref())?;
            }
        }

        Ok(())
    }

    /// Temporarily resets the CRTC hardware gamma LUT / CTM to identity without discarding the
    /// saved ramp so it can be restored cleanly via [`Self::restore_gamma`] upon exiting HDR.
    fn clear_temporary(&self, device: &DrmDevice) -> anyhow::Result<()> {
        match &self.mode {
            GammaMode::Lut { gamma_lut, .. } => {
                device
                    .set_property(self.crtc, *gamma_lut, property::Value::Blob(0).into())
                    .context("error clearing GAMMA_LUT")?;
            }
            GammaMode::Ctm { ctm, .. } => {
                device
                    .set_property(self.crtc, *ctm, property::Value::Blob(0).into())
                    .context("error clearing CTM")?;
            }
            GammaMode::Legacy { gamma_size, .. } => {
                set_gamma_for_crtc(device, self.crtc, *gamma_size, None)?;
            }
        }
        Ok(())
    }
}

fn primary_node_from_render_node(path: &Path) -> Option<(DrmNode, DrmNode)> {
    match DrmNode::from_path(path) {
        Ok(node) => {
            if node.ty() == NodeType::Render {
                match node.node_with_type(NodeType::Primary) {
                    Some(Ok(primary_node)) => {
                        return Some((primary_node, node));
                    }
                    Some(Err(err)) => {
                        warn!("error opening primary node for render node {path:?}: {err:?}");
                    }
                    None => {
                        warn!("error opening primary node for render node {path:?}");
                    }
                }
            } else {
                warn!("DRM node {path:?} is not a render node");

                // Gracefully handle misconfiguration on regular desktop systems.
                if let Some(Ok(render_node)) = node.node_with_type(NodeType::Render) {
                    return Some((node, render_node));
                }

                warn!("could not get render node for DRM node {path:?}; proceeding anyway");
                return Some((node, node));
            }
        }
        Err(err) => {
            warn!("error opening {path:?} as DRM node: {err:?}");
        }
    }

    None
}

fn primary_node_from_config(config: &Config) -> Option<(DrmNode, DrmNode)> {
    let path = config.debug.render_drm_device.as_ref()?;
    debug!("attempting to use render node from config: {path:?}");

    primary_node_from_render_node(path)
}

fn ignored_nodes_from_config(config: &Config) -> HashSet<DrmNode> {
    let mut disabled_nodes = HashSet::new();

    for path in &config.debug.ignored_drm_devices {
        if let Some((primary_node, render_node)) = primary_node_from_render_node(path) {
            disabled_nodes.insert(primary_node);
            disabled_nodes.insert(render_node);
        }
    }

    disabled_nodes
}

fn surface_dmabuf_feedback(
    compositor: &GbmDrmCompositor,
    primary_formats: FormatSet,
    primary_render_node: DrmNode,
    surface_render_node: Option<DrmNode>,
    surface_scanout_node: DrmNode,
) -> Result<SurfaceDmabufFeedback, io::Error> {
    let surface = compositor.surface();
    let planes = surface.planes();

    let primary_plane_formats = surface.plane_info().formats.clone();
    let primary_or_overlay_plane_formats = primary_plane_formats
        .iter()
        .chain(planes.overlay.iter().flat_map(|p| p.formats.iter()))
        .copied()
        .collect::<FormatSet>();
    let primary_async_formats = surface
        .plane_info()
        .formats_async
        .clone()
        .unwrap_or_else(|| primary_plane_formats.clone());
    let primary_or_overlay_async_formats = primary_async_formats
        .iter()
        .chain(
            planes
                .overlay
                .iter()
                .flat_map(|p| p.formats_async.as_ref().unwrap_or(&p.formats).iter()),
        )
        .copied()
        .collect::<FormatSet>();

    // We limit the scan-out trache to formats we can also render from so that there is always a
    // fallback render path available in case the supplied buffer can not be scanned out directly.
    let mut primary_scanout_formats = primary_plane_formats
        .intersection(&primary_formats)
        .copied()
        .collect::<Vec<_>>();
    let mut primary_or_overlay_scanout_formats = primary_or_overlay_plane_formats
        .intersection(&primary_formats)
        .copied()
        .collect::<Vec<_>>();
    let mut primary_scanout_async_formats = primary_async_formats
        .intersection(&primary_formats)
        .copied()
        .collect::<Vec<_>>();
    let mut primary_or_overlay_scanout_async_formats = primary_or_overlay_async_formats
        .intersection(&primary_formats)
        .copied()
        .collect::<Vec<_>>();

    // HACK: AMD iGPU + dGPU systems share some modifiers between the two, and yet cross-device
    // buffers produce a glitched scanout if the modifier is not Linear...
    //
    // Also limit scan-out formats to Linear if we have a device without a render node (i.e.
    // we're rendering on a different device).
    if surface_render_node != Some(primary_render_node) {
        primary_scanout_formats.retain(|f| f.modifier == Modifier::Linear);
        primary_or_overlay_scanout_formats.retain(|f| f.modifier == Modifier::Linear);
        primary_scanout_async_formats.retain(|f| f.modifier == Modifier::Linear);
        primary_or_overlay_scanout_async_formats.retain(|f| f.modifier == Modifier::Linear);
    }

    let builder = DmabufFeedbackBuilder::new(primary_render_node.dev_id(), primary_formats);

    trace!(
        "primary scanout formats: {}, overlay adds: {}",
        primary_scanout_formats.len(),
        primary_or_overlay_scanout_formats.len() - primary_scanout_formats.len(),
    );

    // Prefer the primary-plane-only formats, then primary-or-overlay-plane formats. This will
    // increase the chance of scanning out a client even when its surface is not offered to overlay
    // planes (only media surfaces are by default).
    let scanout = builder
        .clone()
        .add_preference_tranche(
            surface_scanout_node.dev_id(),
            TrancheFlags::Scanout,
            primary_scanout_formats,
            4..=6,
        )
        .add_preference_tranche(
            surface_scanout_node.dev_id(),
            TrancheFlags::Scanout,
            primary_or_overlay_scanout_formats,
            4..=6,
        )
        .build()?;
    let r#async = builder
        .clone()
        .add_preference_tranche(
            surface_scanout_node.dev_id(),
            TrancheFlags::Scanout,
            primary_scanout_async_formats,
            4..=6,
        )
        .add_preference_tranche(
            surface_scanout_node.dev_id(),
            TrancheFlags::Scanout,
            primary_or_overlay_scanout_async_formats,
            4..=6,
        )
        .build()?;

    // If this is the primary node surface, send scanout formats in both tranches to avoid
    // duplication.
    let render = if surface_render_node == Some(primary_render_node) {
        scanout.clone()
    } else {
        builder.build()?
    };

    Ok(SurfaceDmabufFeedback {
        render,
        scanout,
        r#async,
    })
}

fn find_drm_property(
    drm: &DrmDevice,
    resource: impl ResourceHandle,
    name: &str,
) -> Option<(property::Handle, property::Info, property::RawValue)> {
    let props = match drm.get_properties(resource) {
        Ok(props) => props,
        Err(err) => {
            warn!("error getting properties: {err:?}");
            return None;
        }
    };

    props.into_iter().find_map(|(handle, value)| {
        let info = drm.get_property(handle).ok()?;
        let n = info.name().to_str().ok()?;

        (n == name).then_some((handle, info, value))
    })
}

fn refresh_interval(mode: DrmMode) -> Duration {
    let clock = mode.clock() as u64;
    let htotal = mode.hsync().2 as u64;
    let vtotal = mode.vsync().2 as u64;

    let mut numerator = htotal * vtotal * 1_000_000;
    let mut denominator = clock;

    if mode.flags().contains(ModeFlags::INTERLACE) {
        denominator *= 2;
    }

    if mode.flags().contains(ModeFlags::DBLSCAN) {
        numerator *= 2;
    }

    if mode.vscan() > 1 {
        numerator *= mode.vscan() as u64;
    }

    let refresh_interval = (numerator + denominator / 2) / denominator;
    Duration::from_nanos(refresh_interval)
}

#[cfg(feature = "dbus")]
fn suspend() -> anyhow::Result<()> {
    let conn = zbus::blocking::Connection::system().context("error connecting to system bus")?;

    conn.call_method(
        Some("org.freedesktop.login1"),
        "/org/freedesktop/login1",
        Some("org.freedesktop.login1.Manager"),
        "Suspend",
        &(true),
    )
    .context("error suspending")?;

    Ok(())
}

pub fn calculate_drm_mode_from_modeline(modeline: &Modeline) -> anyhow::Result<DrmMode> {
    ensure!(
        modeline.hdisplay < modeline.hsync_start,
        "hdisplay {} must be < hsync_start {}",
        modeline.hdisplay,
        modeline.hsync_start
    );
    ensure!(
        modeline.hsync_start < modeline.hsync_end,
        "hsync_start {} must be < hsync_end {}",
        modeline.hsync_start,
        modeline.hsync_end
    );
    ensure!(
        modeline.hsync_end < modeline.htotal,
        "hsync_end {} must be < htotal {}",
        modeline.hsync_end,
        modeline.htotal
    );
    ensure!(
        modeline.vdisplay < modeline.vsync_start,
        "vdisplay {} must be < vsync_start {}",
        modeline.vdisplay,
        modeline.vsync_start
    );
    ensure!(
        modeline.vsync_start < modeline.vsync_end,
        "vsync_start {} must be < vsync_end {}",
        modeline.vsync_start,
        modeline.vsync_end
    );
    ensure!(
        modeline.vsync_end < modeline.vtotal,
        "vsync_end {} must be < vtotal {}",
        modeline.vsync_end,
        modeline.vtotal
    );

    let pixel_clock_kilo_hertz = modeline.clock * 1000.0;
    // Calculated as documented in the CVT 1.2 standard:
    // https://app.box.com/s/vcocw3z73ta09txiskj7cnk6289j356b/file/93518784646
    let vrefresh_hertz = (pixel_clock_kilo_hertz * 1000.0)
        / (modeline.htotal as u64 * modeline.vtotal as u64) as f64;
    ensure!(
        vrefresh_hertz.is_finite(),
        "calculated refresh rate is not finite"
    );
    let vrefresh_rounded = vrefresh_hertz.round() as u32;

    let flags = match modeline.hsync_polarity {
        HSyncPolarity::PHSync => ModeFlags::PHSYNC,
        HSyncPolarity::NHSync => ModeFlags::NHSYNC,
    } | match modeline.vsync_polarity {
        VSyncPolarity::PVSync => ModeFlags::PVSYNC,
        VSyncPolarity::NVSync => ModeFlags::NVSYNC,
    };

    let mode_name = format!(
        "{}x{}@{:.2}",
        modeline.hdisplay, modeline.vdisplay, vrefresh_hertz
    );
    let name = modeinfo_name_slice_from_string(&mode_name);

    // https://www.kernel.org/doc/html/v6.17/gpu/drm-uapi.html#c.drm_mode_modeinfo
    Ok(DrmMode::from(drm_mode_modeinfo {
        clock: pixel_clock_kilo_hertz.round() as u32,
        hdisplay: modeline.hdisplay,
        hsync_start: modeline.hsync_start,
        hsync_end: modeline.hsync_end,
        htotal: modeline.htotal,
        vdisplay: modeline.vdisplay,
        vsync_start: modeline.vsync_start,
        vsync_end: modeline.vsync_end,
        vtotal: modeline.vtotal,
        vrefresh: vrefresh_rounded,
        flags: flags.bits(),
        name,
        // Defaults
        type_: drm_ffi::DRM_MODE_TYPE_USERDEF,
        hskew: 0,
        vscan: 0,
    }))
}

pub fn calculate_mode_cvt(width: u16, height: u16, refresh: f64) -> DrmMode {
    // Cross-checked with sway's implementation:
    // https://gitlab.freedesktop.org/wlroots/wlroots/-/blob/22528542970687720556035790212df8d9bb30bb/backend/drm/util.c#L251

    let options = libdisplay_info::cvt::Options {
        red_blank_ver: libdisplay_info::cvt::ReducedBlankingVersion::None,
        h_pixels: width as i32,
        v_lines: height as i32,
        ip_freq_rqd: refresh,

        // Defaults
        video_opt: false,
        vblank: 0f64,
        additional_hblank: 0,
        early_vsync_rqd: false,
        int_rqd: false,
        margins_rqd: false,
    };
    let cvt_timing = libdisplay_info::cvt::Timing::compute(options);

    let hsync_start = width.saturating_add(cvt_timing.h_front_porch as u16);
    let vsync_start = (cvt_timing.v_lines_rnd + cvt_timing.v_front_porch) as u16;
    let hsync_end = hsync_start.saturating_add(cvt_timing.h_sync as u16);
    let vsync_end = vsync_start.saturating_add(cvt_timing.v_sync as u16);

    let htotal = hsync_end.saturating_add(cvt_timing.h_back_porch as u16);
    let vtotal = vsync_end.saturating_add(cvt_timing.v_back_porch as u16);

    let clock = f64::round(cvt_timing.act_pixel_freq * 1000f64) as u32;
    let vrefresh = f64::round(cvt_timing.act_frame_rate) as u32;

    let flags = drm_ffi::DRM_MODE_FLAG_NHSYNC | drm_ffi::DRM_MODE_FLAG_PVSYNC;

    let mode_name = format!("{width}x{height}@{:.2}", cvt_timing.act_frame_rate);
    let name = modeinfo_name_slice_from_string(&mode_name);

    let drm_ffi_mode = drm_ffi::drm_sys::drm_mode_modeinfo {
        clock,

        hdisplay: width,
        hsync_start,
        hsync_end,
        htotal,

        vdisplay: height,
        vsync_start,
        vsync_end,
        vtotal,

        vrefresh,

        flags,
        type_: drm_ffi::DRM_MODE_TYPE_USERDEF,
        name,

        // Defaults
        hskew: 0,
        vscan: 0,
    };

    DrmMode::from(drm_ffi_mode)
}

// Returns a c-string of maximally 31 Rust string chars + null terminator. Excess characters are
// dropped.
fn modeinfo_name_slice_from_string(mode_name: &str) -> [core::ffi::c_char; 32] {
    let mut name: [core::ffi::c_char; 32] = [0; 32];

    for (a, b) in zip(&mut name[..31], mode_name.as_bytes()) {
        // Can be u8 on aarch64 and i8 on x86_64.
        *a = *b as _;
    }

    name
}

fn pick_mode(
    connector: &connector::Info,
    target: Option<niri_config::output::Mode>,
) -> Option<(control::Mode, bool)> {
    let mut mode = None;
    let mut fallback = false;

    if let Some(target) = target {
        let target_mode = target.mode;

        if target.custom {
            if let Some(refresh) = target_mode.refresh {
                let custom_mode =
                    calculate_mode_cvt(target_mode.width, target_mode.height, refresh);
                return Some((custom_mode, false));
            } else {
                warn!("ignoring custom mode without refresh rate");
            }
        }

        let refresh = target_mode.refresh.map(|r| (r * 1000.).round() as i32);
        for m in connector.modes() {
            if m.size() != (target.mode.width, target.mode.height) {
                continue;
            }

            // Interlaced modes don't appear to work.
            if m.flags().contains(ModeFlags::INTERLACE) {
                continue;
            }

            if let Some(refresh) = refresh {
                // If refresh is set, only pick modes with matching refresh.
                let wl_mode = Mode::from(*m);
                if wl_mode.refresh == refresh {
                    mode = Some(m);
                }
            } else if let Some(curr) = mode {
                // If refresh isn't set, pick the mode with the highest refresh.
                if curr.vrefresh() < m.vrefresh() {
                    mode = Some(m);
                }
            } else {
                mode = Some(m);
            }
        }

        if mode.is_none() {
            fallback = true;
        }
    }

    if mode.is_none() {
        // Pick a preferred mode.
        for m in connector.modes() {
            if !m.mode_type().contains(ModeTypeFlags::PREFERRED) {
                continue;
            }

            if let Some(curr) = mode {
                if curr.vrefresh() < m.vrefresh() {
                    mode = Some(m);
                }
            } else {
                mode = Some(m);
            }
        }
    }

    if mode.is_none() {
        // Last attempt.
        mode = connector.modes().first();
    }

    mode.map(|m| (*m, fallback))
}

fn get_edid_info(
    device: &DrmDevice,
    connector: connector::Handle,
) -> anyhow::Result<libdisplay_info::info::Info> {
    let (_, info, value) =
        find_drm_property(device, connector, "EDID").context("no EDID property")?;
    let blob = info
        .value_type()
        .convert_value(value)
        .as_blob()
        .context("EDID was not blob type")?;
    let data = device
        .get_property_blob(blob)
        .context("error getting EDID blob value")?;
    libdisplay_info::info::Info::parse_edid(&data).context("error parsing EDID")
}

impl<'a> ConnectorProperties<'a> {
    fn try_new(device: &'a DrmDevice, connector: connector::Handle) -> anyhow::Result<Self> {
        let prop_vals = device
            .get_properties(connector)
            .context("error getting properties")?;

        let mut properties = Vec::new();

        for (prop, value) in prop_vals {
            let info = device
                .get_property(prop)
                .context("error getting property")?;

            properties.push((info, value));
        }

        Ok(Self {
            device,
            connector,
            properties,
            has_change: false,
            requests: AtomicModeReq::new(),
        })
    }

    fn find(&self, name: &std::ffi::CStr) -> anyhow::Result<&(property::Info, property::RawValue)> {
        for prop in &self.properties {
            if prop.0.name() == name {
                return Ok(prop);
            }
        }

        Err(anyhow!("couldn't find property: {name:?}"))
    }

    fn get_panel_orientation(&self) -> anyhow::Result<Transform> {
        let (info, value) = self.find(c"panel orientation")?;
        match info.value_type().convert_value(*value) {
            property::Value::Enum(Some(val)) => match val.value() {
                // "Normal"
                0 => Ok(Transform::Normal),
                // "Upside Down"
                1 => Ok(Transform::_180),
                // "Left Side Up"
                2 => Ok(Transform::_90),
                // "Right Side Up"
                3 => Ok(Transform::_270),
                _ => bail!("panel orientation has invalid value: {:?}", val),
            },
            _ => bail!("panel orientation has wrong value type"),
        }
    }

    fn reset_hdr(&mut self) -> anyhow::Result<()> {
        const DRM_MODE_COLORIMETRY_DEFAULT: u64 = 0;

        let (info, value) = self.find(c"HDR_OUTPUT_METADATA")?;

        let property::ValueType::Blob = info.value_type() else {
            bail!("wrong property type")
        };
        if *value != 0 {
            self.requests
                .add_raw_property(self.connector.into(), info.handle(), 0);
            self.has_change = true;
        }

        let (info, value) = self.find(c"Colorspace")?;
        let property::ValueType::Enum(_) = info.value_type() else {
            bail!("wrong property type")
        };
        if *value != DRM_MODE_COLORIMETRY_DEFAULT {
            self.requests.add_raw_property(
                self.connector.into(),
                info.handle(),
                DRM_MODE_COLORIMETRY_DEFAULT,
            );
            self.has_change = true;
        }

        Ok(())
    }

    fn query_color_capabilities(&self) -> OutputColorCapabilities {
        let mut caps = OutputColorCapabilities::default();

        if let Ok((info, value)) = self.find(c"EDID") {
            if let property::ValueType::Blob = info.value_type() {
                if *value != 0 {
                    if let Ok(edid_bytes) = self.device.get_property_blob(*value) {
                        if let Some(edid_caps) = EdidColorCaps::from_edid(&edid_bytes) {
                            caps.edid = edid_caps;
                        }
                    }
                }
            }
        }

        if let Ok((info, _)) = self.find(c"HDR_OUTPUT_METADATA") {
            if matches!(info.value_type(), property::ValueType::Blob) {
                caps.has_hdr_metadata_prop = true;
            }
        }

        if let Ok((info, _)) = self.find(c"Colorspace") {
            if let property::ValueType::Enum(enum_values) = info.value_type() {
                let (raw_vals, enums) = enum_values.values();
                let mut rgb_wide_fixed = None;
                for (&raw, ev) in raw_vals.iter().zip(enums.iter()) {
                    let name = ev.name().to_string_lossy();
                    if name == "BT2020_RGB" {
                        caps.colorspace_bt2020_rgb = Some(raw);
                    } else if name == "RGB_Wide_Fixed" {
                        rgb_wide_fixed = Some(raw);
                    } else if name == "Default" {
                        caps.colorspace_default = Some(raw);
                    }
                }
                if caps.colorspace_bt2020_rgb.is_none() {
                    caps.colorspace_bt2020_rgb = rgb_wide_fixed;
                }
            }
        }

        caps.max_bpc_supported = self.get_max_bpc();
        caps
    }

    fn get_max_bpc(&self) -> Option<u8> {
        if let Ok((info, value)) = self.find(c"max bpc") {
            if let Some(v) = info.value_type().convert_value(*value).as_unsigned_range() {
                return Some(v as u8);
            }
        }
        // NVIDIA exposes `NV_CONNECTOR_OUTPUT_BPC` as an enum ("auto", "6", "8", "10", "12").
        if let Ok((info, value)) = self.find(c"NV_CONNECTOR_OUTPUT_BPC") {
            if let property::Value::Enum(Some(ev)) = info.value_type().convert_value(*value) {
                if let Ok(bpc) = ev.name().to_string_lossy().parse::<u8>() {
                    return Some(bpc);
                }
            }
        }
        None
    }

    fn set_max_bpc(&mut self, max_bpc: MaxBpc) -> anyhow::Result<u64> {
        let target = max_bpc.0 as u64;

        if let Ok((info, value)) = self.find(c"max bpc") {
            let property::ValueType::UnsignedRange(min, max) = info.value_type() else {
                bail!("wrong property type")
            };

            if !(min..=max).contains(&target) {
                bail!("max-bpc {target} outside valid range of [{min}, {max}]");
            }

            let property::Value::UnsignedRange(cur) = info.value_type().convert_value(*value)
            else {
                bail!("wrong property type")
            };

            if cur != target {
                self.requests.add_raw_property(
                    self.connector.into(),
                    info.handle(),
                    property::Value::UnsignedRange(target).into(),
                );
                self.has_change = true;
            }

            return Ok(target);
        }

        // Fallback to NVIDIA's `NV_CONNECTOR_OUTPUT_BPC` enum property.
        let (info, value) = self.find(c"NV_CONNECTOR_OUTPUT_BPC")?;
        let property::ValueType::Enum(enum_values) = info.value_type() else {
            bail!("wrong property type for NV_CONNECTOR_OUTPUT_BPC");
        };
        let target_str = target.to_string();
        let (raw_vals, enums) = enum_values.values();
        let raw_target = raw_vals
            .iter()
            .zip(enums.iter())
            .find_map(|(&raw, ev)| (ev.name().to_string_lossy() == target_str).then_some(raw))
            .ok_or_else(|| anyhow!("NV_CONNECTOR_OUTPUT_BPC does not support {target} bpc"))?;

        if *value != raw_target {
            self.requests
                .add_raw_property(self.connector.into(), info.handle(), raw_target);
            self.has_change = true;
        }

        Ok(target)
    }

    fn commit(&mut self) -> anyhow::Result<()> {
        if self.has_change {
            self.device.atomic_commit(
                AtomicCommitFlags::ALLOW_MODESET,
                std::mem::take(&mut self.requests),
            )?;
        }

        Ok(())
    }
}

fn set_connector_properties(
    props: &mut ConnectorProperties,
    max_bpc: Option<MaxBpc>,
    reset_hdr: bool,
) {
    if let Some(max_bpc) = max_bpc {
        if let Err(err) = props.set_max_bpc(max_bpc) {
            debug!("failed to set `max bpc` property: {err}");
        }
    }

    if reset_hdr {
        if let Err(err) = props.reset_hdr() {
            debug!("failed to set HDR properties: {err}");
        }
    }

    if let Err(err) = props.commit() {
        warn!("failed to atomically commit properties: {err}");
    }
}

fn is_vrr_capable(device: &DrmDevice, connector: connector::Handle) -> Option<bool> {
    let (_, info, value) = find_drm_property(device, connector, "vrr_capable")?;
    info.value_type().convert_value(value).as_boolean()
}

/// Switches the swapchain to the format of the wire encoding (FP16 for KMS color pipeline mode)
/// and stages the connector and CRTC color properties for the next frame. Restores the previous
/// format when the properties are refused.
fn apply_wire_encoding(
    surface: &mut Surface,
    allocator: &GbmAllocator<DeviceFd>,
    kms: bool,
    colorspace: Option<u64>,
    hdr_metadata_blob: Option<u64>,
    crtc_color: CrtcColor,
) -> anyhow::Result<bool> {
    let (format, modifiers) = if kms {
        (Fourcc::Abgr16161616f, surface.fp16_modifiers.clone())
    } else {
        surface.sdr_format.clone()
    };
    let previous_format = surface.compositor.format();
    let previous_modifiers = surface.compositor.modifiers().to_vec();
    if previous_format != format {
        surface
            .compositor
            .set_format(allocator.clone(), format, modifiers)
            .map_err(|err| anyhow!("error switching the swapchain to {format:?}: {err:?}"))?;
    }

    match surface.compositor.set_output_color_properties(
        surface.connector,
        colorspace,
        hdr_metadata_blob,
        crtc_color,
    ) {
        Ok(needs_modeset) => Ok(needs_modeset),
        Err(err) => {
            if surface.compositor.format() != previous_format {
                if let Err(err) = surface.compositor.set_format(
                    allocator.clone(),
                    previous_format,
                    previous_modifiers,
                ) {
                    warn!("error restoring the swapchain format: {err:?}");
                }
            }
            Err(anyhow!("error setting output color properties: {err:?}"))
        }
    }
}

/// Gives up on KMS color pipeline mode for an output after a failed frame and falls back to GPU
/// Output Finalize encoding.
fn fall_back_from_kms_color_pipeline(
    niri: &mut Niri,
    output: &Output,
    connector: &str,
    kms_color_failed: &mut bool,
) {
    if *kms_color_failed {
        return;
    }
    warn!(
        "output {connector}: frame failed in KMS color pipeline mode, encoding on the GPU from now on"
    );
    *kms_color_failed = true;
    let output = output.clone();
    niri.event_loop.insert_idle(move |state| {
        if state.niri.output_state.contains_key(&output) {
            state.niri.refresh_output_hdr(&mut state.backend, &output);
        }
    });
}

fn is_nvidia_drm(fd: &DrmDeviceFd) -> bool {
    use smithay::reexports::drm::Device as _;
    fd.get_driver()
        .map(|driver| driver.name().to_string_lossy().contains("nvidia"))
        .unwrap_or(false)
}

/// Opts the client into KMS plane color pipelines (`DRM_CLIENT_CAP_PLANE_COLOR_PIPELINE`).
///
/// The kernel requires the atomic cap first; `DrmDevice::new` sets it again, which is harmless.
fn enable_plane_color_pipeline_cap(fd: &DrmDeviceFd) -> bool {
    use smithay::reexports::drm::{ClientCapability, Device as _};
    if fd
        .set_client_capability(ClientCapability::Atomic, true)
        .is_err()
    {
        return false;
    }
    match drm_ffi::set_capability(fd.as_fd(), DRM_CLIENT_CAP_PLANE_COLOR_PIPELINE, true) {
        Ok(_) => true,
        Err(err) => {
            debug!("KMS plane color pipelines unavailable: {err}");
            false
        }
    }
}

fn set_gamma_for_crtc(
    device: &DrmDevice,
    crtc: crtc::Handle,
    gamma_length: u32,
    ramp: Option<&[u16]>,
) -> anyhow::Result<()> {
    let _span = tracy_client::span!("set_gamma_for_crtc");

    let gamma_length = gamma_length as usize;

    let mut temp;
    let ramp = if let Some(ramp) = ramp {
        ensure!(ramp.len() == gamma_length * 3, "wrong gamma length");
        ramp
    } else {
        let _span = tracy_client::span!("generate linear gamma");

        // The legacy API provides no way to reset the gamma, so set a linear one manually.
        temp = vec![0u16; gamma_length * 3];

        let (red, rest) = temp.split_at_mut(gamma_length);
        let (green, blue) = rest.split_at_mut(gamma_length);
        let denom = gamma_length as u64 - 1;
        for (i, ((r, g), b)) in zip(zip(red, green), blue).enumerate() {
            let value = (0xFFFFu64 * i as u64 / denom) as u16;
            *r = value;
            *g = value;
            *b = value;
        }

        &temp
    };

    let (red, ramp) = ramp.split_at(gamma_length);
    let (green, blue) = ramp.split_at(gamma_length);

    device
        .set_gamma(crtc, red, green, blue)
        .context("error setting gamma")?;

    Ok(())
}

fn format_connector_name(connector: &connector::Info) -> String {
    format!(
        "{}-{}",
        connector.interface().as_str(),
        connector.interface_id(),
    )
}

fn make_output_name(
    device: &DrmDevice,
    connector: connector::Handle,
    connector_name: String,
) -> OutputName {
    let info = get_edid_info(device, connector)
        .map_err(|err| warn!("error getting EDID info for {connector_name}: {err:?}"))
        .ok();
    OutputName {
        connector: connector_name,
        make: info.as_ref().and_then(|info| info.make()),
        model: info.as_ref().and_then(|info| info.model()),
        serial: info.as_ref().and_then(|info| info.serial()),
    }
}

/// Initializes the libinput plugin system.
///
/// # Safety
///
/// This function must be called before libinput iterates through the devices, i.e. before
/// libinput_udev_assign_seat() or the first call to libinput_path_add_device().
unsafe fn init_libinput_plugin_system(libinput: &Libinput) {
    #[cfg(have_libinput_plugin_system)]
    unsafe {
        use std::ffi::{c_char, c_int, CString};
        use std::os::unix::ffi::OsStringExt;

        use directories::BaseDirs;
        use input::ffi::libinput;
        use input::AsRaw as _;

        extern "C" {
            fn libinput_plugin_system_append_path(libinput: *const libinput, path: *const c_char);
            fn libinput_plugin_system_append_default_paths(libinput: *const libinput);
            fn libinput_plugin_system_load_plugins(
                libinput: *const libinput,
                flags: c_int,
            ) -> c_int;
        }
        const LIBINPUT_PLUGIN_SYSTEM_FLAG_NONE: c_int = 0;
        let libinput = libinput.as_raw();

        // Also load plugins from $XDG_CONFIG_HOME/libinput/plugins.
        if let Some(dirs) = BaseDirs::new() {
            let mut plugins_dir = dirs.config_dir().to_path_buf();
            plugins_dir.push("libinput");
            plugins_dir.push("plugins");
            if let Ok(plugins_dir) = CString::new(plugins_dir.into_os_string().into_vec()) {
                libinput_plugin_system_append_path(libinput, plugins_dir.as_ptr());
            }
        }

        libinput_plugin_system_append_default_paths(libinput);
        libinput_plugin_system_load_plugins(libinput, LIBINPUT_PLUGIN_SYSTEM_FLAG_NONE);
    }
    #[cfg(not(have_libinput_plugin_system))]
    let _ = libinput;
}

#[cfg(test)]
mod tests {
    use insta::assert_debug_snapshot;
    use niri_config::output::Modeline;
    use niri_ipc::{HSyncPolarity, VSyncPolarity};

    use crate::backend::tty::{calculate_drm_mode_from_modeline, calculate_mode_cvt};

    #[test]
    fn sdr_lut_reuses_only_matching_ramp_size_and_eotf() {
        use super::{Arc, OutputColorState, SdrEotf, SdrKmsLut};
        let mut cache = SdrKmsLut::default();
        let mut color = OutputColorState::new_sdr(SdrEotf::Srgb, 8);
        let first = cache.get(1024, &color);
        assert!(Arc::ptr_eq(&first, &cache.get(1024, &color)));
        color.sdr_eotf = SdrEotf::Gamma22;
        assert_ne!(first, cache.get(1024, &color));
        let plain = cache.get(256, &color);
        assert_eq!(plain.len(), 256);
        let ramp = Some(vec![0, 0xffff, 0, 0x8000, 0, 0x4000]);
        cache.set_ramp(&ramp);
        let tinted = cache.get(256, &color);
        assert_ne!(plain, tinted);
        cache.set_ramp(&ramp);
        assert!(Arc::ptr_eq(&tinted, &cache.get(256, &color)));
        cache.set_ramp(&None);
        assert_eq!(plain, cache.get(256, &color));
    }

    #[test]
    fn test_calculate_drmmode_from_modeline() {
        let modeline1 = Modeline {
            clock: 173.0,
            hdisplay: 1920,
            vdisplay: 1080,
            hsync_start: 2048,
            hsync_end: 2248,
            htotal: 2576,
            vsync_start: 1083,
            vsync_end: 1088,
            vtotal: 1120,
            hsync_polarity: HSyncPolarity::NHSync,
            vsync_polarity: VSyncPolarity::PVSync,
        };
        assert_debug_snapshot!(calculate_drm_mode_from_modeline(&modeline1).unwrap(), @r#"
        Mode {
            name: "1920x1080@59.96",
            clock: 173000,
            size: (
                1920,
                1080,
            ),
            hsync: (
                2048,
                2248,
                2576,
            ),
            vsync: (
                1083,
                1088,
                1120,
            ),
            hskew: 0,
            vscan: 0,
            vrefresh: 60,
            mode_type: ModeTypeFlags(
                USERDEF,
            ),
        }
        "#);
        let modeline2 = Modeline {
            clock: 452.5,
            hdisplay: 1920,
            vdisplay: 1080,
            hsync_start: 2088,
            hsync_end: 2296,
            htotal: 2672,
            vsync_start: 1083,
            vsync_end: 1088,
            vtotal: 1177,
            hsync_polarity: HSyncPolarity::NHSync,
            vsync_polarity: VSyncPolarity::PVSync,
        };
        assert_debug_snapshot!(calculate_drm_mode_from_modeline(&modeline2).unwrap(), @r#"
        Mode {
            name: "1920x1080@143.88",
            clock: 452500,
            size: (
                1920,
                1080,
            ),
            hsync: (
                2088,
                2296,
                2672,
            ),
            vsync: (
                1083,
                1088,
                1177,
            ),
            hskew: 0,
            vscan: 0,
            vrefresh: 144,
            mode_type: ModeTypeFlags(
                USERDEF,
            ),
        }
        "#);
    }

    #[test]
    fn test_calc_cvt() {
        // Crosschecked with other calculators like the cvt commandline utility.
        assert_debug_snapshot!(calculate_mode_cvt(1920, 1080, 60.0), @r#"
        Mode {
            name: "1920x1080@59.96",
            clock: 173000,
            size: (
                1920,
                1080,
            ),
            hsync: (
                2048,
                2248,
                2576,
            ),
            vsync: (
                1083,
                1088,
                1120,
            ),
            hskew: 0,
            vscan: 0,
            vrefresh: 60,
            mode_type: ModeTypeFlags(
                USERDEF,
            ),
        }
        "#);
        assert_debug_snapshot!(calculate_mode_cvt(1920, 1080, 144.0), @r#"
        Mode {
            name: "1920x1080@143.88",
            clock: 452500,
            size: (
                1920,
                1080,
            ),
            hsync: (
                2088,
                2296,
                2672,
            ),
            vsync: (
                1083,
                1088,
                1177,
            ),
            hskew: 0,
            vscan: 0,
            vrefresh: 144,
            mode_type: ModeTypeFlags(
                USERDEF,
            ),
        }
        "#);
    }

    #[test]
    fn test_calc_cvt_extreme_size() {
        // Width and height come from the client through set_custom_mode, so the timing sums must
        // not overflow u16.
        for (width, height) in [(u16::MAX, u16::MAX), (u16::MAX, 1), (1, u16::MAX)] {
            calculate_mode_cvt(width, height, 60.0);
        }
    }
}
