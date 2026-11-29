use std::os::fd::AsFd as _;
use std::os::unix::net::UnixStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use calloop::generic::Generic;
use calloop::{EventLoop, Interest, Mode, PostAction};
use calloop_wayland_source::WaylandSource;
use smithay::reexports::wayland_protocols::wp::color_management::v1::client::{
    wp_color_management_output_v1::{self, WpColorManagementOutputV1},
    wp_color_management_surface_feedback_v1::{self, WpColorManagementSurfaceFeedbackV1},
    wp_color_management_surface_v1::{self, WpColorManagementSurfaceV1},
    wp_color_manager_v1::{self, WpColorManagerV1},
    wp_image_description_creator_params_v1::WpImageDescriptionCreatorParamsV1,
    wp_image_description_info_v1::{self, WpImageDescriptionInfoV1},
    wp_image_description_v1::{self, WpImageDescriptionV1},
};
use smithay::reexports::wayland_protocols::wp::color_representation::v1::client::{
    wp_color_representation_manager_v1::{self, WpColorRepresentationManagerV1},
    wp_color_representation_surface_v1::{self, WpColorRepresentationSurfaceV1},
};
use wayland_backend::client::Backend;
use wayland_client::protocol::wl_callback::{self, WlCallback};
use wayland_client::protocol::wl_compositor::WlCompositor;
use wayland_client::protocol::wl_display::WlDisplay;
use wayland_client::protocol::wl_output::{self, WlOutput};
use wayland_client::protocol::wl_registry::{self, WlRegistry};
use wayland_client::protocol::wl_subcompositor::WlSubcompositor;
use wayland_client::protocol::wl_subsurface::WlSubsurface;
use wayland_client::protocol::wl_surface::{self, WlSurface};
use wayland_client::{Connection, Dispatch, QueueHandle};

use super::Fixture;
use crate::niri::NewClient;

#[derive(Default)]
struct SyncFlag(AtomicBool);

struct ColorClientState {
    max_cm_version: u32,
    compositor: Option<WlCompositor>,
    subcompositor: Option<WlSubcompositor>,
    output: Option<WlOutput>,
    color_manager: Option<WpColorManagerV1>,
    color_representation_manager: Option<WpColorRepresentationManagerV1>,
    manager_done: bool,
    rep_manager_done: bool,
    ready_ids: Vec<u64>,
    failed_count: usize,
    info_primaries_count: usize,
    info_tf_count: usize,
    info_luminances_count: usize,
    info_done_count: usize,
    preferred_changed_ids: Vec<u64>,
}

impl ColorClientState {
    fn new(max_cm_version: u32) -> Self {
        Self {
            max_cm_version,
            compositor: None,
            subcompositor: None,
            output: None,
            color_manager: None,
            color_representation_manager: None,
            manager_done: false,
            rep_manager_done: false,
            ready_ids: Vec::new(),
            failed_count: 0,
            info_primaries_count: 0,
            info_tf_count: 0,
            info_luminances_count: 0,
            info_done_count: 0,
            preferred_changed_ids: Vec::new(),
        }
    }
}

impl Dispatch<WlRegistry, ()> for ColorClientState {
    fn event(
        state: &mut Self,
        registry: &WlRegistry,
        event: wl_registry::Event,
        _: &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        if let wl_registry::Event::Global {
            name,
            interface,
            version,
        } = event
        {
            match interface.as_str() {
                "wl_compositor" => {
                    state.compositor =
                        Some(registry.bind::<WlCompositor, _, _>(name, version.min(6), qh, ()));
                }
                "wl_subcompositor" => {
                    state.subcompositor = Some(registry.bind(name, 1, qh, ()));
                }
                "wl_output" => {
                    if state.output.is_none() {
                        state.output =
                            Some(registry.bind::<WlOutput, _, _>(name, version.min(4), qh, ()));
                    }
                }
                "wp_color_manager_v1" => {
                    state.color_manager = Some(registry.bind::<WpColorManagerV1, _, _>(
                        name,
                        version.min(state.max_cm_version),
                        qh,
                        (),
                    ));
                }
                "wp_color_representation_manager_v1" => {
                    state.color_representation_manager =
                        Some(registry.bind::<WpColorRepresentationManagerV1, _, _>(
                            name,
                            version.min(1),
                            qh,
                            (),
                        ));
                }
                _ => {}
            }
        }
    }
}

impl Dispatch<WlCallback, Arc<SyncFlag>> for ColorClientState {
    fn event(
        _: &mut Self,
        _: &WlCallback,
        event: wl_callback::Event,
        data: &Arc<SyncFlag>,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wl_callback::Event::Done { .. } = event {
            data.0.store(true, Ordering::Relaxed);
        }
    }
}

wayland_client::delegate_noop!(ColorClientState: WlCompositor);
wayland_client::delegate_noop!(ColorClientState: WlSubcompositor);
wayland_client::delegate_noop!(ColorClientState: WlSubsurface);
wayland_client::delegate_noop!(ColorClientState: WpImageDescriptionCreatorParamsV1);
wayland_client::delegate_noop!(ColorClientState: WpColorRepresentationSurfaceV1);

impl Dispatch<WlOutput, ()> for ColorClientState {
    fn event(
        _: &mut Self,
        _: &WlOutput,
        _: wl_output::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WlSurface, ()> for ColorClientState {
    fn event(
        _: &mut Self,
        _: &WlSurface,
        _: wl_surface::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WpColorManagerV1, ()> for ColorClientState {
    fn event(
        state: &mut Self,
        _: &WpColorManagerV1,
        event: wp_color_manager_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wp_color_manager_v1::Event::Done = event {
            state.manager_done = true;
        }
    }
}

impl Dispatch<WpColorRepresentationManagerV1, ()> for ColorClientState {
    fn event(
        state: &mut Self,
        _: &WpColorRepresentationManagerV1,
        event: wp_color_representation_manager_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wp_color_representation_manager_v1::Event::Done = event {
            state.rep_manager_done = true;
        }
    }
}

impl Dispatch<WpColorManagementOutputV1, ()> for ColorClientState {
    fn event(
        _: &mut Self,
        _: &WpColorManagementOutputV1,
        _: wp_color_management_output_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WpColorManagementSurfaceV1, ()> for ColorClientState {
    fn event(
        _: &mut Self,
        _: &WpColorManagementSurfaceV1,
        _: wp_color_management_surface_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WpColorManagementSurfaceFeedbackV1, ()> for ColorClientState {
    fn event(
        state: &mut Self,
        _: &WpColorManagementSurfaceFeedbackV1,
        event: wp_color_management_surface_feedback_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            wp_color_management_surface_feedback_v1::Event::PreferredChanged { identity } => {
                state.preferred_changed_ids.push(identity as u64);
            }
            wp_color_management_surface_feedback_v1::Event::PreferredChanged2 {
                identity_hi,
                identity_lo,
            } => {
                state
                    .preferred_changed_ids
                    .push(((identity_hi as u64) << 32) | (identity_lo as u64));
            }
            _ => {}
        }
    }
}

impl Dispatch<WpImageDescriptionV1, ()> for ColorClientState {
    fn event(
        state: &mut Self,
        _: &WpImageDescriptionV1,
        event: wp_image_description_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            wp_image_description_v1::Event::Ready { identity } => {
                state.ready_ids.push(identity as u64);
            }
            wp_image_description_v1::Event::Ready2 {
                identity_hi,
                identity_lo,
            } => {
                state
                    .ready_ids
                    .push(((identity_hi as u64) << 32) | (identity_lo as u64));
            }
            wp_image_description_v1::Event::Failed { .. } => {
                state.failed_count += 1;
            }
            _ => {}
        }
    }
}

impl Dispatch<WpImageDescriptionInfoV1, ()> for ColorClientState {
    fn event(
        state: &mut Self,
        _: &WpImageDescriptionInfoV1,
        event: wp_image_description_info_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            wp_image_description_info_v1::Event::Primaries { .. } => {
                state.info_primaries_count += 1;
            }
            wp_image_description_info_v1::Event::TfNamed { .. }
            | wp_image_description_info_v1::Event::TfPower { .. } => {
                state.info_tf_count += 1;
            }
            wp_image_description_info_v1::Event::Luminances { .. } => {
                state.info_luminances_count += 1;
            }
            wp_image_description_info_v1::Event::Done => {
                state.info_done_count += 1;
            }
            _ => {}
        }
    }
}

struct ColorTestClient {
    event_loop: EventLoop<'static, ColorClientState>,
    connection: Connection,
    qh: QueueHandle<ColorClientState>,
    display: WlDisplay,
    state: ColorClientState,
}

impl ColorTestClient {
    fn connect(f: &mut Fixture, max_cm_version: u32) -> Self {
        let (sock1, sock2) = UnixStream::pair().unwrap();
        f.niri().insert_client(NewClient {
            client: sock1,
            restricted: false,
            credentials_unknown: false,
        });

        let event_loop = EventLoop::try_new().unwrap();
        let backend = Backend::connect(sock2).unwrap();
        let connection = Connection::from_backend(backend);
        let queue = connection.new_event_queue();
        let qh = queue.handle();
        WaylandSource::new(connection.clone(), queue)
            .insert(event_loop.handle())
            .unwrap();

        let display = connection.display();
        let _registry = display.get_registry(&qh, ());
        connection.flush().unwrap();

        let mut client = Self {
            event_loop,
            connection,
            qh,
            display,
            state: ColorClientState::new(max_cm_version),
        };
        client.roundtrip(f);
        client.roundtrip(f);
        client
    }

    fn dispatch(&mut self) {
        self.event_loop
            .dispatch(Duration::ZERO, &mut self.state)
            .unwrap();
        if let Some(error) = self.connection.protocol_error() {
            panic!("Wayland protocol error: {error}");
        }
    }

    fn roundtrip(&mut self, f: &mut Fixture) {
        let flag = Arc::new(SyncFlag::default());
        self.display.sync(&self.qh, flag.clone());
        self.connection.flush().unwrap();

        let mut helper_loop: EventLoop<'static, (&mut Fixture, &mut Self)> =
            EventLoop::try_new().unwrap();
        let server_fd = f.event_loop.as_fd().try_clone_to_owned().unwrap();
        let client_fd = self.event_loop.as_fd().try_clone_to_owned().unwrap();
        helper_loop
            .handle()
            .insert_source(
                Generic::new(server_fd, Interest::READ, Mode::Level),
                |_, _, (f, _): &mut (&mut Fixture, &mut Self)| {
                    f.dispatch();
                    Ok(PostAction::Continue)
                },
            )
            .unwrap();
        helper_loop
            .handle()
            .insert_source(
                Generic::new(client_fd, Interest::READ, Mode::Level),
                |_, _, (_, c): &mut (&mut Fixture, &mut Self)| {
                    c.dispatch();
                    Ok(PostAction::Continue)
                },
            )
            .unwrap();

        let mut pair = (f, self);
        while !flag.0.load(Ordering::Relaxed) {
            pair.0.dispatch();
            pair.1.dispatch();
            if flag.0.load(Ordering::Relaxed) {
                break;
            }
            helper_loop
                .dispatch(Some(Duration::from_millis(50)), &mut pair)
                .unwrap();
        }
    }
}

#[test]
fn output_image_description_get_information_does_not_crash() {
    let mut f = Fixture::new();
    f.add_output(1, (1920, 1080));

    let mut c = ColorTestClient::connect(&mut f, 3);
    assert!(
        c.state.manager_done,
        "wp_color_manager_v1.done not received"
    );
    assert!(
        c.state.rep_manager_done,
        "wp_color_representation_manager_v1.done not received"
    );

    let cm = c.state.color_manager.clone().unwrap();
    let output = c.state.output.clone().unwrap();
    let cm_output = cm.get_output(&output, &c.qh, ());
    let desc = cm_output.get_image_description(&c.qh, ());
    c.roundtrip(&mut f);
    assert_eq!(c.state.ready_ids.len(), 1);
    assert_eq!(c.state.failed_count, 0);

    // Request information and roundtrip in the same burst (standard client pattern).
    let _info = desc.get_information(&c.qh, ());
    c.roundtrip(&mut f);

    assert_eq!(c.state.info_primaries_count, 1);
    assert!(c.state.info_tf_count >= 1);
    assert_eq!(c.state.info_luminances_count, 1);
    assert_eq!(c.state.info_done_count, 1);

    // Repeat many times to stress heap reuse and Wayland object ID recycling.
    for _ in 0..64 {
        let _info = desc.get_information(&c.qh, ());
    }
    c.roundtrip(&mut f);
    assert_eq!(c.state.info_done_count, 65);

    desc.destroy();
    cm_output.destroy();
    c.roundtrip(&mut f);
}

#[test]
fn surface_feedback_get_preferred_and_get_information() {
    let mut f = Fixture::new();
    f.add_output(1, (1920, 1080));

    let mut c = ColorTestClient::connect(&mut f, 3);
    let cm = c.state.color_manager.clone().unwrap();
    let compositor = c.state.compositor.clone().unwrap();
    let surface = compositor.create_surface(&c.qh, ());
    let fb = cm.get_surface_feedback(&surface, &c.qh, ());
    let desc = fb.get_preferred(&c.qh, ());
    c.roundtrip(&mut f);
    assert_eq!(c.state.ready_ids.len(), 1);

    let _info = desc.get_information(&c.qh, ());
    c.roundtrip(&mut f);
    assert_eq!(c.state.info_done_count, 1);

    desc.destroy();
    fb.destroy();
    surface.destroy();
    c.roundtrip(&mut f);
}

#[test]
fn v1_client_get_information_and_parametric_surface_commit() {
    let mut f = Fixture::new();
    f.add_output(1, (1920, 1080));

    let mut c = ColorTestClient::connect(&mut f, 1);
    let cm = c.state.color_manager.clone().unwrap();
    let output = c.state.output.clone().unwrap();
    let compositor = c.state.compositor.clone().unwrap();

    let cm_output = cm.get_output(&output, &c.qh, ());
    let out_desc = cm_output.get_image_description(&c.qh, ());
    c.roundtrip(&mut f);
    let _info = out_desc.get_information(&c.qh, ());
    c.roundtrip(&mut f);
    assert_eq!(c.state.info_done_count, 1);

    // Parametric PQ BT.2020 image description + surface attachment + commit.
    let params = cm.create_parametric_creator(&c.qh, ());
    params.set_tf_named(wp_color_manager_v1::TransferFunction::St2084Pq);
    params.set_primaries_named(wp_color_manager_v1::Primaries::Bt2020);
    params.set_mastering_luminance(50, 1000);
    params.set_max_cll(1000);
    params.set_max_fall(400);
    let pq_desc = params.create(&c.qh, ());
    c.roundtrip(&mut f);
    assert_eq!(c.state.ready_ids.len(), 2);

    let surface = compositor.create_surface(&c.qh, ());
    let cm_surface = cm.get_surface(&surface, &c.qh, ());
    cm_surface.set_image_description(&pq_desc, wp_color_manager_v1::RenderIntent::Perceptual);

    let rep_mgr = c.state.color_representation_manager.clone().unwrap();
    let rep_surface = rep_mgr.get_surface(&surface, &c.qh, ());
    rep_surface.set_alpha_mode(wp_color_representation_surface_v1::AlphaMode::Straight);
    rep_surface.set_coefficients_and_range(
        wp_color_representation_surface_v1::Coefficients::Identity,
        wp_color_representation_surface_v1::Range::Full,
    );

    surface.commit();
    c.roundtrip(&mut f);

    rep_surface.destroy();
    cm_surface.destroy();
    pq_desc.destroy();
    out_desc.destroy();
    cm_output.destroy();
    surface.destroy();
    c.roundtrip(&mut f);
}

#[test]
fn sync_subsurface_tags_new_video_buffer_on_parent_commit() {
    use smithay::backend::allocator::dmabuf::{Dmabuf, DmabufFlags, YuvColorSpace, YuvRange};
    use smithay::backend::allocator::{Fourcc, Modifier};
    use smithay::reexports::wayland_server::protocol::wl_buffer::WlBuffer;
    use smithay::reexports::wayland_server::Resource as _;
    use smithay::wayland::compositor::{with_states, BufferAssignment, SurfaceAttributes};
    use wayland_client::Proxy as _;

    let mut f = Fixture::new();
    let mut c = ColorTestClient::connect(&mut f, 1);
    let compositor = c.state.compositor.as_ref().unwrap();
    let parent = compositor.create_surface(&c.qh, ());
    let child = compositor.create_surface(&c.qh, ());
    let _sub = c
        .state
        .subcompositor
        .as_ref()
        .unwrap()
        .get_subsurface(&child, &parent, &c.qh, ());
    let rep = c
        .state
        .color_representation_manager
        .as_ref()
        .unwrap()
        .get_surface(&child, &c.qh, ());
    rep.set_coefficients_and_range(
        wp_color_representation_surface_v1::Coefficients::Bt2020,
        wp_color_representation_surface_v1::Range::Limited,
    );
    child.commit();
    parent.commit();
    c.roundtrip(&mut f);

    let surface = f
        .niri()
        .root_surface
        .keys()
        .find(|s| s.id().protocol_id() == child.id().protocol_id())
        .unwrap()
        .clone();
    // Headless has no dma-buf importer. Stage a metadata-only buffer exactly where
    // wl_surface.attach would leave it; the sync commits and renderer state are real.
    let mut builder = Dmabuf::builder((4, 4), Fourcc::P010, Modifier::Linear, DmabufFlags::empty());
    for offset in [0, 32] {
        builder.add_plane(
            std::os::fd::OwnedFd::from(std::fs::File::open("/dev/zero").unwrap()),
            offset,
            8,
        );
    }
    let dmabuf = builder.build().unwrap();
    let buffer = surface
        .client()
        .unwrap()
        .create_resource::<WlBuffer, _, crate::niri::State>(
            &f.niri().display_handle,
            1,
            dmabuf.clone(),
        )
        .unwrap();
    with_states(&surface, |s| {
        s.cached_state.get::<SurfaceAttributes>().pending().buffer =
            Some(BufferAssignment::NewBuffer(buffer))
    });
    child.commit();
    c.roundtrip(&mut f);
    assert_eq!(dmabuf.yuv_conversion_hints().color_space, None);
    parent.commit();
    c.roundtrip(&mut f);

    let hints = dmabuf.yuv_conversion_hints();
    assert_eq!(hints.color_space, Some(YuvColorSpace::Bt2020));
    assert_eq!(hints.range, Some(YuvRange::Limited));
    assert!(with_states(&surface, |s| {
        crate::protocols::color_representation::get_surface_color_state(s).yuv_buffer
    }));
}
