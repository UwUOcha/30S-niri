//! wp-commit-timing-v1 and the YCbCr part of wp-color-representation-v1, driven by a raw client.

use std::os::fd::AsFd as _;
use std::os::unix::net::UnixStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use calloop::generic::Generic;
use calloop::{EventLoop, Interest, Mode, PostAction};
use calloop_wayland_source::WaylandSource;
use smithay::reexports::wayland_protocols::wp::color_representation::v1::client::{
    wp_color_representation_manager_v1::{self, WpColorRepresentationManagerV1},
    wp_color_representation_surface_v1::{self, WpColorRepresentationSurfaceV1},
};
use smithay::reexports::wayland_protocols::wp::commit_timing::v1::client::{
    wp_commit_timer_v1::WpCommitTimerV1, wp_commit_timing_manager_v1::WpCommitTimingManagerV1,
};
use smithay::wayland::compositor::{with_states, SurfaceAttributes};
use wayland_backend::client::Backend;
use wayland_client::protocol::wl_callback::{self, WlCallback};
use wayland_client::protocol::wl_compositor::WlCompositor;
use wayland_client::protocol::wl_display::WlDisplay;
use wayland_client::protocol::wl_registry::{self, WlRegistry};
use wayland_client::protocol::wl_surface::WlSurface;
use wayland_client::{Connection, Dispatch, QueueHandle, WEnum};

use super::Fixture;
use crate::niri::NewClient;
use crate::utils::get_monotonic_time;

#[derive(Default)]
struct SyncFlag(AtomicBool);

type Coefficients = wp_color_representation_surface_v1::Coefficients;
type Range = wp_color_representation_surface_v1::Range;

#[derive(Default)]
struct ClientState {
    compositor: Option<WlCompositor>,
    commit_timing: Option<WpCommitTimingManagerV1>,
    color_representation: Option<WpColorRepresentationManagerV1>,
    supported: Vec<(Coefficients, Range)>,
}

impl Dispatch<WlRegistry, ()> for ClientState {
    fn event(
        state: &mut Self,
        registry: &WlRegistry,
        event: wl_registry::Event,
        _: &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        let wl_registry::Event::Global {
            name, interface, ..
        } = event
        else {
            return;
        };
        match interface.as_str() {
            "wl_compositor" => {
                state.compositor = Some(registry.bind(name, 6, qh, ()));
            }
            "wp_commit_timing_manager_v1" => {
                state.commit_timing = Some(registry.bind(name, 1, qh, ()));
            }
            "wp_color_representation_manager_v1" => {
                state.color_representation = Some(registry.bind(name, 1, qh, ()));
            }
            _ => {}
        }
    }
}

impl Dispatch<WlCallback, Arc<SyncFlag>> for ClientState {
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

impl Dispatch<WpColorRepresentationManagerV1, ()> for ClientState {
    fn event(
        state: &mut Self,
        _: &WpColorRepresentationManagerV1,
        event: wp_color_representation_manager_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wp_color_representation_manager_v1::Event::SupportedCoefficientsAndRanges {
            coefficients: WEnum::Value(coefficients),
            range: WEnum::Value(range),
        } = event
        {
            state.supported.push((coefficients, range));
        }
    }
}

wayland_client::delegate_noop!(ClientState: WlCompositor);
wayland_client::delegate_noop!(ClientState: ignore WlSurface);
wayland_client::delegate_noop!(ClientState: WpCommitTimingManagerV1);
wayland_client::delegate_noop!(ClientState: WpCommitTimerV1);
wayland_client::delegate_noop!(ClientState: WpColorRepresentationSurfaceV1);

struct TestClient {
    event_loop: EventLoop<'static, ClientState>,
    connection: Connection,
    qh: QueueHandle<ClientState>,
    display: WlDisplay,
    state: ClientState,
}

impl TestClient {
    fn connect(f: &mut Fixture) -> Self {
        let (sock1, sock2) = UnixStream::pair().unwrap();
        f.niri().insert_client(NewClient {
            client: sock1,
            restricted: false,
            credentials_unknown: false,
        });

        let event_loop = EventLoop::try_new().unwrap();
        let connection = Connection::from_backend(Backend::connect(sock2).unwrap());
        let queue = connection.new_event_queue();
        let qh = queue.handle();
        WaylandSource::new(connection.clone(), queue)
            .insert(event_loop.handle())
            .unwrap();

        let display = connection.display();
        let _registry = display.get_registry(&qh, ());

        let mut client = Self {
            event_loop,
            connection,
            qh,
            display,
            state: ClientState::default(),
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

fn set_timestamp(timer: &WpCommitTimerV1, time: Duration) {
    let secs = time.as_secs();
    timer.set_timestamp((secs >> 32) as u32, secs as u32, time.subsec_nanos());
}

#[test]
fn future_commit_timer_holds_the_commit_and_arms_a_wakeup() {
    let mut f = Fixture::new();
    f.add_output(1, (1920, 1080));
    let mut c = TestClient::connect(&mut f);

    let compositor = c.state.compositor.clone().unwrap();
    let manager = c.state.commit_timing.clone().expect("commit timing global");
    let surface = compositor.create_surface(&c.qh, ());
    let timer = manager.get_timer(&surface, &c.qh, ());

    let target = get_monotonic_time() + Duration::from_secs(60);
    set_timestamp(&timer, target);
    surface.set_buffer_scale(2);
    surface.commit();
    c.roundtrip(&mut f);

    let niri = f.niri();
    assert!(!niri.commit_timers_dirty);
    let (wake, _) = niri.commit_timer_wakeup.as_ref().expect("wake-up armed");
    assert!(*wake <= target && *wake + Duration::from_secs(1) > target);

    let held = niri.commit_timer_surfaces[0].upgrade().unwrap();
    let scale = with_states(&held, |states| {
        states
            .cached_state
            .get::<SurfaceAttributes>()
            .current()
            .buffer_scale
    });
    assert_eq!(
        scale, 1,
        "the timed commit must not be applied before its timestamp"
    );
}

#[test]
fn past_commit_timer_releases_the_commit_immediately() {
    let mut f = Fixture::new();
    f.add_output(1, (1920, 1080));
    let mut c = TestClient::connect(&mut f);

    let compositor = c.state.compositor.clone().unwrap();
    let manager = c.state.commit_timing.clone().unwrap();
    let surface = compositor.create_surface(&c.qh, ());
    let timer = manager.get_timer(&surface, &c.qh, ());

    set_timestamp(
        &timer,
        get_monotonic_time().saturating_sub(Duration::from_secs(1)),
    );
    surface.commit();
    c.roundtrip(&mut f);

    let niri = f.niri();
    assert!(niri.commit_timer_surfaces.is_empty());
    assert!(niri.commit_timer_wakeup.is_none());
}

#[test]
fn color_representation_accepts_ycbcr_coefficients() {
    let mut f = Fixture::new();
    f.add_output(1, (1920, 1080));
    let mut c = TestClient::connect(&mut f);

    for coefficients in [
        Coefficients::Identity,
        Coefficients::Bt601,
        Coefficients::Bt709,
        Coefficients::Bt2020,
    ] {
        for range in [Range::Full, Range::Limited] {
            assert!(
                c.state.supported.contains(&(coefficients, range)),
                "{coefficients:?}/{range:?} not advertised"
            );
        }
    }

    let compositor = c.state.compositor.clone().unwrap();
    let manager = c.state.color_representation.clone().unwrap();
    let surface = compositor.create_surface(&c.qh, ());
    let rep = manager.get_surface(&surface, &c.qh, ());
    rep.set_coefficients_and_range(Coefficients::Bt709, Range::Limited);
    rep.set_chroma_location(wp_color_representation_surface_v1::ChromaLocation::Type0);
    surface.commit();
    // Panics on a protocol error.
    c.roundtrip(&mut f);
}
