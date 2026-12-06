//! Integration tests for wp-pointer-warp-v1, wp-alpha-modifier-v1, xdg-dialog-v1,
//! xdg-system-bell-v1, xdg-toplevel-icon-v1, xdg-toplevel-tag-v1, and wl-fixes.

use std::os::fd::AsFd as _;
use std::os::unix::net::UnixStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use calloop::generic::Generic;
use calloop::{EventLoop, Interest, Mode, PostAction};
use calloop_wayland_source::WaylandSource;
use smithay::reexports::wayland_protocols::wp::alpha_modifier::v1::client::{
    wp_alpha_modifier_surface_v1::WpAlphaModifierSurfaceV1,
    wp_alpha_modifier_v1::WpAlphaModifierV1,
};
use smithay::reexports::wayland_protocols::wp::pointer_warp::v1::client::wp_pointer_warp_v1::WpPointerWarpV1;
use smithay::reexports::wayland_protocols::wp::single_pixel_buffer::v1::client::wp_single_pixel_buffer_manager_v1::WpSinglePixelBufferManagerV1;
use smithay::reexports::wayland_protocols::wp::viewporter::client::{
    wp_viewport::WpViewport, wp_viewporter::WpViewporter,
};
use smithay::reexports::wayland_protocols::xdg::dialog::v1::client::{
    xdg_dialog_v1::XdgDialogV1, xdg_wm_dialog_v1::XdgWmDialogV1,
};
use smithay::reexports::wayland_protocols::xdg::shell::client::{
    xdg_surface::{self, XdgSurface},
    xdg_toplevel::{self, XdgToplevel},
    xdg_wm_base::{self, XdgWmBase},
};
use smithay::reexports::wayland_protocols::xdg::system_bell::v1::client::xdg_system_bell_v1::XdgSystemBellV1;
use smithay::reexports::wayland_protocols::xdg::toplevel_icon::v1::client::{
    xdg_toplevel_icon_manager_v1::{self, XdgToplevelIconManagerV1},
    xdg_toplevel_icon_v1::XdgToplevelIconV1,
};
use smithay::reexports::wayland_protocols::xdg::toplevel_tag::v1::client::xdg_toplevel_tag_manager_v1::XdgToplevelTagManagerV1;
use smithay::wayland::alpha_modifier::AlphaModifierSurfaceCachedState;
use smithay::wayland::compositor::with_states;
use smithay::wayland::xdg_toplevel_tag::XdgToplevelTagSurfaceData;
use wayland_backend::client::Backend;
use wayland_client::protocol::wl_buffer::WlBuffer;
use wayland_client::protocol::wl_callback::{self, WlCallback};
use wayland_client::protocol::wl_compositor::WlCompositor;
use wayland_client::protocol::wl_display::WlDisplay;
use wayland_client::protocol::wl_fixes::WlFixes;
use wayland_client::protocol::wl_pointer::{self, WlPointer};
use wayland_client::protocol::wl_registry::{self, WlRegistry};
use wayland_client::protocol::wl_seat::{self, WlSeat};
use wayland_client::protocol::wl_surface::WlSurface;
use wayland_client::{Connection, Dispatch, QueueHandle};

use super::Fixture;
use crate::niri::NewClient;

#[derive(Default)]
struct SyncFlag(AtomicBool);

#[derive(Default)]
struct ClientState {
    compositor: Option<WlCompositor>,
    xdg_wm_base: Option<XdgWmBase>,
    spbm: Option<WpSinglePixelBufferManagerV1>,
    viewporter: Option<WpViewporter>,
    seat: Option<WlSeat>,
    pointer: Option<WlPointer>,
    pointer_warp: Option<WpPointerWarpV1>,
    alpha_modifier: Option<WpAlphaModifierV1>,
    fixes: Option<WlFixes>,
    xdg_dialog: Option<XdgWmDialogV1>,
    xdg_system_bell: Option<XdgSystemBellV1>,
    xdg_toplevel_icon: Option<XdgToplevelIconManagerV1>,
    xdg_toplevel_tag: Option<XdgToplevelTagManagerV1>,
    icon_sizes: Vec<i32>,
    last_enter_serial: Option<u32>,
    last_motion: Option<(f64, f64)>,
}

impl Dispatch<WlRegistry, bool> for ClientState {
    fn event(
        state: &mut Self,
        registry: &WlRegistry,
        event: wl_registry::Event,
        should_bind: &bool,
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        if !*should_bind {
            return;
        }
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
            "xdg_wm_base" => {
                state.xdg_wm_base = Some(registry.bind(name, 5, qh, ()));
            }
            "wp_single_pixel_buffer_manager_v1" => {
                state.spbm = Some(registry.bind(name, 1, qh, ()));
            }
            "wp_viewporter" => {
                state.viewporter = Some(registry.bind(name, 1, qh, ()));
            }
            "wl_seat" => {
                state.seat = Some(registry.bind(name, 7, qh, ()));
            }
            "wp_pointer_warp_v1" => {
                state.pointer_warp = Some(registry.bind(name, 1, qh, ()));
            }
            "wp_alpha_modifier_v1" => {
                state.alpha_modifier = Some(registry.bind(name, 1, qh, ()));
            }
            "wl_fixes" => {
                state.fixes = Some(registry.bind(name, 1, qh, ()));
            }
            "xdg_wm_dialog_v1" => {
                state.xdg_dialog = Some(registry.bind(name, 1, qh, ()));
            }
            "xdg_system_bell_v1" => {
                state.xdg_system_bell = Some(registry.bind(name, 1, qh, ()));
            }
            "xdg_toplevel_icon_manager_v1" => {
                state.xdg_toplevel_icon = Some(registry.bind(name, 1, qh, ()));
            }
            "xdg_toplevel_tag_manager_v1" => {
                state.xdg_toplevel_tag = Some(registry.bind(name, 1, qh, ()));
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

impl Dispatch<XdgWmBase, ()> for ClientState {
    fn event(
        _: &mut Self,
        wm_base: &XdgWmBase,
        event: xdg_wm_base::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let xdg_wm_base::Event::Ping { serial } = event {
            wm_base.pong(serial);
        }
    }
}

impl Dispatch<XdgSurface, ()> for ClientState {
    fn event(
        _: &mut Self,
        surface: &XdgSurface,
        event: xdg_surface::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let xdg_surface::Event::Configure { serial } = event {
            surface.ack_configure(serial);
        }
    }
}

impl Dispatch<XdgToplevel, ()> for ClientState {
    fn event(
        _: &mut Self,
        _: &XdgToplevel,
        _: xdg_toplevel::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WlSeat, ()> for ClientState {
    fn event(
        state: &mut Self,
        seat: &WlSeat,
        event: wl_seat::Event,
        _: &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        if let wl_seat::Event::Capabilities { .. } = event {
            if state.pointer.is_none() {
                state.pointer = Some(seat.get_pointer(qh, ()));
            }
        }
    }
}

impl Dispatch<WlPointer, ()> for ClientState {
    fn event(
        state: &mut Self,
        _: &WlPointer,
        event: wl_pointer::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            wl_pointer::Event::Enter { serial, .. } => {
                state.last_enter_serial = Some(serial);
            }
            wl_pointer::Event::Motion {
                surface_x,
                surface_y,
                ..
            } => {
                state.last_motion = Some((surface_x, surface_y));
            }
            _ => {}
        }
    }
}

impl Dispatch<XdgToplevelIconManagerV1, ()> for ClientState {
    fn event(
        state: &mut Self,
        _: &XdgToplevelIconManagerV1,
        event: xdg_toplevel_icon_manager_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let xdg_toplevel_icon_manager_v1::Event::IconSize { size } = event {
            state.icon_sizes.push(size);
        }
    }
}

wayland_client::delegate_noop!(ClientState: WlCompositor);
wayland_client::delegate_noop!(ClientState: ignore WlSurface);
wayland_client::delegate_noop!(ClientState: WpSinglePixelBufferManagerV1);
wayland_client::delegate_noop!(ClientState: ignore WlBuffer);
wayland_client::delegate_noop!(ClientState: WpViewporter);
wayland_client::delegate_noop!(ClientState: WpViewport);
wayland_client::delegate_noop!(ClientState: WpPointerWarpV1);
wayland_client::delegate_noop!(ClientState: WpAlphaModifierV1);
wayland_client::delegate_noop!(ClientState: WpAlphaModifierSurfaceV1);
wayland_client::delegate_noop!(ClientState: WlFixes);
wayland_client::delegate_noop!(ClientState: XdgWmDialogV1);
wayland_client::delegate_noop!(ClientState: XdgDialogV1);
wayland_client::delegate_noop!(ClientState: XdgSystemBellV1);
wayland_client::delegate_noop!(ClientState: XdgToplevelIconV1);
wayland_client::delegate_noop!(ClientState: XdgToplevelTagManagerV1);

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
        let _registry = display.get_registry(&qh, true);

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
                .dispatch(Some(Duration::from_millis(5)), &mut pair)
                .unwrap();
        }
    }

    fn create_mapped_window(
        &mut self,
        f: &mut Fixture,
        width: i32,
        height: i32,
        setup_before_commit: impl FnOnce(&Self, &WlSurface, &XdgToplevel),
    ) -> (WlSurface, XdgSurface, XdgToplevel, WpViewport, WlBuffer) {
        let surface = self
            .state
            .compositor
            .as_ref()
            .unwrap()
            .create_surface(&self.qh, ());
        let xdg_surface =
            self.state
                .xdg_wm_base
                .as_ref()
                .unwrap()
                .get_xdg_surface(&surface, &self.qh, ());
        let toplevel = xdg_surface.get_toplevel(&self.qh, ());
        setup_before_commit(self, &surface, &toplevel);
        surface.commit();
        self.roundtrip(f);

        let buffer = self.state.spbm.as_ref().unwrap().create_u32_rgba_buffer(
            0,
            0,
            0,
            u32::MAX,
            &self.qh,
            (),
        );
        let viewport = self
            .state
            .viewporter
            .as_ref()
            .unwrap()
            .get_viewport(&surface, &self.qh, ());
        viewport.set_destination(width, height);
        surface.attach(Some(&buffer), 0, 0);
        surface.commit();
        self.roundtrip(f);
        self.roundtrip(f);

        (surface, xdg_surface, toplevel, viewport, buffer)
    }
}

#[test]
fn new_wayland_globals_work_end_to_end() {
    let mut f = Fixture::new();
    f.add_output(1, (1280, 720));

    let mut client = TestClient::connect(&mut f);
    assert!(client.state.pointer_warp.is_some());
    assert!(client.state.alpha_modifier.is_some());
    assert!(client.state.fixes.is_some());
    assert!(client.state.xdg_dialog.is_some());
    assert!(client.state.xdg_system_bell.is_some());
    assert!(client.state.xdg_toplevel_icon.is_some());
    assert!(client.state.xdg_toplevel_tag.is_some());

    let mut sizes = client.state.icon_sizes.clone();
    sizes.sort_unstable();
    assert_eq!(sizes, vec![16, 24, 32, 48, 64]);

    // wl_fixes::destroy_registry works without protocol error.
    let tmp_registry = client.display.get_registry(&client.qh, false);
    client
        .state
        .fixes
        .as_ref()
        .unwrap()
        .destroy_registry(&tmp_registry);
    client.roundtrip(&mut f);

    // 1. Main tiled window with alpha_modifier, toplevel_tag, and toplevel_icon.
    let (surf1, _xdg1, toplevel1, _vp1, _buf1) =
        client.create_mapped_window(&mut f, 400, 300, |c, surf, top| {
            let alpha = c
                .state
                .alpha_modifier
                .as_ref()
                .unwrap()
                .get_surface(surf, &c.qh, ());
            alpha.set_multiplier(u32::MAX / 2);

            let tag_mgr = c.state.xdg_toplevel_tag.as_ref().unwrap();
            tag_mgr.set_toplevel_tag(top, "main-window".to_string());
            tag_mgr.set_toplevel_description(top, "Primary editor window".to_string());

            let icon_mgr = c.state.xdg_toplevel_icon.as_ref().unwrap();
            let icon = icon_mgr.create_icon(&c.qh, ());
            icon.set_name("utilities-terminal".to_string());
            icon_mgr.set_icon(top, Some(&icon));
        });

    let server_surf1 = f
        .niri()
        .layout
        .windows()
        .next()
        .unwrap()
        .1
        .toplevel()
        .wl_surface()
        .clone();
    with_states(&server_surf1, |states| {
        let mut alpha_state = states.cached_state.get::<AlphaModifierSurfaceCachedState>();
        let mult = alpha_state.current().multiplier_f32().unwrap();
        assert!((mult - 0.5).abs() < 0.01, "expected ~0.5, got {mult}");

        let tag_data = states
            .data_map
            .get::<XdgToplevelTagSurfaceData>()
            .expect("tag data missing");
        assert_eq!(tag_data.tag().as_deref(), Some("main-window"));
        assert_eq!(
            tag_data.description().as_deref(),
            Some("Primary editor window")
        );
    });

    // 2. Dialog window using xdg-dialog-v1 opens as floating by default.
    let (_surf2, _xdg2, _toplevel2, _vp2, _buf2) =
        client.create_mapped_window(&mut f, 320, 200, |c, _surf, top| {
            let dialog = c
                .state
                .xdg_dialog
                .as_ref()
                .unwrap()
                .get_xdg_dialog(top, &c.qh, ());
            dialog.set_modal();
        });

    let floating_count = {
        let niri = f.niri();
        let ws = niri.layout.active_workspace().unwrap();
        niri.layout
            .windows()
            .filter(|(_, m)| ws.is_floating(&m.window))
            .count()
    };
    assert_eq!(floating_count, 1, "xdg-dialog-v1 window must open floating");

    // 3. System bell marks unfocused window urgent, and does not mark focused window.
    let bell = client.state.xdg_system_bell.as_ref().unwrap().clone();
    bell.ring(Some(&surf1));
    client.roundtrip(&mut f);

    let (focused_urgent, unfocused_urgent) = {
        let mut focused_urgent = false;
        let mut unfocused_urgent = false;
        for (_, m) in f.niri().layout.windows() {
            if m.toplevel().wl_surface() == &server_surf1 {
                unfocused_urgent = m.is_urgent();
            } else {
                focused_urgent = m.is_urgent();
            }
        }
        (focused_urgent, unfocused_urgent)
    };
    assert!(unfocused_urgent, "bell on unfocused window must set urgent");
    assert!(!focused_urgent);

    // 4. Pointer warp: focus surf1 with pointer, verify valid warp succeeds and invalid serial/OOB fails.
    let ptr_target = {
        let niri = f.niri();
        let (mon, (ws, ws_geo)) = niri
            .layout
            .monitors()
            .find_map(|mon| {
                mon.workspaces_with_render_geo()
                    .find(|(ws, _)| {
                        ws.tiles_with_render_positions()
                            .any(|(t, _, _)| t.window().toplevel().wl_surface() == &server_surf1)
                    })
                    .map(|rv| (mon, rv))
            })
            .unwrap();
        let (tile, tile_off, _) = ws
            .tiles_with_render_positions()
            .find(|(t, _, _)| t.window().toplevel().wl_surface() == &server_surf1)
            .unwrap();
        let out_loc = niri
            .global_space
            .output_geometry(mon.output())
            .unwrap()
            .loc
            .to_f64();
        out_loc + ws_geo.loc + tile_off + tile.buf_loc()
    };

    f.state
        .server
        .state
        .move_cursor(ptr_target + smithay::utils::Point::from((10., 10.)));
    client.roundtrip(&mut f);
    let enter_serial = client
        .state
        .last_enter_serial
        .expect("pointer must enter surf1");
    let pointer = client.state.pointer.as_ref().unwrap().clone();
    let warp = client.state.pointer_warp.as_ref().unwrap().clone();

    // Valid warp inside surf1 (400x300) -> moves cursor to origin + (120, 80).
    warp.warp_pointer(&surf1, &pointer, 120.0, 80.0, enter_serial);
    client.roundtrip(&mut f);
    let loc_after_valid = f.niri().seat.get_pointer().unwrap().current_location();
    assert!((loc_after_valid.x - (ptr_target.x + 120.0)).abs() < 1e-3);
    assert!((loc_after_valid.y - (ptr_target.y + 80.0)).abs() < 1e-3);

    // Invalid serial -> rejected.
    warp.warp_pointer(&surf1, &pointer, 50.0, 50.0, enter_serial.wrapping_add(999));
    client.roundtrip(&mut f);
    let loc_after_bad_serial = f.niri().seat.get_pointer().unwrap().current_location();
    assert_eq!(loc_after_bad_serial, loc_after_valid);

    // Out of bounds -> rejected.
    warp.warp_pointer(&surf1, &pointer, 9999.0, 9999.0, enter_serial);
    client.roundtrip(&mut f);
    let loc_after_oob = f.niri().seat.get_pointer().unwrap().current_location();
    assert_eq!(loc_after_oob, loc_after_valid);

    drop(toplevel1);
}

#[test]
fn xdg_dialog_modal_redirects_activation_and_floats_dynamically() {
    let mut f = Fixture::new();
    f.add_output(1, (1920, 1080));

    let mut client = TestClient::connect(&mut f);

    // 1. Create parent tiled window.
    let (_parent_surf, _parent_xdg, parent_top, _parent_vp, _parent_buf) =
        client.create_mapped_window(&mut f, 400, 300, |_, _, _| {});
    let parent_win = f.niri().layout.windows().next().unwrap().1.window.clone();
    let parent_wl = parent_win.toplevel().unwrap().wl_surface().clone();

    // 2. Create child window initially tiled (no parent/dialog yet), then set parent + modal after mapping.
    let (_child_surf, _child_xdg, child_top, _child_vp, _child_buf) =
        client.create_mapped_window(&mut f, 300, 200, |_, _, _| {});
    let child_win = f
        .niri()
        .layout
        .windows()
        .find(|(_, m)| m.toplevel().wl_surface() != &parent_wl)
        .unwrap()
        .1
        .window
        .clone();

    // Initially child is tiled.
    assert!(
        !f.niri()
            .layout
            .active_workspace()
            .unwrap()
            .is_floating(&child_win),
        "child must start tiled before xdg_dialog"
    );

    // Focus parent, then attach parent and mark child as modal dialog dynamically.
    f.niri().layout.activate_window(&parent_win);
    assert_eq!(
        f.niri().layout.focus().map(|m| m.window.clone()),
        Some(parent_win.clone())
    );

    child_top.set_parent(Some(&parent_top));
    let dialog = client
        .state
        .xdg_dialog
        .as_ref()
        .unwrap()
        .get_xdg_dialog(&child_top, &client.qh, ());
    dialog.set_modal();
    client.roundtrip(&mut f);

    assert!(
        f.niri()
            .layout
            .active_workspace()
            .unwrap()
            .is_floating(&child_win),
        "dynamic xdg-dialog-v1 must float the window"
    );
    assert_eq!(
        f.niri().layout.focus().map(|m| m.window.clone()),
        Some(child_win.clone()),
        "modal dialog must take focus when parent is focused"
    );

    // Trying to activate parent redirects to modal child.
    f.niri().layout.activate_window(&parent_win);
    assert_eq!(
        f.niri().layout.focus().map(|m| m.window.clone()),
        Some(child_win.clone()),
        "activating parent must redirect focus to modal child"
    );

    // After unsetting modal, activating parent succeeds.
    dialog.unset_modal();
    client.roundtrip(&mut f);
    f.niri().layout.activate_window(&parent_win);
    assert_eq!(
        f.niri().layout.focus().map(|m| m.window.clone()),
        Some(parent_win.clone()),
        "after unset_modal, activating parent must focus parent"
    );

    drop(dialog);
    drop(child_top);
    drop(parent_top);
}
