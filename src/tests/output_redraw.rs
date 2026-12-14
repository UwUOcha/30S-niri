use std::time::Duration;

use calloop::timer::Timer;
use smithay::utils::Rectangle;

use super::Fixture;
use crate::frame_clock::ScheduledFrame;
use crate::niri::{cursor_margin_touches, RedrawState};

#[test]
fn tearing_cancels_the_registered_jit_timer_and_draws_this_turn() {
    let mut f = Fixture::new();
    f.add_output(1, (800, 600));
    let output = f.niri_output(1);
    let state = f.niri_state();
    let niri = &mut state.niri;
    let token = niri
        .event_loop
        .insert_source(Timer::from_duration(Duration::from_secs(60)), |_, _, _| {
            panic!("cancelled timer fired")
        })
        .unwrap();
    let scheduled = ScheduledFrame {
        target_presentation_time: Duration::from_secs(61),
        predicted_render_time: Duration::from_millis(1),
    };
    niri.output_state.get_mut(&output).unwrap().redraw_state =
        RedrawState::WaitingForRenderTimer { token, scheduled };
    let seq = niri.output_state[&output].frame_callback_sequence;
    niri.queue_redraw(&output);
    niri.redraw_queued_outputs(&mut state.backend);
    assert!(matches!(
        niri.output_state[&output].redraw_state,
        RedrawState::WaitingForRenderTimer { .. }
    ));
    assert_eq!(niri.output_state[&output].frame_callback_sequence, seq);

    niri.config.borrow_mut().debug.force_tearing = true;
    niri.redraw_queued_outputs(&mut state.backend);
    assert!(matches!(
        niri.output_state[&output].redraw_state,
        RedrawState::Idle
    ));
    assert_eq!(
        niri.output_state[&output].frame_callback_sequence,
        seq.wrapping_add(1)
    );
    assert!(matches!(
        niri.event_loop.update(&token),
        Err(calloop::Error::InvalidToken)
    ));
}

#[test]
fn cursor_margin_only_touches_actual_neighbors() {
    let right = Rectangle::new((800, 200).into(), (640, 480).into());
    let above = Rectangle::new((150, -600).into(), (500, 600).into());
    assert!(!cursor_margin_touches((1., 300.).into(), right)); // outer left
    assert!(!cursor_margin_touches((790., 50.).into(), right)); // above offset peer
    assert!(cursor_margin_touches((736., 136.).into(), right)); // exact corner contact
    assert!(!cursor_margin_touches((735.9, 136.).into(), right));
    assert!(cursor_margin_touches((799., 500.).into(), right));
    assert!(cursor_margin_touches((400., 63.5).into(), above));
    assert!(!cursor_margin_touches((400., 65.).into(), above));
    assert!(!cursor_margin_touches((799., 2.).into(), above));
}

#[test]
fn tablet_warp_redraws_old_and_new_footprints_but_not_unrelated_outputs() {
    let mut f = Fixture::new();
    for n in 1..=4 {
        f.add_output(n, (800, 600));
    }
    let outputs = [1, 2, 3, 4].map(|n| f.niri_output(n));
    let niri = f.niri();
    for (i, out) in outputs.iter().enumerate() {
        niri.global_space.map_output(out, (i as i32 * 800, 0));
        niri.output_state.get_mut(out).unwrap().redraw_state = RedrawState::Idle;
    }
    niri.tablet_cursor_location = Some((300., 200.).into());
    niri.refresh_pointer_outputs();
    niri.tablet_cursor_location = Some((2402., 200.).into());
    niri.queue_redraw_at_cursor();
    niri.refresh_pointer_outputs();
    assert_eq!(
        outputs.map(|o| matches!(
            niri.output_state[&o].redraw_state,
            RedrawState::Queued { .. }
        )),
        [true, false, true, true]
    );
}

#[test]
fn living_cursor_warp_preserves_ripple_output_then_cleans_up_when_hidden() {
    use crate::{cursor_fx as fx, niri::PointerVisibility};

    let mut f = Fixture::new();
    for n in 1..=4 {
        f.add_output(n, (800, 600));
    }
    let outputs = [1, 2, 3, 4].map(|n| f.niri_output(n));
    let niri = f.niri();
    for (i, out) in outputs.iter().enumerate() {
        niri.global_space.map_output(out, (i as i32 * 800, 0));
    }
    fx::set(fx::Params { on: true, ..Default::default() });
    let pos = (790., 200.).into();
    niri.tablet_cursor_location = Some(pos);
    niri.refresh_pointer_outputs();
    let now = niri.clock.now();
    fx::button(true, now);
    fx::update(now, pos, None, true, false).unwrap();
    niri.tablet_cursor_location = Some((2800., 200.).into());
    let queued = |niri: &crate::niri::Niri| outputs.each_ref().map(|o|
        matches!(niri.output_state[o].redraw_state, RedrawState::Queued { .. }));
    let clear = |niri: &mut crate::niri::Niri| {
        for out in &outputs {
            niri.output_state.get_mut(out).unwrap().redraw_state = RedrawState::Idle;
        }
    };
    clear(niri);
    niri.cursor_move_pending = true;
    niri.refresh_pointer_outputs();
    assert_eq!(queued(niri), [true, true, false, true]);
    clear(niri);
    niri.cursor_move_pending = false;
    niri.pointer_visibility = PointerVisibility::Hidden;
    niri.refresh_pointer_outputs();
    assert_eq!(queued(niri), [true, true, false, true]);
    assert!(!fx::animating(now));
    clear(niri);
    niri.refresh_pointer_outputs();
    assert_eq!(queued(niri), [false; 4]);
}

#[test]
fn hybrid_living_cursor_uses_software_only_for_events() {
    use std::time::Duration;

    use smithay::input::pointer::{CursorIcon, CursorImageStatus};

    use crate::cursor_fx as fx;

    let mut f = Fixture::new();
    for n in 1..=2 {
        f.add_output(n, (800, 600));
    }
    let outputs = [1, 2].map(|n| f.niri_output(n));
    let niri = f.niri();
    for (i, out) in outputs.iter().enumerate() {
        niri.global_space.map_output(out, (i as i32 * 800, 0));
    }
    let queued = |niri: &crate::niri::Niri| {
        outputs.each_ref().map(|o| {
            matches!(niri.output_state[o].redraw_state, RedrawState::Queued { .. })
        })
    };
    let clear = |niri: &mut crate::niri::Niri| {
        for out in &outputs {
            niri.output_state.get_mut(out).unwrap().redraw_state = RedrawState::Idle;
        }
    };

    fx::set(fx::Params {
        on: true,
        size: 1.,
        sway: 0.,
        shadow: 0.,
        bounce: 1.,
        ripple: 1.,
        pop: 1.,
        ..Default::default()
    });

    let t0 = Duration::from_secs(10);
    niri.clock.set_unadjusted(t0);
    niri.tablet_cursor_location = Some((300., 200.).into());
    niri.refresh_pointer_outputs();
    clear(niri);

    // Normal cursor motion in hybrid mode does not disable hardware cursor or force redraw.
    niri.tablet_cursor_location = Some((350., 210.).into());
    niri.cursor_move_pending = true;
    niri.refresh_pointer_outputs();
    niri.cursor_move_pending = false;
    assert!(!niri.cursor_effects_active_on(&outputs[0]));
    assert_eq!(queued(niri), [false, false]);

    // Click triggers bounce/ripple and switches to software cursor for the active output.
    niri.living_cursor_click();
    niri.refresh_pointer_outputs();
    assert!(niri.cursor_effects_active_on(&outputs[0]));
    assert_eq!(queued(niri), [true, false]);

    let t1 = t0 + Duration::from_millis(10);
    niri.clock.set_unadjusted(t1);
    assert!(fx::update(t1, (350., 210.).into(), None, true, false).is_some());

    // Once ripple/bounce finish, hybrid mode returns to hardware cursor after one cleanup redraw.
    clear(niri);
    let t2 = t1 + Duration::from_millis(500);
    niri.clock.set_unadjusted(t2);
    assert!(!niri.cursor_effects_active_on(&outputs[0]));
    niri.refresh_pointer_outputs();
    assert_eq!(queued(niri), [true, false]);
    clear(niri);
    niri.refresh_pointer_outputs();
    assert_eq!(queued(niri), [false, false]);

    // Shape change triggers pop animation, then returns to hardware cursor.
    niri.cursor_manager
        .set_cursor_image(CursorImageStatus::Named(CursorIcon::Pointer));
    niri.refresh_pointer_outputs();
    assert!(niri.cursor_effects_active_on(&outputs[0]));
    assert_eq!(queued(niri), [true, false]);
    clear(niri);
    niri.clock.set_unadjusted(t2 + Duration::from_millis(250));
    assert!(!niri.cursor_effects_active_on(&outputs[0]));
    niri.refresh_pointer_outputs();
    assert_eq!(queued(niri), [true, false]);
    clear(niri);
    niri.refresh_pointer_outputs();
    assert_eq!(queued(niri), [false, false]);
}
