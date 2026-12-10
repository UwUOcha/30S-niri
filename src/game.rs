//! Game-mode helpers: throttle non-game outputs and lock the pointer to a fullscreen game output.
//!
//! - `set-background-fps N [--output GAME]`: non-game outputs redraw at most `N` times per second
//!   (0 = off). Outputs being screencast (directly or via a window on them) are never throttled.
//! - `set-pointer-lock [--on true|false] [--output GAME]`: while a fullscreen window on top of
//!   that output has focus, the pointer cannot leave that output (holding Mod lets it out).

use std::time::Duration;

use smithay::output::Output;
use smithay::reexports::calloop::timer::{TimeoutAction, Timer};
use smithay::utils::{Logical, Rectangle};

#[cfg(feature = "xdp-gnome-screencast")]
use crate::niri::CastTarget;
use crate::niri::Niri;
use crate::utils::get_monotonic_time;

impl Niri {
    pub fn set_background_fps(&mut self, fps: u32, keep: Option<String>) {
        self.background_fps = (fps > 0).then_some(fps);
        self.background_keep = keep.or_else(|| self.layout.active_output().map(|o| o.name()));
        for state in self.output_state.values_mut() {
            state.background_until = None;
        }
    }

    pub fn set_pointer_lock(&mut self, on: bool, output: Option<String>) {
        self.pointer_lock_output = on
            .then(|| output.or_else(|| self.layout.active_output().map(|o| o.name())))
            .flatten();
    }

    /// The game output's geometry while a fullscreen window on top of it is focused.
    pub fn pointer_lock_geometry(&self) -> Option<Rectangle<i32, Logical>> {
        let name = self.pointer_lock_output.as_deref()?;
        let output = self.global_space.outputs().find(|o| o.name() == name)?;
        let game = self
            .layout
            .monitor_for_output(output)?
            .fullscreen_window_above_top_layer()?;
        (self.layout.focus()?.id() == game.id())
            .then(|| self.global_space.output_geometry(output))
            .flatten()
    }

    /// Whether `output` must wait before its queued redraw; arms a one-shot wake timer.
    pub fn background_wait(&mut self, output: &Output) -> bool {
        let Some(fps) = self.background_fps else {
            return false;
        };
        if self.background_keep.as_deref() == Some(output.name().as_str()) || self.is_cast(output) {
            return false;
        }
        let now = get_monotonic_time();
        let state = self.output_state.get_mut(output).unwrap();
        if let Some(until) = state.background_until {
            return now < until;
        }
        let Some(last) = state.last_redraw_at else {
            return false;
        };
        let next = last + Duration::from_secs(1) / fps;
        if now >= next {
            return false;
        }
        state.background_until = Some(next);
        let output = output.clone();
        self.event_loop
            .insert_source(Timer::from_duration(next - now), move |_, _, state| {
                if let Some(s) = state.niri.output_state.get_mut(&output) {
                    s.background_until = None;
                }
                TimeoutAction::Drop
            })
            .unwrap();
        true
    }

    #[cfg(feature = "xdp-gnome-screencast")]
    fn is_cast(&self, output: &Output) -> bool {
        self.casting.casts.iter().any(|cast| match &cast.target {
            CastTarget::Nothing => false,
            CastTarget::Output { name, .. } => *name == output.name(),
            CastTarget::Window { id } => self.layout.windows().any(|(mon, m)| {
                m.id().get() == *id && mon.is_some_and(|mon| mon.output() == output)
            }),
        })
    }

    #[cfg(not(feature = "xdp-gnome-screencast"))]
    fn is_cast(&self, _output: &Output) -> bool {
        false
    }
}
