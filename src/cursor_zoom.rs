//! Temporary pointer enlargement ("shake to find", like macOS) plus manual IPC zoom.
//!
//! When enabled via `cursor { shake-to-find { ... } }`, rapid direction reversals of the pointer
//! (while no mouse button is held and pointer isn't locked/hidden) smoothly scale up the cursor
//! and hold it briefly before shrinking back to 1.0x. When at rest (`!on(now)`), the compositor
//! uses the normal hardware cursor plane with zero overhead.

use std::cell::RefCell;
use std::time::Duration;

use smithay::utils::{Logical, Point};

pub const MAX_ZOOM: f64 = 8.;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sensitivity {
    Low,
    Normal,
    High,
}

impl Sensitivity {
    /// `(min_stroke_px, reversals_needed, max_gap_secs)` in logical pointer pixels.
    fn thresholds(self) -> (f64, usize, f64) {
        match self {
            Self::Low => (70., 5, 0.32),
            Self::Normal => (45., 4, 0.34),
            Self::High => (28., 3, 0.38),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ShakeConfig {
    pub enabled: bool,
    pub zoom: f64,
    pub sensitivity: Sensitivity,
    pub grow_ms: u32,
    pub hold_ms: u32,
    pub shrink_ms: u32,
    pub pixelated: bool,
}

impl Default for ShakeConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            zoom: 3.5,
            sensitivity: Sensitivity::Normal,
            grow_ms: 150,
            hold_ms: 650,
            shrink_ms: 240,
            pixelated: false,
        }
    }
}

#[derive(Clone, Copy)]
struct ZoomAnim {
    from: f64,
    to: f64,
    start: Duration,
    ms: u32,
}

impl Default for ZoomAnim {
    fn default() -> Self {
        Self {
            from: 1.,
            to: 1.,
            start: Duration::ZERO,
            ms: 0,
        }
    }
}

impl ZoomAnim {
    fn value(self, now: Duration) -> f64 {
        if self.ms == 0 {
            return self.to;
        }
        let t = (now.saturating_sub(self.start).as_secs_f64() * 1000. / f64::from(self.ms))
            .clamp(0., 1.);
        let e = 1. - (1. - t).powi(3);
        self.from + (self.to - self.from) * e
    }

    fn animating(self, now: Duration) -> bool {
        self.ms > 0 && now < self.start + Duration::from_millis(u64::from(self.ms))
    }
}

const SHAKE_WINDOW: f64 = 1.1;

#[derive(Default)]
struct AxisTracker {
    dir: i8,
    run: f64,
    flips: Vec<f64>,
}

impl AxisTracker {
    fn reset(&mut self) {
        self.dir = 0;
        self.run = 0.;
        self.flips.clear();
    }

    fn feed(&mut self, delta: f64, now_s: f64, stroke: f64, need: usize, gap: f64) -> bool {
        if delta.abs() < 1e-4 {
            return false;
        }
        let d = if delta > 0. { 1 } else { -1 };
        if d == self.dir {
            self.run += delta.abs();
            return false;
        }
        let counted = self.dir != 0 && self.run >= stroke;
        self.dir = d;
        self.run = delta.abs();
        if !counted {
            return false;
        }
        if self.flips.last().is_some_and(|&last| now_s - last > gap) {
            self.flips.clear();
        }
        self.flips.push(now_s);
        self.flips.retain(|&t| now_s - t <= SHAKE_WINDOW);
        self.flips.len() >= need
    }
}

#[derive(Default)]
struct State {
    config: ShakeConfig,
    anim: ZoomAnim,
    /// When set, shake-to-find is active and will begin shrinking back once `now >= hold_until`.
    hold_until: Option<Duration>,
    axis_x: AxisTracker,
    axis_y: AxisTracker,
    held_buttons: u32,
}

thread_local! {
    static STATE: RefCell<State> = RefCell::new(State::default());
}

pub fn configure(cfg: ShakeConfig) {
    STATE.with_borrow_mut(|s| {
        s.config = ShakeConfig {
            zoom: if cfg.zoom.is_finite() {
                cfg.zoom.clamp(1.2, MAX_ZOOM)
            } else {
                3.5
            },
            ..cfg
        };
        if !cfg.enabled {
            s.axis_x.reset();
            s.axis_y.reset();
            if s.hold_until.take().is_some() {
                s.anim = ZoomAnim::default();
            }
        }
    });
}

pub fn pixelated() -> bool {
    STATE.with_borrow(|s| s.config.pixelated)
}

/// Manually set zoom (via IPC). Cancels any pending shake auto-shrink.
pub fn set(to: f64, ms: u32, now: Duration) {
    STATE.with_borrow_mut(|s| {
        let from = s.anim.value(now);
        let to = if to.is_finite() {
            to.clamp(1., MAX_ZOOM)
        } else {
            1.
        };
        s.hold_until = None;
        s.anim = ZoomAnim {
            from,
            to,
            start: now,
            ms,
        };
    });
}

/// Track pointer button press/release so dragging never triggers shake-to-find.
pub fn on_button(pressed: bool) {
    STATE.with_borrow_mut(|s| {
        if pressed {
            s.held_buttons = s.held_buttons.saturating_add(1);
        } else {
            s.held_buttons = s.held_buttons.saturating_sub(1);
        }
        s.axis_x.reset();
        s.axis_y.reset();
    });
}

/// Feed a logical pointer delta. Returns `Some(hold_duration)` when a shake triggers or extends
/// the hold deadline, so the caller can arm a one-shot timer and request a redraw.
pub fn on_motion(
    delta: Point<f64, Logical>,
    now: Duration,
    suppressed: bool,
) -> Option<Duration> {
    STATE.with_borrow_mut(|s| {
        if !s.config.enabled {
            return None;
        }
        if suppressed || s.held_buttons > 0 {
            s.axis_x.reset();
            s.axis_y.reset();
            return None;
        }
        let (stroke, need, gap) = s.config.sensitivity.thresholds();
        let now_s = now.as_secs_f64();
        let hit = s.axis_x.feed(delta.x, now_s, stroke, need, gap)
            | s.axis_y.feed(delta.y, now_s, stroke, need, gap);
        if !hit {
            return None;
        }

        let hold = Duration::from_millis(u64::from(s.config.hold_ms));
        let deadline = now + hold;
        s.hold_until = Some(deadline);

        if s.anim.to < s.config.zoom - 0.01 {
            let from = s.anim.value(now);
            s.anim = ZoomAnim {
                from,
                to: s.config.zoom,
                start: now,
                ms: s.config.grow_ms,
            };
        }

        Some(hold)
    })
}

/// Check if the shake hold period has expired; if so, start smoothly shrinking back to 1.0x.
/// Returns `true` if a shrink animation was just started.
pub fn tick(now: Duration) -> bool {
    STATE.with_borrow_mut(|s| {
        let Some(until) = s.hold_until else {
            return false;
        };
        if now < until {
            return false;
        }
        s.hold_until = None;
        let from = s.anim.value(now);
        s.anim = ZoomAnim {
            from,
            to: 1.,
            start: now,
            ms: s.config.shrink_ms,
        };
        true
    })
}

pub fn value(now: Duration) -> f64 {
    STATE.with_borrow(|s| s.anim.value(now))
}

pub fn animating(now: Duration) -> bool {
    STATE.with_borrow(|s| s.anim.animating(now))
}

pub fn on(now: Duration) -> bool {
    value(now) > 1.01
}

/// Target peak zoom of the active zoom/shake animation (at least current value).
pub fn peak_zoom(now: Duration) -> f64 {
    STATE.with_borrow(|s| {
        let cur = s.anim.value(now);
        let peak = s.anim.to.max(s.anim.from).max(cur);
        if s.hold_until.is_some() {
            peak.max(s.config.zoom)
        } else {
            peak
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grows_and_settles() {
        let t0 = Duration::from_secs(10);
        set(4., 200, t0);
        assert_eq!(value(t0), 1.);
        assert!(animating(t0 + Duration::from_millis(100)));
        let mid = value(t0 + Duration::from_millis(100));
        assert!(mid > 2.5 && mid < 4.);
        assert_eq!(value(t0 + Duration::from_millis(300)), 4.);
        assert!(!animating(t0 + Duration::from_millis(300)));
        set(0.5, 0, t0 + Duration::from_millis(300));
        assert_eq!(value(t0 + Duration::from_millis(300)), 1.);
        assert!(!on(t0 + Duration::from_millis(300)));
    }

    #[test]
    fn shake_triggers_and_shrinks() {
        configure(ShakeConfig {
            enabled: true,
            zoom: 3.5,
            sensitivity: Sensitivity::Normal,
            grow_ms: 100,
            hold_ms: 500,
            shrink_ms: 200,
            pixelated: false,
        });
        let mut t = Duration::from_secs(20);
        let mut triggered = false;
        for i in 0..8 {
            let dx = if i % 2 == 0 { 60. } else { -60. };
            t += Duration::from_millis(60);
            if on_motion(Point::from((dx, 0.)), t, false).is_some() {
                triggered = true;
            }
        }
        assert!(triggered);
        assert!(on(t + Duration::from_millis(100)));
        assert!(!tick(t + Duration::from_millis(200)));
        assert!(tick(t + Duration::from_millis(600)));
        assert!(!on(t + Duration::from_millis(900)));
        configure(ShakeConfig::default());
    }
}
