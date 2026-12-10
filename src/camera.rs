//! Smooth cursor-following zoom camera (Recordly / macOS zoom style).
//!
//! Only the rendered image of the output moves: pointer coordinates, clicks and windows stay in
//! their layout positions. The camera zooms and pans on a barely-overdamped spring with a 25%
//! inner safe zone and optional shutter motion blur (`shaders/camera.frag`). When at rest
//! (`zoom == 1.0`, off), zero framebuffer effect overhead is incurred.

use std::cell::RefCell;
use std::time::Duration;

use smithay::utils::{Logical, Point, Size};

const SAFE: f64 = 0.25;
const SHUTTER: f64 = 1.4;
const MAX_SMEAR: f64 = 42.;
pub const POINTER_GROW: f64 = 0.5;

#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub allowed: bool,
    pub zoom: f64,
    pub smooth: f64,
    pub blur: f64,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            allowed: true,
            zoom: 2.0,
            smooth: 1.0,
            blur: 0.8,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Spring {
    x: f64,
    v: f64,
}

impl Spring {
    fn step(&mut self, target: f64, k: f64, c: f64, m: f64, mut dt: f64) {
        while dt > 0. {
            let h = dt.min(0.002);
            let a = (-k * (self.x - target) - c * self.v) / m;
            self.v += a * h;
            self.x += self.v * h;
            dt -= h;
        }
    }

    fn settled(&self, target: f64, eps: f64) -> bool {
        (self.x - target).abs() < eps && self.v.abs() < eps * 20.
    }

    fn snap(&mut self, x: f64) {
        self.x = x;
        self.v = 0.;
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Frame {
    pub zoom: f64,
    pub focus: Point<f64, Logical>,
    pub half: (f64, f64),
    pub smear: (f64, f64),
    pub radial: f64,
}

impl Frame {
    pub fn to_screen(&self, p: Point<f64, Logical>) -> Point<f64, Logical> {
        Point::from((
            (p.x - self.focus.x) * self.zoom + self.half.0,
            (p.y - self.focus.y) * self.zoom + self.half.1,
        ))
    }

    pub fn pointer_grow(&self) -> f64 {
        1. + (self.zoom - 1.) * POINTER_GROW
    }
}

struct State {
    params: Params,
    on: bool,
    active_zoom: f64,
    output: Option<String>,
    last: Option<Duration>,
    zoom: Spring,
    fx: Spring,
    fy: Spring,
    goal: (f64, f64),
    prev: Option<(f64, f64, f64)>,
    frame: Option<(String, Frame)>,
}

thread_local! {
    static STATE: RefCell<State> = RefCell::new(State {
        params: Params::default(),
        on: false,
        active_zoom: 2.0,
        output: None,
        last: None,
        zoom: Spring { x: 1., v: 0. },
        fx: Spring::default(),
        fy: Spring::default(),
        goal: (0., 0.),
        prev: None,
        frame: None,
    });
}

fn finite(x: f64, or: f64) -> f64 {
    if x.is_finite() {
        x
    } else {
        or
    }
}

pub fn set(params: Params) {
    STATE.with_borrow_mut(|s| {
        let zoom = finite(params.zoom, 2.0).clamp(1.1, 5.);
        s.params = Params {
            allowed: params.allowed,
            zoom,
            smooth: finite(params.smooth, 1.).clamp(0.3, 3.),
            blur: finite(params.blur, 0.8).clamp(0., 3.),
        };
        if !s.on {
            s.active_zoom = zoom;
        }
        if !params.allowed {
            s.on = false;
        }
    });
}

pub fn toggle() {
    STATE.with_borrow_mut(|s| {
        if !s.params.allowed {
            s.on = false;
            return;
        }
        s.on = !s.on;
        if s.on {
            s.active_zoom = s.params.zoom;
            if s.zoom.x <= 1.001 {
                s.output = None;
            }
        }
    });
}

/// Step the camera zoom level up (factor > 1.0) or down (factor < 1.0).
/// Zooming in from rest activates the camera; zooming out below 1.08 turns it off.
pub fn step_zoom(factor: f64) {
    if !factor.is_finite() || factor <= 0. {
        return;
    }
    STATE.with_borrow_mut(|s| {
        if !s.params.allowed {
            return;
        }
        if !s.on {
            if factor > 1. {
                s.on = true;
                s.active_zoom = factor.clamp(1.25, 5.);
                if s.zoom.x <= 1.001 {
                    s.output = None;
                }
            }
            return;
        }
        let next = s.active_zoom * factor;
        if next <= 1.08 {
            s.on = false;
            s.active_zoom = s.params.zoom;
        } else {
            s.active_zoom = next.clamp(1.1, 5.);
        }
    });
}

pub fn is_on() -> bool {
    STATE.with_borrow(|s| s.on)
}

/// Logical IPC state. The animation can still be settling when the camera is off.
pub fn target() -> (bool, f64) {
    STATE.with_borrow(|s| (s.on, if s.on { s.active_zoom } else { 1. }))
}

/// True whenever the camera is zoomed in or still animating back to 1.0x.
pub fn is_active() -> bool {
    STATE.with_borrow(|s| s.on || s.output.is_some() || s.zoom.x > 1.001)
}

pub fn update(
    output: &str,
    now: Duration,
    pointer: Option<Point<f64, Logical>>,
    size: Size<f64, Logical>,
) -> Option<Frame> {
    STATE.with_borrow_mut(|s| {
        let resting = !s.on && s.zoom.x <= 1.001 && s.zoom.v.abs() < 0.01;
        if resting {
            s.output = None;
            s.frame = None;
            s.last = None;
            s.prev = None;
            s.zoom.snap(1.);
            return None;
        }
        match &s.output {
            Some(o) if o != output => return None,
            Some(_) => (),
            None => {
                let p = pointer?;
                s.output = Some(output.to_owned());
                s.fx.snap(p.x);
                s.fy.snap(p.y);
                s.goal = (p.x, p.y);
                s.zoom.snap(1.);
                s.last = None;
                s.prev = None;
            }
        }
        if let (Some(last), Some((o, f))) = (s.last, &s.frame) {
            if now <= last && o == output {
                return Some(*f);
            }
        }

        let dt = match s.last {
            Some(last) if now > last => (now - last).as_secs_f64().min(0.1),
            _ => 0.,
        };
        s.last = Some(now);

        let p = s.params;
        let target_zoom = if s.on { s.active_zoom } else { 1. };
        let (w, h) = (size.w, size.h);

        if s.on {
            if let Some(ptr) = pointer {
                let half = (w / (2. * target_zoom), h / (2. * target_zoom));
                let inset = (half.0 * 2. * SAFE, half.1 * 2. * SAFE);
                if ptr.x < s.goal.0 - half.0 + inset.0 || ptr.x > s.goal.0 + half.0 - inset.0 {
                    s.goal.0 = ptr.x;
                }
                if ptr.y < s.goal.1 - half.1 + inset.1 || ptr.y > s.goal.1 + half.1 - inset.1 {
                    s.goal.1 = ptr.y;
                }
                s.goal.0 = s.goal.0.clamp(half.0, (w - half.0).max(half.0));
                s.goal.1 = s.goal.1.clamp(half.1, (h - half.1).max(half.1));
            }
        }

        let (k, c, m) = (100. / p.smooth, 21., p.smooth);
        s.zoom.step(target_zoom, k, c, m, dt);
        s.fx.step(s.goal.0, k, c, m, dt);
        s.fy.step(s.goal.1, k, c, m, dt);

        let zoom = s.zoom.x.max(1.);
        let half_view = (w / (2. * zoom), h / (2. * zoom));
        let focus = Point::from((
            s.fx.x.clamp(half_view.0, (w - half_view.0).max(half_view.0)),
            s.fy.x.clamp(half_view.1, (h - half_view.1).max(half_view.1)),
        ));

        let mut smear = (0., 0.);
        let mut radial = 0.;
        if let (Some((px, py, pz)), true) = (s.prev, dt > 0.) {
            let per60 = 1. / (60. * dt);
            let shutter = SHUTTER * p.blur * per60;
            let (mut sx, mut sy) = ((focus.x - px) * shutter, (focus.y - py) * shutter);
            let on_screen = sx.hypot(sy) * zoom;
            if on_screen > MAX_SMEAR {
                let k = MAX_SMEAR / on_screen;
                sx *= k;
                sy *= k;
            }
            smear = (sx, sy);
            radial = ((zoom - pz) / zoom * shutter).clamp(-0.12, 0.12);
        }
        s.prev = Some((focus.x, focus.y, zoom));

        let frame = Frame {
            zoom,
            focus,
            half: (w / 2., h / 2.),
            smear,
            radial,
        };
        s.frame = Some((output.to_owned(), frame));
        Some(frame)
    })
}

pub fn current(output: &str) -> Option<Frame> {
    STATE.with_borrow(|s| match &s.frame {
        Some((o, f)) if o == output && s.output.as_deref() == Some(output) => Some(*f),
        _ => None,
    })
}

pub fn animating() -> bool {
    STATE.with_borrow(|s| {
        if s.output.is_none() {
            return s.on;
        }
        let tz = if s.on { s.active_zoom } else { 1. };
        !s.zoom.settled(tz, 0.0005)
            || !s.fx.settled(s.goal.0, 0.05)
            || !s.fy.settled(s.goal.1, 0.05)
            || s.frame.as_ref().is_some_and(|(_, f)| {
                f.smear.0.hypot(f.smear.1) > 0.05 || f.radial.abs() > 0.0005
            })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spring_lands_without_wobble() {
        let mut sp = Spring { x: 1., v: 0. };
        let mut over = false;
        for _ in 0..240 {
            sp.step(1.8, 100., 21., 1., 1. / 60.);
            over |= sp.x > 1.81;
        }
        assert!(!over);
        assert!(sp.settled(1.8, 0.001));
    }

    #[test]
    fn step_zoom_activates_and_exits() {
        set(Params::default());
        assert_eq!(target(), (false, 1.));
        step_zoom(1.3);
        assert_eq!(target(), (true, 1.3));
        step_zoom(1.3);
        step_zoom(0.5);
        step_zoom(0.5);
        assert_eq!(target(), (false, 1.));
    }
}
