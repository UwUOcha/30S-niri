//! Floating window throw physics: inertia glide, edge bounce, squash, and drag wobble.
//!
//! Only floating windows are affected; tiled windows behave identically to upstream.
//! Disabled when all parameters are 0 (zero overhead).

use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

use smithay::utils::{Logical, Point, Rectangle, Size};

static STRENGTH: AtomicU32 = AtomicU32::new(0);
static BOUNCE: AtomicU32 = AtomicU32::new(0);
static SQUASH: AtomicU32 = AtomicU32::new(0);
static WOBBLE: AtomicU32 = AtomicU32::new(0);

fn load(v: &AtomicU32) -> f64 {
    f64::from(f32::from_bits(v.load(Ordering::Relaxed)))
}

fn store(v: &AtomicU32, x: f64, max: f64) {
    let x = if x.is_finite() { x.clamp(0., max) } else { 0. };
    v.store((x as f32).to_bits(), Ordering::Relaxed);
}

pub fn strength() -> f64 {
    load(&STRENGTH)
}

pub fn bounce() -> f64 {
    load(&BOUNCE)
}

pub fn squash() -> f64 {
    load(&SQUASH)
}

pub fn wobble() -> f64 {
    load(&WOBBLE)
}

pub fn set(strength: f64, bounce: f64, squash: f64, wobble: f64) {
    store(&STRENGTH, strength, 3.);
    store(&BOUNCE, bounce, 0.95);
    store(&SQUASH, squash, 2.);
    store(&WOBBLE, wobble, 2.);
}

const MIN_THROW_SPEED: f64 = 300.;
const STOP_SPEED: f64 = 20.;
const STALE: Duration = Duration::from_millis(60);

#[derive(Debug, Clone, Copy, Default)]
pub struct Velocity {
    vel: Point<f64, Logical>,
    last: Option<(Duration, Point<f64, Logical>)>,
}

impl Velocity {
    pub fn add(&mut self, now: Duration, pos: Point<f64, Logical>) {
        if let Some((t, p)) = self.last {
            let dt = now.saturating_sub(t).as_secs_f64();
            if dt <= 0. {
                return;
            }
            if dt > STALE.as_secs_f64() {
                self.vel = Point::default();
            } else {
                let a = 1. - (-dt / 0.03).exp();
                let v = (pos - p).downscale(dt);
                self.vel = self.vel + (v - self.vel).upscale(a);
            }
        }
        self.last = Some((now, pos));
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }

    pub fn throw(&self, now: Duration) -> Option<Point<f64, Logical>> {
        let s = strength();
        let (t, _) = self.last?;
        if s <= 0. || now.saturating_sub(t) > STALE {
            return None;
        }
        let v = self.vel.upscale(s);
        (len(v) >= MIN_THROW_SPEED).then_some(v)
    }
}

fn len(p: Point<f64, Logical>) -> f64 {
    p.x.hypot(p.y)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Throw {
    vel: Point<f64, Logical>,
    last: Duration,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hit {
    pub horizontal: bool,
    pub side: f64,
    pub speed: f64,
}

impl Throw {
    pub fn new(vel: Point<f64, Logical>, now: Duration) -> Self {
        Self { vel, last: now }
    }

    pub fn step(
        &mut self,
        now: Duration,
        mut pos: Point<f64, Logical>,
        size: Size<f64, Logical>,
        area: Rectangle<f64, Logical>,
    ) -> (Point<f64, Logical>, Vec<Hit>, bool) {
        let dt = now.saturating_sub(self.last).as_secs_f64().min(0.05);
        self.last = now;

        let friction = 5. / strength().max(0.2);
        self.vel = self.vel.upscale((-friction * dt).exp());
        pos += self.vel.upscale(dt);

        let bounce = bounce();
        let mut hits = vec![];
        let mut axis = |p: &mut f64, v: &mut f64, lo: f64, hi: f64, horizontal: bool| {
            if hi < lo {
                *v = 0.;
                return;
            }
            let side = if *p < lo {
                *p = lo;
                -1.
            } else if *p > hi {
                *p = hi;
                1.
            } else {
                return;
            };
            if *v * side > 0. {
                hits.push(Hit {
                    horizontal,
                    side,
                    speed: v.abs(),
                });
                *v = -*v * bounce;
            }
        };
        let max = area.loc + Point::from((area.size.w - size.w, area.size.h - size.h));
        axis(&mut pos.x, &mut self.vel.x, area.loc.x, max.x, true);
        axis(&mut pos.y, &mut self.vel.y, area.loc.y, max.y, false);

        (pos, hits, len(self.vel) >= STOP_SPEED)
    }
}

const MAX_LAG: f64 = 48.;

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Wobble {
    pub offset: Point<f64, Logical>,
    vel: Point<f64, Logical>,
    last: Option<Duration>,
}

impl Wobble {
    pub fn pull(&mut self, delta: Point<f64, Logical>) {
        let max = MAX_LAG * wobble();
        let o = self.offset - delta;
        let l = len(o);
        self.offset = if l > max && l > 0. {
            o.upscale(max / l)
        } else {
            o
        };
    }

    pub fn step(&mut self, now: Duration) -> bool {
        let dt = self
            .last
            .map_or(0., |t| now.saturating_sub(t).as_secs_f64().min(0.05));
        self.last = Some(now);

        const K: f64 = 170.;
        const C: f64 = 9.;
        let steps = (dt / 0.004).ceil().max(1.) as usize;
        let h = dt / steps as f64;
        for _ in 0..steps {
            let acc = self.offset.upscale(-K) - self.vel.upscale(C);
            self.vel += acc.upscale(h);
            self.offset += self.vel.upscale(h);
        }

        len(self.offset) >= 0.3 || len(self.vel) >= 5.
    }

    pub fn stretch(&self, size: Size<f64, Logical>) -> (f64, f64) {
        let w = wobble();
        let sx = (self.offset.x.abs() / size.w.max(1.)).min(0.15) * w;
        let sy = (self.offset.y.abs() / size.h.max(1.)).min(0.15) * w;
        (1. + sx - sy * 0.5, 1. + sy - sx * 0.5)
    }
}

pub fn squash_scale(hit: &Hit, v: f64) -> (f64, f64) {
    let amount = squash() * (hit.speed / 3000.).clamp(0.05, 0.2);
    let along = 1. - amount * v;
    let across = 1. + amount * v * 0.5;
    if hit.horizontal {
        (along, across)
    } else {
        (across, along)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn throw_bounces_and_stops() {
        set(1., 0.5, 1., 1.);
        let area = Rectangle::new(Point::from((0., 0.)), Size::from((1000., 800.)));
        let size = Size::from((200., 100.));
        let mut throw = Throw::new(Point::from((4000., 0.)), Duration::ZERO);
        let mut pos = Point::from((700., 100.));
        let mut hits = 0;
        let mut t = Duration::ZERO;
        loop {
            t += Duration::from_millis(16);
            let (p, h, flying) = throw.step(t, pos, size, area);
            pos = p;
            hits += h.len();
            assert!(pos.x >= 0. && pos.x <= 800.);
            if !flying {
                break;
            }
            assert!(t < Duration::from_secs(10));
        }
        assert_eq!(hits, 1);
        assert!(pos.x < 800.);
        set(0., 0., 0., 0.);
    }
}
