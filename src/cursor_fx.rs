//! Living pointer effects: spring tilt into motion, click dip, ripple ring, shape-change pop,
//! and dynamic drop shadow.
//!
//! The hotspot tip is never smoothed or delayed, so pointer accuracy stays 1:1 with raw input.
//! Uses bilinear supersampling by default so modern vector themes (like Bibata) rotate and scale
//! smoothly without jagged edges; set `pixelated` for pixel-art cursor themes.

use std::cell::RefCell;
use std::collections::HashMap;
use std::f64::consts::PI;
use std::time::Duration;

use smithay::backend::allocator::Fourcc;
use smithay::backend::renderer::element::memory::MemoryRenderBuffer;
use smithay::backend::renderer::utils::{CommitCounter, RendererSurfaceStateUserData};
use smithay::input::pointer::CursorIcon;
use smithay::reexports::wayland_server::backend::ObjectId;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::reexports::wayland_server::Resource as _;
use smithay::utils::{Logical, Point, Rectangle, Transform};
use smithay::wayland::compositor::with_states;

use crate::cursor::XCursor;

const SWAY_MAX_DEG: f64 = 8.;
const SWAY_SPEED_REF: f64 = 1400.;
const SWAY_VERTICAL_WEIGHT: f64 = 0.65;
const DIP: f64 = 0.14;
const BOUNCE_MS: f64 = 300.;
const POP: f64 = 0.10;
const POP_MS: f64 = 200.;
const RING_MS: f64 = 440.;
const RING_REACH: f64 = 1.25;
const RING_STEPS: u32 = 28;
const SHADOW_REST_PX: f64 = 1.5;
const SHADOW_LIFT_PX: f64 = 3.0;
const SHADOW_ALPHA: f64 = 0.35;
const LIFT_SPEED: f64 = 1800.;
const LIFT_GROW: f64 = 0.05;

#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub on: bool,
    pub size: f64,
    pub sway: f64,
    pub bounce: f64,
    pub shadow: f64,
    pub shadow_dist: f64,
    pub ripple_color: [f32; 3],
    pub ripple: f64,
    pub pop: f64,
    pub pixelated: bool,
    pub disable_in_fullscreen: bool,
}

impl Params {
    fn needs_continuous(&self) -> bool {
        self.on && (self.sway > 0. || self.shadow > 0. || (self.size - 1.).abs() > 1e-3)
    }
}

impl Default for Params {
    fn default() -> Self {
        Self {
            on: false,
            size: 1.,
            sway: 1.,
            bounce: 1.,
            shadow: 0.6,
            shadow_dist: 1.,
            ripple_color: [1.0, 1.0, 1.0],
            ripple: 1.,
            pop: 1.,
            pixelated: false,
            disable_in_fullscreen: true,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Spring {
    x: f64,
    v: f64,
}

impl Spring {
    fn step(&mut self, target: f64, k: f64, c: f64, mut dt: f64) {
        while dt > 0. {
            let h = dt.min(0.002);
            let a = -k * (self.x - target) - c * self.v;
            self.v += a * h;
            self.x += self.v * h;
            dt -= h;
        }
    }

    fn settled(&self, target: f64) -> bool {
        (self.x - target).abs() < 0.002 && self.v.abs() < 0.02
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Shape {
    Named(CursorIcon),
    Surface(u64),
}

#[derive(Default)]
struct State {
    suspended: bool,
    params: Params,
    last: Option<Duration>,
    pos: Point<f64, Logical>,
    vel: (f64, f64),
    tilt: Spring,
    lift: Spring,
    press_at: Option<Duration>,
    pop_at: Option<Duration>,
    shape: Option<Shape>,
    last_surface: Option<(ObjectId, CommitCounter)>,
    pending_click: bool,
    ripples: Vec<(Point<f64, Logical>, Duration)>,
    fx: Option<Fx>,
}

impl State {
    fn is_animating(&self, now: Duration) -> bool {
        if !self.params.on {
            return false;
        }
        let p = self.params;
        let motion = p.sway > 0. || p.shadow > 0.;
        let busy = |at: Option<Duration>, ms: f64| {
            at.is_some_and(|at| now < at + Duration::from_millis(ms as u64))
        };
        (motion
            && (!self.tilt.settled(0.)
                || !self.lift.settled(0.)
                || self.vel.0.hypot(self.vel.1) > 2.))
            || (p.ripple > 0.
                && (self.pending_click
                    || self
                        .ripples
                        .iter()
                        .any(|(_, at)| busy(Some(*at), RING_MS))))
            || (p.bounce > 0. && busy(self.press_at, BOUNCE_MS))
            || (p.pop > 0. && busy(self.pop_at, POP_MS))
    }

    fn is_active(&self, now: Duration) -> bool {
        self.params.needs_continuous() || self.is_animating(now)
    }

    fn set_shape(&mut self, now: Duration, shape: Shape) -> bool {
        let changed = self.shape.is_some_and(|prev| prev != shape);
        self.shape = Some(shape);
        if changed && self.params.on && !self.suspended && self.params.pop > 0. {
            self.pop_at = Some(now);
            self.fx = None;
            return true;
        }
        false
    }
}

#[derive(Clone, Debug)]
pub struct Fx {
    pub size: f64,
    pub angle_deg: f64,
    pub scale: f64,
    pub shadow: (f64, f64, f32),
    pub shadow_on: bool,
    pub pixelated: bool,
    pub ripple_color: [u8; 3],
    pub ripple_scale: f64,
    pub ripples: Vec<(Point<f64, Logical>, f64)>,
}

thread_local! {
    static STATE: RefCell<State> = RefCell::new(State::default());
    static CACHE: RefCell<Cache> = RefCell::new(Cache::default());
}

fn finite(x: f64, or: f64) -> f64 {
    if x.is_finite() {
        x
    } else {
        or
    }
}

pub fn set(params: Params) {
    let size = finite(params.size, 1.);
    let size = if params.pixelated {
        size.round().clamp(1., 4.)
    } else {
        size.clamp(0.5, 4.)
    };
    let p = Params {
        on: params.on,
        size,
        sway: finite(params.sway, 1.).clamp(0., 3.),
        bounce: finite(params.bounce, 1.).clamp(0., 3.),
        shadow: finite(params.shadow, 0.6).clamp(0., 3.),
        shadow_dist: finite(params.shadow_dist, 1.).clamp(0., 3.),
        ripple_color: [
            params.ripple_color[0].clamp(0., 1.),
            params.ripple_color[1].clamp(0., 1.),
            params.ripple_color[2].clamp(0., 1.),
        ],
        ripple: finite(params.ripple, 1.).clamp(0., 3.),
        pop: finite(params.pop, 1.).clamp(0., 3.),
        pixelated: params.pixelated,
        disable_in_fullscreen: params.disable_in_fullscreen,
    };
    STATE.with_borrow_mut(|s| {
        *s = State { params: p, ..Default::default() };
    });
    clear_cache();
}

pub fn is_on() -> bool {
    STATE.with_borrow(|s| s.params.on)
}

pub fn active(now: Duration) -> bool {
    STATE.with_borrow(|s| s.is_active(now))
}

pub fn disable_in_fullscreen() -> bool {
    STATE.with_borrow(|s| s.params.disable_in_fullscreen)
}

pub fn prune(now: Duration) {
    STATE.with_borrow_mut(|s| {
        if !s.ripples.is_empty() {
            let ring = Duration::from_millis(RING_MS as u64);
            s.ripples.retain(|(_, at)| now < *at + ring);
        }
    });
}

pub fn named_shape(now: Duration, icon: CursorIcon) -> bool {
    STATE.with_borrow_mut(|s| {
        s.last_surface = None;
        if !s.params.on || s.suspended || s.params.pop <= 0. {
            return false;
        }
        s.set_shape(now, Shape::Named(icon))
    })
}

pub fn note_surface(now: Duration, surface: &WlSurface) -> bool {
    let should_hash = STATE.with_borrow_mut(|s| {
        if !s.params.on || s.suspended || s.params.pop <= 0. {
            return false;
        }
        let commit = with_states(surface, |states| {
            states
                .data_map
                .get::<RendererSurfaceStateUserData>()
                .map(|d| d.lock().unwrap().current_commit())
        });
        let id_commit = commit.map(|c| (surface.id(), c));
        if s.last_surface == id_commit {
            return false;
        }
        s.last_surface = id_commit;
        s.last_surface.is_some()
    });
    if !should_hash {
        return false;
    }
    surface_pixels(surface).is_some_and(|raw| surface_shape(now, raw.key))
}

/// Reset the shared animation only when no output can display the living pointer.
pub fn suspend(suspended: bool) {
    STATE.with_borrow_mut(|s| {
        if suspended && !s.suspended {
            *s = State { params: s.params, ..Default::default() };
        }
        s.suspended = suspended;
    });
}

/// Conservative bounds for all spring angles, including cursor scaling, the shadow offset,
/// and the full lifetime of each independently anchored ring. Coordinates are output-local.
#[allow(clippy::too_many_arguments)]
pub fn footprint(
    now: Duration,
    output: Rectangle<f64, Logical>,
    cursor: Rectangle<f64, Logical>, // relative to the hotspot
    pos: Point<f64, Logical>,
    to_screen: impl Fn(Point<f64, Logical>) -> Point<f64, Logical>,
    grow: f64,
    zoom: f64,
    living: bool,
    padding: f64,
) -> (bool, bool) {
    STATE.with_borrow(|s| {
        let p = s.params;
        let size = p.size * grow;
        let max_scale = (1. + POP * p.pop) * (1. + LIFT_GROW) * size + 1. / 64.;
        let radius = |at, r| {
            let at = to_screen(at);
            output.overlaps(Rectangle::new(at - Point::from((r, r)), (2. * r, 2. * r).into()))
        };
        let far_x = cursor.loc.x.abs().max((cursor.loc.x + cursor.size.w).abs());
        let far_y = cursor.loc.y.abs().max((cursor.loc.y + cursor.size.h).abs());
        let mut extent = far_x.max(far_y) * zoom * grow;
        if living {
            let shadow = if p.shadow > 0. { (SHADOW_LIFT_PX * p.shadow_dist).ceil() * size } else { 0. };
            extent = extent.max(far_x.hypot(far_y) * max_scale + shadow);
        }
        let cursor_hit = radius(pos, extent + padding);
        let ring = Duration::from_millis(RING_MS as u64);
        let ring_radius = (cursor.size.h * max_scale).max(24. * size) * p.ripple * RING_REACH + 4. + padding;
        let ripple_hit = living && p.ripple > 0.
            && ((s.pending_click && radius(pos, ring_radius))
                || s.ripples.iter().any(|(at, t0)| now < *t0 + ring && radius(*at, ring_radius)));
        (cursor_hit, ripple_hit)
    })
}

pub fn button(pressed: bool, now: Duration) -> bool {
    STATE.with_borrow_mut(|s| {
        if !s.params.on || s.suspended || !pressed {
            return false;
        }
        let mut triggered = false;
        if s.params.bounce > 0. {
            s.press_at = Some(now);
            triggered = true;
        }
        if s.params.ripple > 0. {
            s.pending_click = true;
            triggered = true;
        }
        if triggered {
            s.fx = None;
        }
        triggered
    })
}

pub fn update(
    now: Duration,
    pos: Point<f64, Logical>,
    icon: Option<CursorIcon>,
    visible: bool,
    fullscreen_active: bool,
) -> Option<Fx> {
    STATE.with_borrow_mut(|s| {
        if !visible || s.suspended || !s.params.on || (fullscreen_active && s.params.disable_in_fullscreen) {
            return None;
        }
        if let Some(ic) = icon {
            s.last_surface = None;
            s.set_shape(now, Shape::Named(ic));
        }
        if !s.is_active(now) {
            let ring = Duration::from_millis(RING_MS as u64);
            s.ripples.retain(|(_, at)| now < *at + ring);
            s.fx = None;
            return None;
        }
        if let (Some(fx), Some(last)) = (&s.fx, s.last) {
            if now <= last {
                return Some(fx.clone());
            }
        }
        let p = s.params;

        let dt = match s.last {
            Some(last) if now > last => (now - last).as_secs_f64(),
            _ => 0.,
        };
        let dt = if dt > 0.1 { 0. } else { dt };

        if p.sway > 0. || p.shadow > 0. {
            if dt > 0. {
                let (dx, dy) = (pos.x - s.pos.x, pos.y - s.pos.y);
                if dx.hypot(dy) > 400. {
                    s.vel = (0., 0.);
                } else {
                    let raw = (dx / dt, dy / dt);
                    let a = 1. - (-dt / 0.03).exp();
                    s.vel = (s.vel.0 + (raw.0 - s.vel.0) * a, s.vel.1 + (raw.1 - s.vel.1) * a);
                }
            } else {
                s.vel = (0., 0.);
            }

            let (vx, vy) = s.vel;
            let speed = vx.hypot(vy);
            let tilt_target = if speed > 1. {
                let bias = ((vx + vy * SWAY_VERTICAL_WEIGHT) / speed).clamp(-1., 1.);
                bias * (speed / SWAY_SPEED_REF).clamp(0., 1.) * SWAY_MAX_DEG * p.sway
            } else {
                0.
            };
            s.tilt.step(tilt_target, 260., 14.5, dt);
            let lift_target = (speed / LIFT_SPEED).clamp(0., 1.) * p.shadow.min(1.);
            s.lift.step(lift_target, 120., 20., dt);
        } else {
            s.vel = (0., 0.);
            s.tilt = Spring::default();
            s.lift = Spring::default();
        }
        s.pos = pos;
        s.last = Some(now);

        if s.pending_click {
            s.pending_click = false;
            if p.ripple > 0. {
                s.ripples.push((pos, now));
            }
        }
        let ring = Duration::from_millis(RING_MS as u64);
        s.ripples.retain(|(_, at)| now < *at + ring);

        let progress = |at: Option<Duration>, ms: f64| -> Option<f64> {
            let t = now.checked_sub(at?)?.as_secs_f64() * 1000. / ms;
            (t < 1.).then_some(t)
        };
        let dip = progress(s.press_at, BOUNCE_MS)
            .map_or(0., |t| (t * PI).sin() * DIP * p.bounce.min(2.));
        let pop = progress(s.pop_at, POP_MS).map_or(0., |t| (t * PI).sin() * POP * p.pop);
        let lift = s.lift.x.clamp(0., 1.);

        let scale = ((1. - dip) * (1. + pop) * (1. + LIFT_GROW * lift)).max(0.6);

        let pressed = (dip / DIP.max(1e-6)).clamp(0., 1.);
        let mut dist = (SHADOW_REST_PX + (SHADOW_LIFT_PX - SHADOW_REST_PX) * lift)
            * (1. - pressed)
            * p.shadow_dist;
        if p.pixelated {
            dist = dist.round();
        }
        let sa = (SHADOW_ALPHA * (1. - 0.12 * lift + 0.10 * pressed) * p.shadow).min(0.9);

        let fx = Fx {
            size: p.size,
            angle_deg: s.tilt.x,
            scale,
            shadow: (dist, dist, sa as f32),
            shadow_on: p.shadow > 0.,
            pixelated: p.pixelated,
            ripple_color: [
                (p.ripple_color[0] * 255.).round() as u8,
                (p.ripple_color[1] * 255.).round() as u8,
                (p.ripple_color[2] * 255.).round() as u8,
            ],
            ripple_scale: p.ripple,
            ripples: s
                .ripples
                .iter()
                .map(|(at, t0)| {
                    let t = now.saturating_sub(*t0).as_secs_f64() * 1000. / RING_MS;
                    (*at, t.clamp(0., 1.))
                })
                .collect(),
        };
        s.fx = Some(fx.clone());
        Some(fx)
    })
}

pub fn animating(now: Duration) -> bool {
    STATE.with_borrow(|s| s.is_animating(now))
}

#[derive(Clone)]
pub struct Frame {
    pub buf: MemoryRenderBuffer,
    pub hot: Point<f64, Logical>,
    pub shadow: MemoryRenderBuffer,
    pub height: f64,
}

#[derive(Default)]
struct Cache {
    frames: HashMap<(usize, CursorIcon, i32, usize, u32, u32, i32, i32, bool), Frame>,
    rings: HashMap<(i32, i32, u32, [u8; 3]), (MemoryRenderBuffer, f64)>,
}

pub fn clear_cache() {
    CACHE.with_borrow_mut(|c| {
        c.frames.clear();
        c.rings.clear();
    });
}

pub fn frame(
    icon: CursorIcon,
    scale: i32,
    cursor: &XCursor,
    idx: usize,
    target_size: (usize, usize),
    fx: &Fx,
) -> Frame {
    let a_step = (fx.angle_deg * 2.).round() as i32;
    let k_step = (fx.scale * fx.size * 64.).round().max(16.) as i32;
    let key = (
        cursor as *const XCursor as usize,
        icon,
        scale,
        idx,
        target_size.0 as u32,
        target_size.1 as u32,
        a_step,
        k_step,
        fx.pixelated,
    );
    CACHE.with_borrow_mut(|c| {
        if c.frames.len() > 900 {
            c.frames.clear();
        }
        c.frames
            .entry(key)
            .or_insert_with(|| {
                let img = &cursor.frames()[idx];
                let w = img.width.max(1) as usize;
                let h = img.height.max(1) as usize;
                let src_scale = target_size.0.max(1) as f64 / w as f64;
                build_frame(
                    &img.pixels_rgba,
                    w,
                    h,
                    (f64::from(img.xhot), f64::from(img.yhot)),
                    f64::from(a_step) / 2.,
                    src_scale * (f64::from(k_step) / 64.),
                    scale,
                    fx.pixelated,
                )
            })
            .clone()
    })
}

pub struct RawCursor {
    pub key: u64,
    pub px: Vec<u8>,
    pub w: usize,
    pub h: usize,
    pub scale: i32,
}

pub fn surface_pixels(surface: &WlSurface) -> Option<RawCursor> {
    use std::hash::{Hash, Hasher};

    use smithay::backend::renderer::utils::RendererSurfaceStateUserData;
    use smithay::reexports::wayland_server::protocol::wl_shm;
    use smithay::wayland::compositor::{get_children, with_states};
    use smithay::wayland::shm::with_buffer_contents;

    if !get_children(surface).is_empty() {
        return None;
    }
    with_states(surface, |states| {
        let data = states.data_map.get::<RendererSurfaceStateUserData>()?;
        let data = data.lock().ok()?;
        if data.buffer_transform() != Transform::Normal {
            return None;
        }
        let scale = data.buffer_scale().max(1);
        if data.surface_size() != data.buffer_size() {
            return None;
        }
        let buffer = data.buffer()?;
        with_buffer_contents(buffer, |ptr, len, d| {
            let opaque = match d.format {
                wl_shm::Format::Argb8888 => false,
                wl_shm::Format::Xrgb8888 => true,
                _ => return None,
            };
            let (w, h, stride) = (d.width as usize, d.height as usize, d.stride as usize);
            if w == 0 || h == 0 || w > 512 || h > 512 || stride < w * 4 {
                return None;
            }
            let off = d.offset as usize;
            if off + stride * (h - 1) + w * 4 > len {
                return None;
            }
            // SAFETY: range verified against `len` directly above.
            let pool = unsafe { std::slice::from_raw_parts(ptr, len) };
            let mut px = Vec::with_capacity(w * h * 4);
            for y in 0..h {
                let row = off + y * stride;
                px.extend_from_slice(&pool[row..row + w * 4]);
            }
            if opaque {
                for a in px.iter_mut().skip(3).step_by(4) {
                    *a = 255;
                }
            }
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            (w, h, scale).hash(&mut hasher);
            px.hash(&mut hasher);
            Some(RawCursor {
                key: hasher.finish(),
                px,
                w,
                h,
                scale,
            })
        })
        .ok()
        .flatten()
    })
}

pub fn surface_shape(now: Duration, key: u64) -> bool {
    STATE.with_borrow_mut(|s| s.set_shape(now, Shape::Surface(key)))
}

pub fn frame_raw(raw: &RawCursor, hot: Point<i32, Logical>, fx: &Fx) -> Frame {
    let a_step = (fx.angle_deg * 2.).round() as i32;
    let k_step = (fx.scale * fx.size * 64.).round().max(16.) as i32;
    let key = (
        (raw.key as usize) | (1 << (usize::BITS - 1)),
        CursorIcon::Default,
        raw.scale,
        0,
        raw.w as u32,
        raw.h as u32,
        a_step,
        k_step,
        fx.pixelated,
    );
    CACHE.with_borrow_mut(|c| {
        if c.frames.len() > 900 {
            c.frames.clear();
        }
        c.frames
            .entry(key)
            .or_insert_with(|| {
                let s = f64::from(raw.scale);
                build_frame(
                    &raw.px,
                    raw.w,
                    raw.h,
                    (f64::from(hot.x) * s, f64::from(hot.y) * s),
                    f64::from(a_step) / 2.,
                    f64::from(k_step) / 64.,
                    raw.scale,
                    fx.pixelated,
                )
            })
            .clone()
    })
}

#[inline]
fn sample_bilinear(src: &[u8], w: usize, h: usize, u: f64, v: f64) -> [f64; 4] {
    let fx = u - 0.5;
    let fy = v - 0.5;
    let x0 = fx.floor() as isize;
    let y0 = fy.floor() as isize;
    let tx = fx - x0 as f64;
    let ty = fy - y0 as f64;
    let mut out = [0.; 4];
    for (dy, wy) in [(0isize, 1. - ty), (1isize, ty)] {
        let sy = y0 + dy;
        if sy < 0 || sy >= h as isize {
            continue;
        }
        for (dx, wx) in [(0isize, 1. - tx), (1isize, tx)] {
            let sx = x0 + dx;
            if sx < 0 || sx >= w as isize {
                continue;
            }
            let weight = wx * wy;
            let idx = (sy as usize * w + sx as usize) * 4;
            for c in 0..4 {
                out[c] += f64::from(src[idx + c]) * weight;
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn build_frame(
    src: &[u8],
    w: usize,
    h: usize,
    hot: (f64, f64),
    angle_deg: f64,
    k: f64,
    scale: i32,
    pixelated: bool,
) -> Frame {
    let a = angle_deg.to_radians();
    let (sin, cos) = a.sin_cos();
    let fwd = |x: f64, y: f64| ((x * cos - y * sin) * k, (x * sin + y * cos) * k);
    let corners = [(0., 0.), (w as f64, 0.), (0., h as f64), (w as f64, h as f64)];
    let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    for (cx, cy) in corners {
        let (x, y) = fwd(cx - hot.0, cy - hot.1);
        x0 = x0.min(x);
        y0 = y0.min(y);
        x1 = x1.max(x);
        y1 = y1.max(y);
    }
    let ox = (-x0).ceil() as i64 + 1;
    let oy = (-y0).ceil() as i64 + 1;
    let nw = (x1.ceil() as i64 + ox + 1).max(1) as usize;
    let nh = (y1.ceil() as i64 + oy + 1).max(1) as usize;

    let mut px = vec![0u8; nw * nh * 4];
    if pixelated {
        const SS: usize = 4;
        for y in 0..nh {
            for x in 0..nw {
                let mut acc = [0u32; 4];
                for j in 0..SS {
                    for i in 0..SS {
                        let dx = x as f64 + (i as f64 + 0.5) / SS as f64 - ox as f64;
                        let dy = y as f64 + (j as f64 + 0.5) / SS as f64 - oy as f64;
                        let ux = (dx * cos + dy * sin) / k + hot.0;
                        let uy = (-dx * sin + dy * cos) / k + hot.1;
                        if ux < 0. || uy < 0. {
                            continue;
                        }
                        let (sx, sy) = (ux as usize, uy as usize);
                        if sx >= w || sy >= h {
                            continue;
                        }
                        let s = (sy * w + sx) * 4;
                        for c in 0..4 {
                            acc[c] += u32::from(src[s + c]);
                        }
                    }
                }
                let d = (y * nw + x) * 4;
                for c in 0..4 {
                    px[d + c] = (acc[c] / (SS * SS) as u32) as u8;
                }
            }
        }
    } else {
        // Adaptive supersampled bilinear (2x2..4x4) for crisp hi-res downscaling and rotation.
        let ss = (1. / k).ceil().clamp(2., 4.) as usize;
        let inv_ss2 = 1. / (ss * ss) as f64;
        for y in 0..nh {
            for x in 0..nw {
                let mut acc = [0.0f64; 4];
                for j in 0..ss {
                    for i in 0..ss {
                        let dx = x as f64 + (i as f64 + 0.5) / ss as f64 - ox as f64;
                        let dy = y as f64 + (j as f64 + 0.5) / ss as f64 - oy as f64;
                        let ux = (dx * cos + dy * sin) / k + hot.0;
                        let uy = (-dx * sin + dy * cos) / k + hot.1;
                        if ux < -1. || uy < -1. || ux > w as f64 + 1. || uy > h as f64 + 1. {
                            continue;
                        }
                        let s = sample_bilinear(src, w, h, ux, uy);
                        for c in 0..4 {
                            acc[c] += s[c];
                        }
                    }
                }
                let a = (acc[3] * inv_ss2).clamp(0., 255.);
                let d = (y * nw + x) * 4;
                px[d] = (acc[0] * inv_ss2).clamp(0., a).round() as u8;
                px[d + 1] = (acc[1] * inv_ss2).clamp(0., a).round() as u8;
                px[d + 2] = (acc[2] * inv_ss2).clamp(0., a).round() as u8;
                px[d + 3] = a.round() as u8;
            }
        }
    }

    let height_px = h as f64 * k;
    let mut spx = vec![0u8; nw * nh * 4];
    for i in 0..nw * nh {
        let a = px[i * 4 + 3];
        spx[i * 4..i * 4 + 3].fill(0);
        spx[i * 4 + 3] = a;
    }

    let s = f64::from(scale);
    let buf = MemoryRenderBuffer::from_slice(
        &px,
        Fourcc::Argb8888,
        (nw as i32, nh as i32),
        scale,
        Transform::Normal,
        None,
    );
    let shadow = MemoryRenderBuffer::from_slice(
        &spx,
        Fourcc::Argb8888,
        (nw as i32, nh as i32),
        scale,
        Transform::Normal,
        None,
    );
    Frame {
        buf,
        hot: Point::from((ox as f64 / s, oy as f64 / s)),
        shadow,
        height: height_px / s,
    }
}

pub fn ring(
    scale: i32,
    height: f64,
    t: f64,
    rgb: [u8; 3],
) -> (MemoryRenderBuffer, f64, f32) {
    let step = ((t * f64::from(RING_STEPS)).round() as u32).min(RING_STEPS);
    let hkey = (height * 4.).round() as i32;
    let (buf, centre) = CACHE.with_borrow_mut(|c| {
        if c.rings.len() > 400 {
            c.rings.clear();
        }
        c.rings
            .entry((scale, hkey, step, rgb))
            .or_insert_with(|| {
                build_ring(
                    scale,
                    height,
                    f64::from(step) / f64::from(RING_STEPS),
                    rgb,
                )
            })
            .clone()
    });
    let rem = 1. - t;
    let alpha = (rem * rem * rem * 0.72).clamp(0., 1.) as f32;
    (buf, centre, alpha)
}

fn build_ring(scale: i32, height: f64, t: f64, rgb: [u8; 3]) -> (MemoryRenderBuffer, f64) {
    let s = f64::from(scale);
    let max_r = height * RING_REACH * s;
    let rem = 1. - t;
    let radius = ((1. - rem * rem * rem) * max_r).max(0.5 * s);
    let stroke = (2.0 * rem.powf(1.5)).max(1.) * s;
    let half = (max_r + stroke * 2. + 2.).ceil() as usize;
    let n = half * 2;
    let mut px = vec![0u8; n * n * 4];
    let c = half as f64;
    // Argb8888 on little-endian is premultiplied [B, G, R, A].
    let (r, g, b) = (f64::from(rgb[0]), f64::from(rgb[1]), f64::from(rgb[2]));
    for y in 0..n {
        for x in 0..n {
            let d = ((x as f64 + 0.5 - c).powi(2) + (y as f64 + 0.5 - c).powi(2)).sqrt();
            let ring = (stroke / 2. - (d - radius).abs() + 0.5).clamp(0., 1.);
            let fill = if d < radius { 0.08 * rem } else { 0. };
            let a = ring.max(fill);
            if a <= 0. {
                continue;
            }
            let i = (y * n + x) * 4;
            px[i] = (a * b).round() as u8;
            px[i + 1] = (a * g).round() as u8;
            px[i + 2] = (a * r).round() as u8;
            px[i + 3] = (a * 255.).round() as u8;
        }
    }
    let buf = MemoryRenderBuffer::from_slice(
        &px,
        Fourcc::Argb8888,
        (n as i32, n as i32),
        scale,
        Transform::Normal,
        None,
    );
    (buf, c / s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spring_swings_and_settles() {
        let mut sp = Spring::default();
        sp.x = 10.;
        let mut crossed = false;
        for _ in 0..200 {
            sp.step(0., 260., 14.5, 1. / 60.);
            crossed |= sp.x < 0.;
        }
        assert!(crossed);
        assert!(sp.settled(0.));
    }

    #[test]
    fn turned_frame_keeps_the_tip() {
        let src = vec![255u8; 4 * 4 * 4];
        let f = build_frame(&src, 4, 4, (0., 0.), 0., 2., 1, false);
        assert_eq!(f.hot, Point::from((1., 1.)));
    }

    #[test]
    fn hybrid_mode_activates_only_during_event_animations() {
        let hybrid = Params {
            on: true,
            size: 1.,
            sway: 0.,
            shadow: 0.,
            bounce: 1.,
            ripple: 1.,
            pop: 1.,
            ..Default::default()
        };
        set(hybrid);

        let t0 = Duration::from_secs(10);
        assert!(!active(t0));
        assert!(!animating(t0));
        assert!(update(t0, (100., 100.).into(), Some(CursorIcon::Default), true, false).is_none());

        // Fast movement without sway/shadow never activates software cursor.
        let t1 = t0 + Duration::from_millis(8);
        assert!(update(t1, (250., 140.).into(), Some(CursorIcon::Default), true, false).is_none());
        assert!(!active(t1));
        assert!(!animating(t1));

        // Click activates bounce + ripple and clears cleanly once finished even if moving.
        assert!(button(true, t1));
        assert!(active(t1));
        assert!(animating(t1));
        let t2 = t1 + Duration::from_millis(20);
        let fx = update(t2, (260., 140.).into(), Some(CursorIcon::Default), true, false).unwrap();
        assert_eq!(fx.ripples.len(), 1);
        assert!(fx.scale < 1.0);

        // Moving during the ripple must not keep `animating` alive via velocity after RING_MS.
        let t3 = t2 + Duration::from_millis(200);
        assert!(update(t3, (340., 190.).into(), Some(CursorIcon::Default), true, false).is_some());
        let t_done = t2 + Duration::from_millis(RING_MS as u64);
        assert!(!animating(t_done));
        assert!(!active(t_done));
        assert!(update(t_done, (360., 200.).into(), Some(CursorIcon::Default), true, false).is_none());

        // Shape change triggers pop, then returns to inactive.
        let t4 = t_done + Duration::from_millis(50);
        assert!(named_shape(t4, CursorIcon::Pointer));
        assert!(active(t4));
        let fx_pop = update(
            t4 + Duration::from_millis(50),
            (360., 200.).into(),
            Some(CursorIcon::Pointer),
            true,
            false,
        )
        .unwrap();
        assert!(fx_pop.scale > 1.0);
        let t_pop_done = t4 + Duration::from_millis(POP_MS as u64);
        assert!(!active(t_pop_done));
        assert!(update(t_pop_done, (360., 200.).into(), Some(CursorIcon::Pointer), true, false).is_none());
    }

    #[test]
    fn hybrid_zero_event_effects_never_activate() {
        set(Params {
            on: true,
            size: 1.,
            sway: 0.,
            shadow: 0.,
            bounce: 0.,
            ripple: 0.,
            pop: 0.,
            ..Default::default()
        });
        let t0 = Duration::from_secs(5);
        assert!(!active(t0));
        assert!(!button(true, t0));
        assert!(!named_shape(t0, CursorIcon::Default));
        assert!(!named_shape(t0 + Duration::from_millis(10), CursorIcon::Pointer));
        assert!(!active(t0 + Duration::from_millis(10)));
    }

    #[test]
    fn continuous_modes_stay_active_at_rest() {
        let t0 = Duration::from_secs(1);
        for params in [
            Params { on: true, sway: 0.5, shadow: 0., size: 1., ..Default::default() },
            Params { on: true, sway: 0., shadow: 0.3, size: 1., ..Default::default() },
            Params { on: true, sway: 0., shadow: 0., size: 1.25, ..Default::default() },
        ] {
            set(params);
            assert!(active(t0));
        }
    }
}
