use std::num::NonZeroU64;
use std::time::Duration;

use crate::utils::get_monotonic_time;

/// Number of recent frame render durations kept for the sliding-window maximum estimate.
const RENDER_TIME_HISTORY: usize = 16;

/// Minimum adaptive safety margin (covers OS timer wakeup jitter + KMS vblank latch overhead).
const MIN_SAFETY_MARGIN: Duration = Duration::from_micros(500);

/// Upper cap for the initial safety margin before adaptation.
const MAX_INITIAL_SAFETY_MARGIN: Duration = Duration::from_micros(1_500);

/// Do not arm a render timer for delays shorter than this; render immediately to avoid
/// timer wakeup overhead for negligible latency savings.
const MIN_RENDER_TIMER_DELAY: Duration = Duration::from_micros(250);

/// Safety margin reduction step after a sustained streak of on-time delayed frames.
const MARGIN_DECAY_STEP: Duration = Duration::from_micros(100);

/// Extra buffer above the last missed margin where decay slows down to prevent sawtooth misses.
const MISS_FLOOR_HYSTERESIS: Duration = Duration::from_micros(300);

/// Initial number of immediate-render fallback frames after a missed vblank.
const INITIAL_FALLBACK_FRAMES: u32 = 8;

/// Maximum number of immediate-render fallback frames under repeated misses.
const MAX_FALLBACK_FRAMES: u32 = 240;

/// If no presentation has occurred for longer than this, treat the vblank phase as stale
/// and render the first wake-up frame immediately to re-anchor the clock.
const STALE_PHASE_THRESHOLD: Duration = Duration::from_secs(5);

/// Result of asking [`FrameClock`] when the next redraw should start.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RenderSchedule {
    /// Start rendering immediately (no deferral).
    Now,
    /// Defer rendering by `delay` so it finishes just before `target_presentation_time`.
    Delay {
        delay: Duration,
        target_presentation_time: Duration,
    },
}

#[derive(Debug)]
pub struct FrameClock {
    last_presentation_time: Option<Duration>,
    refresh_interval_ns: Option<NonZeroU64>,
    vrr: bool,

    /// Ring buffer of recent measured frame render durations (CPU + GPU wall time).
    render_times: [Duration; RENDER_TIME_HISTORY],
    render_times_len: usize,
    render_times_next: usize,

    /// Adaptive safety margin added on top of the predicted render duration.
    safety_margin: Duration,
    /// Safety margin that was active on the most recent miss, used to slow down decay
    /// near the hardware's real floor and avoid periodic sawtooth frame drops.
    last_miss_margin: Option<Duration>,
    /// Consecutive delayed frames that landed on time.
    on_time_streak: u32,
    /// Remaining frames to render immediately (current behavior) after a missed vblank.
    fallback_frames_remaining: u32,
    /// Next fallback duration (doubles on consecutive misses, resets after sustained stability).
    fallback_backoff: u32,
}

impl FrameClock {
    pub fn new(refresh_interval: Option<Duration>, vrr: bool) -> Self {
        let refresh_interval_ns = if let Some(interval) = &refresh_interval {
            assert_eq!(interval.as_secs(), 0);
            Some(NonZeroU64::new(interval.subsec_nanos().into()).unwrap())
        } else {
            None
        };

        let safety_margin = refresh_interval
            .map(initial_safety_margin)
            .unwrap_or(Duration::ZERO);

        Self {
            last_presentation_time: None,
            refresh_interval_ns,
            vrr,
            render_times: [Duration::ZERO; RENDER_TIME_HISTORY],
            render_times_len: 0,
            render_times_next: 0,
            safety_margin,
            last_miss_margin: None,
            on_time_streak: 0,
            fallback_frames_remaining: 0,
            fallback_backoff: INITIAL_FALLBACK_FRAMES,
        }
    }

    pub fn refresh_interval(&self) -> Option<Duration> {
        self.refresh_interval_ns
            .map(|r| Duration::from_nanos(r.get()))
    }

    pub fn set_vrr(&mut self, vrr: bool) {
        if self.vrr == vrr {
            return;
        }

        self.vrr = vrr;
        self.last_presentation_time = None;
        self.on_time_streak = 0;
        self.last_miss_margin = None;
    }

    pub fn vrr(&self) -> bool {
        self.vrr
    }

    /// Invalidates the cached vblank phase (e.g. on DPMS off or session resume) so the first
    /// wake-up frame renders immediately and re-anchors to the hardware vblank.
    pub fn invalidate_phase(&mut self) {
        self.last_presentation_time = None;
    }

    /// Records a measured frame render duration (CPU submission + GPU completion wall time).
    pub fn record_render_time(&mut self, duration: Duration) {
        self.render_times[self.render_times_next] = duration;
        self.render_times_next = (self.render_times_next + 1) % RENDER_TIME_HISTORY;
        if self.render_times_len < RENDER_TIME_HISTORY {
            self.render_times_len += 1;
        }

        trace!(
            sample = ?duration,
            predicted = ?self.predicted_render_time(),
            safety_margin = ?self.safety_margin,
            "recorded frame render time",
        );
    }

    /// Returns the worst-case (maximum) render duration over the recent sliding window,
    /// or `None` if no frame has been measured yet.
    pub fn predicted_render_time(&self) -> Option<Duration> {
        if self.render_times_len == 0 {
            return None;
        }

        self.render_times[..self.render_times_len]
            .iter()
            .copied()
            .max()
    }

    pub fn safety_margin(&self) -> Duration {
        self.safety_margin
    }

    pub fn in_fallback(&self) -> bool {
        self.fallback_frames_remaining > 0
    }

    /// Updates the clock on a real presentation event and adapts the safety margin / fallback
    /// state if this frame was scheduled with JIT deferral.
    pub fn presented(
        &mut self,
        presentation_time: Duration,
        scheduled_target: Option<Duration>,
        vrr_at_submit: bool,
        is_async: bool,
    ) {
        if presentation_time.is_zero() {
            // Not interested in these.
            return;
        }

        let had_phase = self.last_presentation_time.is_some();
        self.last_presentation_time = Some(presentation_time);

        if is_async {
            return;
        }

        let Some(refresh_interval) = self.refresh_interval() else {
            return;
        };

        if self.fallback_frames_remaining > 0 {
            self.fallback_frames_remaining -= 1;
        }

        let Some(scheduled) = scheduled_target else {
            return;
        };

        // Ignore miss evaluation if VRR mode toggled mid-flight or the phase was invalidated.
        if !had_phase || vrr_at_submit != self.vrr {
            return;
        }

        // Fixed-refresh misses jump by a full refresh interval, so half an interval cleanly
        // separates misses from minor clock jitter. Under VRR there is no discrete jump, so
        // any noticeable slip past the min-refresh floor counts as a miss.
        let miss_threshold = if self.vrr {
            (refresh_interval / 6).clamp(Duration::from_micros(400), Duration::from_millis(2))
        } else {
            refresh_interval / 2
        };

        if presentation_time > scheduled.saturating_add(miss_threshold) {
            let lateness = presentation_time - scheduled;
            self.last_miss_margin = Some(self.safety_margin);
            let step = miss_margin_step(refresh_interval);
            self.safety_margin = self
                .safety_margin
                .saturating_add(step)
                .min(refresh_interval);
            self.on_time_streak = 0;
            self.fallback_frames_remaining = self.fallback_backoff;
            self.fallback_backoff = self
                .fallback_backoff
                .saturating_mul(2)
                .min(MAX_FALLBACK_FRAMES);

            debug!(
                ?lateness,
                predicted = ?self.predicted_render_time(),
                safety_margin = ?self.safety_margin,
                fallback_frames = self.fallback_frames_remaining,
                vrr = self.vrr,
                "missed vblank deadline, widening safety margin and falling back",
            );
        } else {
            self.on_time_streak = self.on_time_streak.saturating_add(1);
            let near_miss_floor = self.last_miss_margin.is_some_and(|floor| {
                self.safety_margin <= floor.saturating_add(MISS_FLOOR_HYSTERESIS)
            });
            let threshold = decay_streak_threshold(refresh_interval, near_miss_floor);

            if self.on_time_streak >= threshold {
                self.on_time_streak = 0;
                self.fallback_backoff = INITIAL_FALLBACK_FRAMES;
                self.safety_margin = self
                    .safety_margin
                    .saturating_sub(MARGIN_DECAY_STEP)
                    .max(MIN_SAFETY_MARGIN);

                // If we tightened cleanly below the previous miss margin, that miss was transient.
                if self
                    .last_miss_margin
                    .is_some_and(|floor| self.safety_margin < floor)
                {
                    self.last_miss_margin = None;
                }

                trace!(
                    safety_margin = ?self.safety_margin,
                    "on-time streak reached, tightening safety margin",
                );
            }
        }
    }

    pub fn next_presentation_time(&self) -> Duration {
        self.next_presentation_time_at(get_monotonic_time())
    }

    fn next_presentation_time_at(&self, mut now: Duration) -> Duration {
        let Some(refresh_interval_ns) = self.refresh_interval_ns else {
            return now;
        };
        let Some(last_presentation_time) = self.last_presentation_time else {
            return now;
        };

        let refresh_interval_ns = refresh_interval_ns.get();

        if now < last_presentation_time {
            // Got an early VBlank.
            let orig_now = now;
            now += Duration::from_nanos(refresh_interval_ns);

            if now < last_presentation_time {
                // Not sure when this can happen.
                error!(
                    now = ?orig_now,
                    ?last_presentation_time,
                    "got a 2+ early VBlank, {:?} until presentation",
                    last_presentation_time - now,
                );
                now = last_presentation_time + Duration::from_nanos(refresh_interval_ns);
            }
        }

        let since_last = now - last_presentation_time;
        let since_last_ns =
            since_last.as_secs() * 1_000_000_000 + u64::from(since_last.subsec_nanos());
        let to_next_ns = (since_last_ns / refresh_interval_ns + 1) * refresh_interval_ns;

        // If VRR is enabled and more than one frame passed since last presentation, assume that we
        // can present immediately.
        if self.vrr && to_next_ns > refresh_interval_ns {
            now
        } else {
            last_presentation_time + Duration::from_nanos(to_next_ns)
        }
    }

    /// Computes whether the next redraw should start immediately or wait until just before the
    /// upcoming vblank (`target - predicted_render_time - safety_margin`).
    ///
    /// Under VRR:
    /// - When idle for at least one min-frame period (`now - last >= refresh_interval`), the
    ///   display can flip immediately so we never delay (`RenderSchedule::Now`).
    /// - When within the active scanout window (`now < last + refresh_interval`), the display
    ///   cannot flip before `last + refresh_interval`, so we delay until just before that floor.
    pub fn render_schedule(&self) -> RenderSchedule {
        self.render_schedule_at(get_monotonic_time())
    }

    fn render_schedule_at(&self, now: Duration) -> RenderSchedule {
        let Some(refresh_interval) = self.refresh_interval() else {
            return RenderSchedule::Now;
        };
        let Some(last_presentation_time) = self.last_presentation_time else {
            return RenderSchedule::Now;
        };

        if self.fallback_frames_remaining > 0 {
            return RenderSchedule::Now;
        }

        let Some(predicted_render_time) = self.predicted_render_time() else {
            return RenderSchedule::Now;
        };

        // Guard against clock anomalies or stale vblank phase after long idle.
        if now.saturating_add(Duration::from_millis(2)) < last_presentation_time {
            return RenderSchedule::Now;
        }
        if now > last_presentation_time && now - last_presentation_time > STALE_PHASE_THRESHOLD {
            return RenderSchedule::Now;
        }

        let lead = predicted_render_time.saturating_add(self.safety_margin);
        if lead >= refresh_interval {
            return RenderSchedule::Now;
        }

        let target_presentation_time = self.next_presentation_time_at(now);
        let dispatch_time = target_presentation_time.saturating_sub(lead);
        let delay = dispatch_time.saturating_sub(now);

        if delay < MIN_RENDER_TIMER_DELAY {
            return RenderSchedule::Now;
        }

        RenderSchedule::Delay {
            delay,
            target_presentation_time,
        }
    }
}

fn initial_safety_margin(refresh_interval: Duration) -> Duration {
    (refresh_interval / 4)
        .min(MAX_INITIAL_SAFETY_MARGIN)
        .max(MIN_SAFETY_MARGIN)
        .min(refresh_interval)
}

fn miss_margin_step(refresh_interval: Duration) -> Duration {
    (refresh_interval / 6)
        .clamp(Duration::from_micros(500), Duration::from_millis(2))
        .min(refresh_interval)
}

fn decay_streak_threshold(refresh_interval: Duration, near_miss_floor: bool) -> u32 {
    let window = if near_miss_floor {
        Duration::from_secs(20)
    } else {
        Duration::from_secs(2)
    };
    let frames = (window.as_nanos() / refresh_interval.as_nanos().max(1)) as u32;
    if near_miss_floor {
        frames.clamp(600, 4_800)
    } else {
        frames.clamp(120, 480)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const REFRESH_240HZ: Duration = Duration::from_nanos(4_166_667);
    const REFRESH_60HZ: Duration = Duration::from_nanos(16_666_667);

    #[test]
    fn no_delay_until_phase_and_render_time_known() {
        let mut clock = FrameClock::new(Some(REFRESH_240HZ), false);
        assert_eq!(
            clock.render_schedule_at(Duration::from_millis(100)),
            RenderSchedule::Now
        );

        // Phase known, but no render time sample yet -> still immediate.
        clock.presented(Duration::from_millis(100), None, false, false);
        assert_eq!(
            clock.render_schedule_at(Duration::from_millis(100)),
            RenderSchedule::Now
        );

        // Once a render time is recorded, delays until target - predicted - margin.
        clock.record_render_time(Duration::from_micros(800));
        let sched = clock.render_schedule_at(Duration::from_millis(100));
        let RenderSchedule::Delay {
            delay,
            target_presentation_time,
        } = sched
        else {
            panic!("expected Delay, got {sched:?}");
        };
        assert_eq!(
            target_presentation_time,
            Duration::from_millis(100) + REFRESH_240HZ
        );
        let expected_lead = Duration::from_micros(800) + initial_safety_margin(REFRESH_240HZ);
        assert_eq!(delay, REFRESH_240HZ - expected_lead);
    }

    #[test]
    fn fixed_refresh_mid_interval_and_late_commit() {
        let mut clock = FrameClock::new(Some(REFRESH_60HZ), false);
        let t0 = Duration::from_millis(100);
        clock.presented(t0, None, false, false);
        clock.record_render_time(Duration::from_millis(1));
        // Initial margin at 60Hz is 1.5ms, so total lead = 2.5ms.

        // Mid-interval commit at t0 + 8ms still waits ~6.17ms to target t0 + 16.67ms.
        let sched = clock.render_schedule_at(t0 + Duration::from_millis(8));
        assert!(matches!(
            sched,
            RenderSchedule::Delay {
                target_presentation_time,
                ..
            } if target_presentation_time == t0 + REFRESH_60HZ
        ));

        // Commit 1ms before next vblank is already inside the 2.5ms render window -> Now.
        let late = t0 + REFRESH_60HZ - Duration::from_millis(1);
        assert_eq!(clock.render_schedule_at(late), RenderSchedule::Now);
    }

    #[test]
    fn early_vblank_schedules_correctly() {
        let mut clock = FrameClock::new(Some(REFRESH_240HZ), false);
        let t0 = Duration::from_millis(100);
        clock.presented(t0, None, false, false);
        clock.record_render_time(Duration::from_micros(700));

        // Early vblank: now is 100us before last_presentation_time.
        let now = t0 - Duration::from_micros(100);
        let RenderSchedule::Delay {
            delay,
            target_presentation_time,
        } = clock.render_schedule_at(now)
        else {
            panic!("expected Delay on early vblank");
        };
        assert_eq!(target_presentation_time, t0 + REFRESH_240HZ);
        let lead = Duration::from_micros(700) + clock.safety_margin();
        assert_eq!(delay, (t0 + REFRESH_240HZ - lead) - now);
    }

    #[test]
    fn vrr_immediate_when_idle_and_delayed_within_min_period() {
        let mut clock = FrameClock::new(Some(REFRESH_240HZ), true);
        let t0 = Duration::from_millis(100);
        clock.presented(t0, None, true, false);
        clock.record_render_time(Duration::from_micros(700));

        // Within min refresh interval (0.5ms after t0): cannot flip before t0 + 4.167ms, so delay.
        let sched = clock.render_schedule_at(t0 + Duration::from_micros(500));
        assert!(matches!(
            sched,
            RenderSchedule::Delay {
                target_presentation_time,
                ..
            } if target_presentation_time == t0 + REFRESH_240HZ
        ));

        // Past min refresh interval (5ms after t0, e.g. 200fps or idle): flip immediately.
        assert_eq!(
            clock.render_schedule_at(t0 + Duration::from_millis(5)),
            RenderSchedule::Now
        );
    }

    #[test]
    fn miss_widens_margin_and_engages_fallback_with_backoff() {
        let mut clock = FrameClock::new(Some(REFRESH_240HZ), false);
        let mut t = Duration::from_millis(100);
        clock.presented(t, None, false, false);
        clock.record_render_time(Duration::from_micros(700));

        let initial_margin = clock.safety_margin();

        // Delayed frame targeting t + 1 refresh lands at t + 2 refreshes -> MISS!
        let target = t + REFRESH_240HZ;
        t += REFRESH_240HZ * 2;
        clock.presented(t, Some(target), false, false);

        assert!(clock.safety_margin() > initial_margin);
        assert!(clock.in_fallback());
        assert_eq!(clock.render_schedule_at(t), RenderSchedule::Now);

        // Drain INITIAL_FALLBACK_FRAMES immediate frames.
        for _ in 0..INITIAL_FALLBACK_FRAMES {
            assert!(clock.in_fallback());
            assert_eq!(clock.render_schedule_at(t), RenderSchedule::Now);
            t += REFRESH_240HZ;
            clock.presented(t, None, false, false);
        }
        assert!(!clock.in_fallback());

        // Second miss doubles the fallback duration.
        let target2 = t + REFRESH_240HZ;
        t += REFRESH_240HZ * 2;
        clock.presented(t, Some(target2), false, false);
        assert_eq!(clock.fallback_frames_remaining, INITIAL_FALLBACK_FRAMES * 2);
    }

    #[test]
    fn undelayed_late_frame_does_not_trigger_miss() {
        let mut clock = FrameClock::new(Some(REFRESH_240HZ), false);
        let t0 = Duration::from_millis(100);
        clock.presented(t0, None, false, false);
        clock.record_render_time(Duration::from_micros(700));
        let margin_before = clock.safety_margin();

        // scheduled_target = None (e.g. client woke idle output 0.1ms before vblank) -> no miss.
        clock.presented(t0 + REFRESH_240HZ * 2, None, false, false);
        assert_eq!(clock.safety_margin(), margin_before);
        assert!(!clock.in_fallback());
    }

    #[test]
    fn vrr_miss_detected_on_slip_past_min_period() {
        let mut clock = FrameClock::new(Some(REFRESH_240HZ), true);
        let t0 = Duration::from_millis(100);
        clock.presented(t0, None, true, false);
        clock.record_render_time(Duration::from_micros(700));
        let margin_before = clock.safety_margin();

        // Delayed VRR frame targeting t0 + 4.167ms slips by 1ms -> miss.
        let target = t0 + REFRESH_240HZ;
        clock.presented(target + Duration::from_millis(1), Some(target), true, false);
        assert!(clock.safety_margin() > margin_before);
        assert!(clock.in_fallback());
    }

    #[test]
    fn sliding_window_max_and_margin_decay() {
        let mut clock = FrameClock::new(Some(REFRESH_60HZ), false);
        let mut t = Duration::from_millis(100);
        clock.presented(t, None, false, false);

        // A single 3ms spike stays in the sliding max for RENDER_TIME_HISTORY frames.
        clock.record_render_time(Duration::from_millis(3));
        for _ in 0..(RENDER_TIME_HISTORY - 1) {
            clock.record_render_time(Duration::from_micros(800));
            assert_eq!(
                clock.predicted_render_time(),
                Some(Duration::from_millis(3))
            );
        }
        // Once pushed out of the window, prediction drops to 800us.
        clock.record_render_time(Duration::from_micros(800));
        assert_eq!(
            clock.predicted_render_time(),
            Some(Duration::from_micros(800))
        );

        // Sustained on-time streak tightens safety_margin down toward MIN_SAFETY_MARGIN.
        let start_margin = clock.safety_margin();
        for _ in 0..150 {
            let target = t + REFRESH_60HZ;
            t = target;
            clock.presented(t, Some(target), false, false);
        }
        assert!(clock.safety_margin() < start_margin);
        assert!(clock.safety_margin() >= MIN_SAFETY_MARGIN);
    }

    #[test]
    fn stale_phase_renders_immediately() {
        let mut clock = FrameClock::new(Some(REFRESH_240HZ), false);
        let t0 = Duration::from_millis(100);
        clock.presented(t0, None, false, false);
        clock.record_render_time(Duration::from_micros(700));

        assert_eq!(
            clock.render_schedule_at(t0 + Duration::from_secs(10)),
            RenderSchedule::Now
        );
    }

    #[test]
    fn async_and_vrr_toggle_do_not_trigger_false_miss() {
        let mut clock = FrameClock::new(Some(REFRESH_240HZ), false);
        let t0 = Duration::from_millis(100);
        clock.presented(t0, None, false, false);
        clock.record_render_time(Duration::from_micros(700));
        let margin_before = clock.safety_margin();

        // Async (tearing) flip never triggers a miss even if timestamp is arbitrarily later.
        let target = t0 + REFRESH_240HZ;
        clock.presented(t0 + REFRESH_240HZ * 3, Some(target), false, true);
        assert_eq!(clock.safety_margin(), margin_before);
        assert!(!clock.in_fallback());

        // Toggling VRR mid-flight invalidates phase and ignores in-flight miss check.
        clock.set_vrr(true);
        clock.presented(t0 + REFRESH_240HZ * 5, Some(target), false, false);
        assert_eq!(clock.safety_margin(), margin_before);
        assert!(!clock.in_fallback());
    }

    #[test]
    fn decay_slows_down_near_last_miss_margin() {
        let mut clock = FrameClock::new(Some(REFRESH_60HZ), false);
        let mut t = Duration::from_millis(100);
        clock.presented(t, None, false, false);
        clock.record_render_time(Duration::from_millis(1));

        // Miss at initial 1.5ms margin -> bumps by 2ms to 3.5ms, records last_miss_margin = 1.5ms.
        let target = t + REFRESH_60HZ;
        t += REFRESH_60HZ * 2;
        clock.presented(t, Some(target), false, false);
        let after_miss = clock.safety_margin();
        assert_eq!(clock.last_miss_margin, Some(Duration::from_micros(1_500)));

        // Drain fallback.
        for _ in 0..INITIAL_FALLBACK_FRAMES {
            t += REFRESH_60HZ;
            clock.presented(t, None, false, false);
        }

        // Far above miss floor (3.5ms > 1.5ms + 0.3ms): 120 frames (2s at 60Hz) decays by 100us.
        for _ in 0..120 {
            let tgt = t + REFRESH_60HZ;
            t = tgt;
            clock.presented(t, Some(tgt), false, false);
        }
        assert_eq!(clock.safety_margin(), after_miss - MARGIN_DECAY_STEP);

        // Bring margin into the hysteresis band (<= 1.8ms) and verify 120 frames is NOT enough
        // to decay immediately, preventing rapid sawtooth misses.
        clock.safety_margin = Duration::from_micros(1_700);
        clock.on_time_streak = 0;
        for _ in 0..120 {
            let tgt = t + REFRESH_60HZ;
            t = tgt;
            clock.presented(t, Some(tgt), false, false);
        }
        assert_eq!(clock.safety_margin(), Duration::from_micros(1_700));
    }
}
