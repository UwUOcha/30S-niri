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

/// Clear the miss-floor hysteresis after this much miss-free wall time so a transient hiccup
/// does not permanently pin the safety margin floor.
const MISS_FLOOR_EXPIRY: Duration = Duration::from_secs(60);

/// Minimum render-time overshoot above the scheduled prediction to classify a missed deadline
/// as an unpredicted render-time spike rather than an undersized safety margin.
const MIN_SPIKE_OVERSHOOT: Duration = Duration::from_micros(300);

/// Initial number of immediate-render fallback frames after a missed vblank.
const INITIAL_FALLBACK_FRAMES: u32 = 8;

/// Maximum number of immediate-render fallback frames under repeated misses.
const MAX_FALLBACK_FRAMES: u32 = 240;

/// If no presentation has occurred for at least this long, treat the output/GPU as waking from
/// idle (e.g. P8 clocks or unanchored vblank phase) and render the first wake-up frame
/// immediately instead of squeezing it into a tight pre-vblank window. Still well above
/// continuous video cadences (24 fps = 41.7 ms).
const IDLE_WAKE_THRESHOLD: Duration = Duration::from_millis(150);

/// Deadline metadata recorded when a redraw is deferred by a JIT render timer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScheduledFrame {
    pub target_presentation_time: Duration,
    pub predicted_render_time: Duration,
}

/// Render timing for the frame being presented, not for an older frame whose query just retired.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum RenderTimeSample {
    #[default]
    Unmeasured,
    Measured(Duration),
    InFlight,
}

/// Result of asking [`FrameClock`] when the next redraw should start.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RenderSchedule {
    /// Start rendering immediately (no deferral).
    Now,
    /// Defer rendering by `delay` so it finishes just before `scheduled.target_presentation_time`.
    Delay {
        delay: Duration,
        scheduled: ScheduledFrame,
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
    /// Safety margin that was active on the most recent margin miss, used to slow down decay
    /// near the hardware's real floor and avoid periodic sawtooth frame drops.
    last_miss_margin: Option<Duration>,
    /// Presentation timestamp of the most recent margin miss, used to expire `last_miss_margin`.
    last_miss_time: Option<Duration>,
    /// Consecutive delayed frames that landed on time.
    on_time_streak: u32,
    /// Remaining frames to render immediately (current behavior) after a missed vblank.
    fallback_frames_remaining: u32,
    /// Next fallback duration (doubles on consecutive margin misses, resets after stability).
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
            last_miss_time: None,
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
        self.last_miss_time = None;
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

    /// Returns an outlier-resistant estimate of upcoming frame render time:
    /// `max(second_largest_in_window, last_sample)` once at least 4 samples are collected
    /// (plain `max` during initial warm-up).
    ///
    /// - A sudden sustained load increase adapts immediately on the very next frame via
    ///   `last_sample` and locks in on the second heavy frame via `second_largest`.
    /// - A single isolated spike (e.g. GPU P-state ramp or shader/upload hiccup) protects the
    ///   next frame without poisoning the predictor for the full 16-frame window.
    pub fn predicted_render_time(&self) -> Option<Duration> {
        if self.render_times_len == 0 {
            return None;
        }

        let samples = &self.render_times[..self.render_times_len];
        if self.render_times_len < 4 {
            return samples.iter().copied().max();
        }

        let last_idx = (self.render_times_next + RENDER_TIME_HISTORY - 1) % RENDER_TIME_HISTORY;
        let last_sample = self.render_times[last_idx];

        let mut largest = Duration::ZERO;
        let mut second_largest = Duration::ZERO;
        for &d in samples {
            if d >= largest {
                second_largest = largest;
                largest = d;
            } else if d > second_largest {
                second_largest = d;
            }
        }

        Some(second_largest.max(last_sample))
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
        scheduled: Option<ScheduledFrame>,
        actual_render_time: RenderTimeSample,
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

        let Some(scheduled) = scheduled else {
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

        if presentation_time
            > scheduled
                .target_presentation_time
                .saturating_add(miss_threshold)
        {
            let lateness = presentation_time - scheduled.target_presentation_time;
            let spike_threshold = (self.safety_margin / 2).max(MIN_SPIKE_OVERSHOOT);
            let render_spike = match actual_render_time {
                RenderTimeSample::InFlight => true,
                RenderTimeSample::Unmeasured => false,
                RenderTimeSample::Measured(actual) => actual >= refresh_interval
                    || actual.saturating_sub(scheduled.predicted_render_time) > spike_threshold,
            };

            self.on_time_streak = 0;

            if render_spike {
                // The frame's own render time spiked well past its prediction (or exceeded the
                // entire refresh interval). Don't ratchet safety_margin upward for an unpredicted
                // render spike (including a query that has not finished yet). A
                // short immediate-render fallback covers any sustained load transition.
                self.fallback_frames_remaining =
                    self.fallback_frames_remaining.max(INITIAL_FALLBACK_FRAMES);

                debug!(
                    ?lateness,
                    actual_render = ?actual_render_time,
                    predicted_at_schedule = ?scheduled.predicted_render_time,
                    predicted = ?self.predicted_render_time(),
                    safety_margin = ?self.safety_margin,
                    fallback_frames = self.fallback_frames_remaining,
                    vrr = self.vrr,
                    "missed vblank deadline due to render-time spike, engaging short fallback",
                );
            } else {
                self.last_miss_margin = Some(self.safety_margin);
                self.last_miss_time = Some(presentation_time);
                let step = miss_margin_step(refresh_interval);
                self.safety_margin = self
                    .safety_margin
                    .saturating_add(step)
                    .min(refresh_interval);
                self.fallback_frames_remaining = self.fallback_backoff;
                self.fallback_backoff = self
                    .fallback_backoff
                    .saturating_mul(2)
                    .min(MAX_FALLBACK_FRAMES);

                debug!(
                    ?lateness,
                    actual_render = ?actual_render_time,
                    predicted_at_schedule = ?scheduled.predicted_render_time,
                    predicted = ?self.predicted_render_time(),
                    safety_margin = ?self.safety_margin,
                    fallback_frames = self.fallback_frames_remaining,
                    vrr = self.vrr,
                    "missed vblank deadline, widening safety margin and falling back",
                );
            }
        } else {
            if self
                .last_miss_time
                .is_some_and(|t| presentation_time.saturating_sub(t) >= MISS_FLOOR_EXPIRY)
            {
                self.last_miss_margin = None;
                self.last_miss_time = None;
            }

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
                    self.last_miss_time = None;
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

        // Guard against clock anomalies or waking from idle (GPU P-state ramp / stale phase).
        if now.saturating_add(Duration::from_millis(2)) < last_presentation_time {
            return RenderSchedule::Now;
        }
        if now > last_presentation_time && now - last_presentation_time >= IDLE_WAKE_THRESHOLD {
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
            scheduled: ScheduledFrame {
                target_presentation_time,
                predicted_render_time,
            },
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
    (refresh_interval / 8)
        .clamp(Duration::from_micros(300), Duration::from_millis(1_500))
        .min(refresh_interval)
}

fn decay_streak_threshold(refresh_interval: Duration, near_miss_floor: bool) -> u32 {
    let window = if near_miss_floor {
        Duration::from_secs(10)
    } else {
        Duration::from_secs(2)
    };
    let frames = (window.as_nanos() / refresh_interval.as_nanos().max(1)) as u32;
    if near_miss_floor {
        frames.clamp(240, 1_200)
    } else {
        frames.clamp(60, 240)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const REFRESH_240HZ: Duration = Duration::from_nanos(4_166_667);
    const REFRESH_60HZ: Duration = Duration::from_nanos(16_666_667);

    fn sched(target: Duration, predicted: Duration) -> ScheduledFrame {
        ScheduledFrame {
            target_presentation_time: target,
            predicted_render_time: predicted,
        }
    }

    #[test]
    fn no_delay_until_phase_and_render_time_known() {
        let mut clock = FrameClock::new(Some(REFRESH_240HZ), false);
        assert_eq!(
            clock.render_schedule_at(Duration::from_millis(100)),
            RenderSchedule::Now
        );

        // Phase known, but no render time sample yet -> still immediate.
        clock.presented(
            Duration::from_millis(100),
            None,
            RenderTimeSample::Unmeasured,
            false,
            false,
        );
        assert_eq!(
            clock.render_schedule_at(Duration::from_millis(100)),
            RenderSchedule::Now
        );

        // Once a render time is recorded, delays until target - predicted - margin.
        clock.record_render_time(Duration::from_micros(800));
        let schedule = clock.render_schedule_at(Duration::from_millis(100));
        let RenderSchedule::Delay { delay, scheduled } = schedule else {
            panic!("expected Delay, got {schedule:?}");
        };
        assert_eq!(
            scheduled.target_presentation_time,
            Duration::from_millis(100) + REFRESH_240HZ
        );
        assert_eq!(scheduled.predicted_render_time, Duration::from_micros(800));
        let expected_lead = Duration::from_micros(800) + initial_safety_margin(REFRESH_240HZ);
        assert_eq!(delay, REFRESH_240HZ - expected_lead);
    }

    #[test]
    fn fixed_refresh_mid_interval_and_late_commit() {
        let mut clock = FrameClock::new(Some(REFRESH_60HZ), false);
        let t0 = Duration::from_millis(100);
        clock.presented(t0, None, RenderTimeSample::Unmeasured, false, false);
        clock.record_render_time(Duration::from_millis(1));
        // Initial margin at 60Hz is 1.5ms, so total lead = 2.5ms.

        // Mid-interval commit at t0 + 8ms still waits ~6.17ms to target t0 + 16.67ms.
        let schedule = clock.render_schedule_at(t0 + Duration::from_millis(8));
        assert!(matches!(
            schedule,
            RenderSchedule::Delay { scheduled, .. }
                if scheduled.target_presentation_time == t0 + REFRESH_60HZ
        ));

        // Commit 1ms before next vblank is already inside the 2.5ms render window -> Now.
        let late = t0 + REFRESH_60HZ - Duration::from_millis(1);
        assert_eq!(clock.render_schedule_at(late), RenderSchedule::Now);
    }

    #[test]
    fn early_vblank_schedules_correctly() {
        let mut clock = FrameClock::new(Some(REFRESH_240HZ), false);
        let t0 = Duration::from_millis(100);
        clock.presented(t0, None, RenderTimeSample::Unmeasured, false, false);
        clock.record_render_time(Duration::from_micros(700));

        // Early vblank: now is 100us before last_presentation_time.
        let now = t0 - Duration::from_micros(100);
        let RenderSchedule::Delay { delay, scheduled } = clock.render_schedule_at(now) else {
            panic!("expected Delay on early vblank");
        };
        assert_eq!(scheduled.target_presentation_time, t0 + REFRESH_240HZ);
        let lead = Duration::from_micros(700) + clock.safety_margin();
        assert_eq!(delay, (t0 + REFRESH_240HZ - lead) - now);
    }

    #[test]
    fn vrr_immediate_when_idle_and_delayed_within_min_period() {
        let mut clock = FrameClock::new(Some(REFRESH_240HZ), true);
        let t0 = Duration::from_millis(100);
        clock.presented(t0, None, RenderTimeSample::Unmeasured, true, false);
        clock.record_render_time(Duration::from_micros(700));

        // Within min refresh interval (0.5ms after t0): cannot flip before t0 + 4.167ms, so delay.
        let schedule = clock.render_schedule_at(t0 + Duration::from_micros(500));
        assert!(matches!(
            schedule,
            RenderSchedule::Delay { scheduled, .. }
                if scheduled.target_presentation_time == t0 + REFRESH_240HZ
        ));

        // Past min refresh interval (5ms after t0, e.g. 200fps or idle): flip immediately.
        assert_eq!(
            clock.render_schedule_at(t0 + Duration::from_millis(5)),
            RenderSchedule::Now
        );
    }

    #[test]
    fn margin_miss_widens_margin_and_engages_fallback_with_backoff() {
        let mut clock = FrameClock::new(Some(REFRESH_240HZ), false);
        let mut t = Duration::from_millis(100);
        clock.presented(t, None, RenderTimeSample::Unmeasured, false, false);
        let pred = Duration::from_micros(700);
        clock.record_render_time(pred);

        let initial_margin = clock.safety_margin();

        // Delayed frame finishes rendering on budget (750us) yet lands at t + 2 refreshes -> margin miss.
        let target = t + REFRESH_240HZ;
        t += REFRESH_240HZ * 2;
        clock.presented(
            t,
            Some(sched(target, pred)),
            RenderTimeSample::Measured(Duration::from_micros(750)),
            false,
            false,
        );

        assert!(clock.safety_margin() > initial_margin);
        assert!(clock.in_fallback());
        assert_eq!(clock.render_schedule_at(t), RenderSchedule::Now);

        // Drain INITIAL_FALLBACK_FRAMES immediate frames.
        for _ in 0..INITIAL_FALLBACK_FRAMES {
            assert!(clock.in_fallback());
            assert_eq!(clock.render_schedule_at(t), RenderSchedule::Now);
            t += REFRESH_240HZ;
            clock.presented(t, None, RenderTimeSample::Unmeasured, false, false);
        }
        assert!(!clock.in_fallback());

        // Second margin miss doubles the fallback duration.
        let target2 = t + REFRESH_240HZ;
        t += REFRESH_240HZ * 2;
        clock.presented(
            t,
            Some(sched(target2, pred)),
            RenderTimeSample::Measured(Duration::from_micros(750)),
            false,
            false,
        );
        assert_eq!(clock.fallback_frames_remaining, INITIAL_FALLBACK_FRAMES * 2);
    }

    #[test]
    fn render_spike_miss_does_not_ratchet_safety_margin() {
        let mut clock = FrameClock::new(Some(REFRESH_240HZ), false);
        let mut t = Duration::from_millis(100);
        clock.presented(t, None, RenderTimeSample::Unmeasured, false, false);
        let pred = Duration::from_micros(800);
        for _ in 0..6 {
            clock.record_render_time(pred);
        }

        let initial_margin = clock.safety_margin();

        // Repeated isolated GPU spikes (3.8ms and 5.7ms, > prediction) miss vblank.
        for spike in [Duration::from_micros(3_800), Duration::from_micros(5_700)] {
            clock.record_render_time(spike);
            let target = t + REFRESH_240HZ;
            t += REFRESH_240HZ * 2;
            clock.presented(t, Some(sched(target, pred)), RenderTimeSample::Measured(spike), false, false);

            assert_eq!(clock.safety_margin(), initial_margin);
            assert_eq!(clock.last_miss_margin, None);
            assert_eq!(clock.fallback_frames_remaining, INITIAL_FALLBACK_FRAMES);

            // Drain fallback with normal frames.
            for _ in 0..INITIAL_FALLBACK_FRAMES {
                t += REFRESH_240HZ;
                clock.record_render_time(pred);
                clock.presented(t, None, RenderTimeSample::Measured(pred), false, false);
            }
        }
    }

    #[test]
    fn in_flight_query_does_not_spend_the_margin_miss_backoff() {
        let mut clock = FrameClock::new(Some(REFRESH_240HZ), false);
        let mut t = Duration::from_secs(1);
        let pred = Duration::from_micros(800);
        clock.presented(t, None, RenderTimeSample::Unmeasured, false, false);
        let margin = clock.safety_margin();
        for _ in 0..3 {
            let frame = sched(t + REFRESH_240HZ, pred);
            t += 2 * REFRESH_240HZ;
            clock.presented(t, Some(frame), RenderTimeSample::InFlight, false, false);
            assert_eq!(clock.safety_margin(), margin);
            assert_eq!(clock.last_miss_margin, None);
            assert_eq!(clock.fallback_frames_remaining, INITIAL_FALLBACK_FRAMES);
            assert_eq!(clock.fallback_backoff, INITIAL_FALLBACK_FRAMES);
        }

        // Without an outstanding query the same slip still detects a margin miss.
        let frame = sched(t + REFRESH_240HZ, pred);
        clock.presented(
            t + 2 * REFRESH_240HZ,
            Some(frame),
            RenderTimeSample::Unmeasured,
            false,
            false,
        );
        assert!(clock.safety_margin() > margin);
        assert_eq!(clock.fallback_backoff, 2 * INITIAL_FALLBACK_FRAMES);
    }

    #[test]
    fn undelayed_late_frame_does_not_trigger_miss() {
        let mut clock = FrameClock::new(Some(REFRESH_240HZ), false);
        let t0 = Duration::from_millis(100);
        clock.presented(t0, None, RenderTimeSample::Unmeasured, false, false);
        clock.record_render_time(Duration::from_micros(700));
        let margin_before = clock.safety_margin();

        // scheduled = None (e.g. client woke idle output 0.1ms before vblank) -> no miss.
        clock.presented(
            t0 + REFRESH_240HZ * 2,
            None,
            RenderTimeSample::Unmeasured,
            false,
            false,
        );
        assert_eq!(clock.safety_margin(), margin_before);
        assert!(!clock.in_fallback());
    }

    #[test]
    fn vrr_miss_detected_on_slip_past_min_period() {
        let mut clock = FrameClock::new(Some(REFRESH_240HZ), true);
        let t0 = Duration::from_millis(100);
        clock.presented(t0, None, RenderTimeSample::Unmeasured, true, false);
        let pred = Duration::from_micros(700);
        clock.record_render_time(pred);
        let margin_before = clock.safety_margin();

        // Delayed VRR frame targeting t0 + 4.167ms slips by 1ms with on-budget render -> miss.
        let target = t0 + REFRESH_240HZ;
        clock.presented(
            target + Duration::from_millis(1),
            Some(sched(target, pred)),
            RenderTimeSample::Measured(pred),
            true,
            false,
        );
        assert!(clock.safety_margin() > margin_before);
        assert!(clock.in_fallback());
    }

    #[test]
    fn outlier_resistant_prediction_and_margin_decay() {
        let mut clock = FrameClock::new(Some(REFRESH_60HZ), false);
        let mut t = Duration::from_millis(100);
        clock.presented(t, None, RenderTimeSample::Unmeasured, false, false);

        for _ in 0..4 {
            clock.record_render_time(Duration::from_micros(800));
        }
        assert_eq!(
            clock.predicted_render_time(),
            Some(Duration::from_micros(800))
        );

        // An isolated 5ms spike raises prediction for the very next frame (1-frame attack)...
        clock.record_render_time(Duration::from_millis(5));
        assert_eq!(
            clock.predicted_render_time(),
            Some(Duration::from_millis(5))
        );

        // ...and recovers on the very next normal frame instead of poisoning 16 frames.
        clock.record_render_time(Duration::from_micros(800));
        assert_eq!(
            clock.predicted_render_time(),
            Some(Duration::from_micros(800))
        );

        // A sustained load increase (2+ heavy frames in window) locks in immediately.
        clock.record_render_time(Duration::from_millis(2));
        assert_eq!(
            clock.predicted_render_time(),
            Some(Duration::from_millis(2))
        );
        clock.record_render_time(Duration::from_millis(2));
        clock.record_render_time(Duration::from_micros(800));
        assert_eq!(
            clock.predicted_render_time(),
            Some(Duration::from_millis(2))
        );

        // Sustained on-time streak tightens safety_margin down toward MIN_SAFETY_MARGIN.
        let start_margin = clock.safety_margin();
        for _ in 0..150 {
            let target = t + REFRESH_60HZ;
            t = target;
            clock.presented(
                t,
                Some(sched(target, Duration::from_millis(2))),
                RenderTimeSample::Measured(Duration::from_micros(800)),
                false,
                false,
            );
        }
        assert!(clock.safety_margin() < start_margin);
        assert!(clock.safety_margin() >= MIN_SAFETY_MARGIN);
    }

    #[test]
    fn idle_wakeup_renders_immediately_while_video_cadence_defers() {
        let mut clock = FrameClock::new(Some(REFRESH_240HZ), false);
        let t0 = Duration::from_millis(100);
        clock.presented(t0, None, RenderTimeSample::Unmeasured, false, false);
        clock.record_render_time(Duration::from_micros(700));

        // 24 fps cadence (~41.7 ms gap) still defers cleanly.
        assert!(matches!(
            clock.render_schedule_at(t0 + Duration::from_millis(42)),
            RenderSchedule::Delay { .. }
        ));

        // Idle pause >= IDLE_WAKE_THRESHOLD (e.g. 200 ms, GPU in P8) renders immediately.
        assert_eq!(
            clock.render_schedule_at(t0 + Duration::from_millis(200)),
            RenderSchedule::Now
        );
        assert_eq!(
            clock.render_schedule_at(t0 + Duration::from_secs(10)),
            RenderSchedule::Now
        );
    }

    #[test]
    fn async_and_vrr_toggle_do_not_trigger_false_miss() {
        let mut clock = FrameClock::new(Some(REFRESH_240HZ), false);
        let t0 = Duration::from_millis(100);
        clock.presented(t0, None, RenderTimeSample::Unmeasured, false, false);
        let pred = Duration::from_micros(700);
        clock.record_render_time(pred);
        let margin_before = clock.safety_margin();

        // Async (tearing) flip never triggers a miss even if timestamp is arbitrarily later.
        let target = t0 + REFRESH_240HZ;
        clock.presented(
            t0 + REFRESH_240HZ * 3,
            Some(sched(target, pred)),
            RenderTimeSample::Measured(pred),
            false,
            true,
        );
        assert_eq!(clock.safety_margin(), margin_before);
        assert!(!clock.in_fallback());

        // Toggling VRR mid-flight invalidates phase and ignores in-flight miss check.
        clock.set_vrr(true);
        clock.presented(
            t0 + REFRESH_240HZ * 5,
            Some(sched(target, pred)),
            RenderTimeSample::Measured(pred),
            false,
            false,
        );
        assert_eq!(clock.safety_margin(), margin_before);
        assert!(!clock.in_fallback());
    }

    #[test]
    fn decay_slows_down_near_last_miss_margin_and_expires() {
        let mut clock = FrameClock::new(Some(REFRESH_60HZ), false);
        let mut t = Duration::from_millis(100);
        clock.presented(t, None, RenderTimeSample::Unmeasured, false, false);
        let pred = Duration::from_millis(1);
        clock.record_render_time(pred);

        // Margin miss at initial 1.5ms margin -> bumps by 1.5ms to 3.0ms, records floor = 1.5ms.
        let target = t + REFRESH_60HZ;
        t += REFRESH_60HZ * 2;
        clock.presented(
            t,
            Some(sched(target, pred)),
            RenderTimeSample::Measured(pred),
            false,
            false,
        );
        let after_miss = clock.safety_margin();
        assert_eq!(clock.last_miss_margin, Some(Duration::from_micros(1_500)));

        // Drain fallback.
        for _ in 0..INITIAL_FALLBACK_FRAMES {
            t += REFRESH_60HZ;
            clock.presented(t, None, RenderTimeSample::Measured(pred), false, false);
        }

        // Far above miss floor (3.0ms > 1.5ms + 0.3ms): 120 frames (2s at 60Hz) decays by 100us.
        for _ in 0..120 {
            let tgt = t + REFRESH_60HZ;
            t = tgt;
            clock.presented(t, Some(sched(tgt, pred)), RenderTimeSample::Measured(pred), false, false);
        }
        assert_eq!(clock.safety_margin(), after_miss - MARGIN_DECAY_STEP);

        // Bring margin into the hysteresis band (<= 1.8ms) and verify 120 frames is NOT enough
        // to decay immediately, preventing rapid sawtooth misses.
        clock.safety_margin = Duration::from_micros(1_700);
        clock.on_time_streak = 0;
        for _ in 0..120 {
            let tgt = t + REFRESH_60HZ;
            t = tgt;
            clock.presented(t, Some(sched(tgt, pred)), RenderTimeSample::Measured(pred), false, false);
        }
        assert_eq!(clock.safety_margin(), Duration::from_micros(1_700));

        // After MISS_FLOOR_EXPIRY of miss-free wall time, the hysteresis floor expires cleanly.
        t += MISS_FLOOR_EXPIRY;
        clock.presented(
            t,
            Some(sched(t, pred)),
            RenderTimeSample::Measured(pred),
            false,
            false,
        );
        assert_eq!(clock.last_miss_margin, None);
        assert_eq!(clock.last_miss_time, None);
    }
}
