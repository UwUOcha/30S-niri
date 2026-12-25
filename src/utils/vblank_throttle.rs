//! VBlank throttling.
//!
//! Some buggy drivers deliver VBlanks way earlier than necessary. This helper throttles the VBlank
//! in such cases to avoid tearing and to get more consistent timings.

use std::time::Duration;

use calloop::timer::{TimeoutAction, Timer};
use calloop::{LoopHandle, RegistrationToken};

use crate::niri::State;

#[derive(Debug)]
pub struct VBlankThrottle {
    event_loop: LoopHandle<'static, State>,
    last_vblank_timestamp: Option<Duration>,
    last_hw_timestamp: Option<Duration>,
    throttle_timer_token: Option<RegistrationToken>,
    printed_warning: bool,
    printed_stale_warning: bool,
    output_name: String,
}

impl VBlankThrottle {
    pub fn new(event_loop: LoopHandle<'static, State>, output_name: String) -> Self {
        Self {
            event_loop,
            last_vblank_timestamp: None,
            last_hw_timestamp: None,
            throttle_timer_token: None,
            printed_warning: false,
            printed_stale_warning: false,
            output_name,
        }
    }

    /// Rejects frozen or stale hardware presentation timestamps (e.g. when a driver's vblank IRQ
    /// stops firing and flips keep reporting an old cached timestamp), falling back to
    /// `Duration::ZERO` so neither throttling nor the frame clock gets trapped by stale data.
    pub fn sanitize_presentation_time(
        &mut self,
        presentation_time: Duration,
        now: Duration,
        refresh_interval: Option<Duration>,
    ) -> Duration {
        if presentation_time.is_zero() {
            return Duration::ZERO;
        }

        let stale_limit = refresh_interval.map_or(Duration::from_secs(1), |r| {
            r.saturating_mul(4).max(Duration::from_millis(100))
        });
        let too_old = now.saturating_sub(presentation_time) > stale_limit;
        let frozen_after_refresh = self
            .last_hw_timestamp
            .is_some_and(|prev| presentation_time <= prev)
            && self.last_vblank_timestamp.is_some_and(|last| {
                now.saturating_sub(last) >= refresh_interval.unwrap_or(Duration::ZERO) / 2
            });

        if too_old || frozen_after_refresh {
            if !self.printed_stale_warning {
                self.printed_stale_warning = true;
                warn!(
                    "output {} delivered stale vblank timestamp ({presentation_time:?}, now={now:?}), \
                     falling back to monotonic clock",
                    self.output_name
                );
            }
            return Duration::ZERO;
        }

        self.last_hw_timestamp = Some(presentation_time);
        self.printed_stale_warning = false;
        presentation_time
    }

    pub fn throttle(
        &mut self,
        refresh_interval: Option<Duration>,
        timestamp: Duration,
        mut call_vblank: impl FnMut(&mut State) + 'static,
    ) -> bool {
        if let Some(token) = self.throttle_timer_token.take() {
            self.event_loop.remove(token);
        }

        if let Some((last, refresh)) = Option::zip(self.last_vblank_timestamp, refresh_interval) {
            let passed = timestamp.saturating_sub(last);
            if passed < refresh / 2 {
                if !self.printed_warning {
                    self.printed_warning = true;
                    warn!(
                        "output {} running faster than expected, throttling vblanks: \
                         expected refresh {refresh:?}, got vblank after {passed:?}",
                        self.output_name
                    );
                }

                let remaining = refresh - passed;
                let token = self
                    .event_loop
                    .insert_source(Timer::from_duration(remaining), move |_, _, state| {
                        call_vblank(state);
                        TimeoutAction::Drop
                    })
                    .unwrap();
                self.throttle_timer_token = Some(token);
                return true;
            }
        }

        self.last_vblank_timestamp = Some(timestamp);
        false
    }
}

#[cfg(test)]
mod tests {
    use calloop::EventLoop;

    use super::*;

    #[test]
    fn sanitize_keeps_advancing_hw_timestamps() {
        let event_loop: EventLoop<'static, State> = EventLoop::try_new().unwrap();
        let mut throttle = VBlankThrottle::new(event_loop.handle(), "HDMI-A-1".into());
        let refresh = Some(Duration::from_nanos(4_166_667));

        let t1 = Duration::from_secs(10);
        assert_eq!(throttle.sanitize_presentation_time(t1, t1 + Duration::from_micros(300), refresh), t1);
        assert!(!throttle.throttle(refresh, t1, |_| {}));

        let t2 = t1 + Duration::from_nanos(4_166_667);
        assert_eq!(throttle.sanitize_presentation_time(t2, t2 + Duration::from_micros(300), refresh), t2);
        assert!(!throttle.throttle(refresh, t2, |_| {}));
    }

    #[test]
    fn sanitize_preserves_throttling_for_genuine_early_vblanks() {
        let event_loop: EventLoop<'static, State> = EventLoop::try_new().unwrap();
        let mut throttle = VBlankThrottle::new(event_loop.handle(), "HDMI-A-1".into());
        let refresh = Some(Duration::from_nanos(4_166_667));

        let t1 = Duration::from_secs(10);
        assert_eq!(throttle.sanitize_presentation_time(t1, t1, refresh), t1);
        assert!(!throttle.throttle(refresh, t1, |_| {}));

        // Driver fires again 0.5 ms later with the same timestamp: still genuinely early, so throttle.
        let now2 = t1 + Duration::from_micros(500);
        assert_eq!(throttle.sanitize_presentation_time(t1, now2, refresh), t1);
        assert!(throttle.throttle(refresh, t1, |_| {}));
    }

    #[test]
    fn sanitize_rejects_frozen_and_stale_timestamps_and_recovers() {
        let event_loop: EventLoop<'static, State> = EventLoop::try_new().unwrap();
        let mut throttle = VBlankThrottle::new(event_loop.handle(), "HDMI-A-1".into());
        let refresh = Some(Duration::from_nanos(4_166_667));

        let t1 = Duration::from_secs(10);
        assert_eq!(throttle.sanitize_presentation_time(t1, t1, refresh), t1);
        assert!(!throttle.throttle(refresh, t1, |_| {}));

        // VBlank IRQ dies: real flip arrives 4.17 ms later, but hw timestamp stays frozen at t1.
        let now2 = t1 + Duration::from_nanos(4_166_667);
        assert_eq!(throttle.sanitize_presentation_time(t1, now2, refresh), Duration::ZERO);
        assert!(!throttle.throttle(refresh, now2, |_| {}));

        // Hours later, stale timestamp from t1 is still rejected and never throttles 240 Hz flips.
        let now3 = Duration::from_secs(3600);
        assert_eq!(throttle.sanitize_presentation_time(t1, now3, refresh), Duration::ZERO);
        assert!(!throttle.throttle(refresh, now3, |_| {}));

        let now4 = now3 + Duration::from_nanos(4_166_667);
        assert_eq!(throttle.sanitize_presentation_time(t1, now4, refresh), Duration::ZERO);
        assert!(!throttle.throttle(refresh, now4, |_| {}));

        // Modeset revives vblank IRQ: fresh hw timestamp is accepted again.
        let t5 = now4 + Duration::from_nanos(4_166_667);
        assert_eq!(throttle.sanitize_presentation_time(t5, t5 + Duration::from_micros(200), refresh), t5);
        assert!(!throttle.throttle(refresh, t5, |_| {}));
    }
}
