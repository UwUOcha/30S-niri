use std::collections::VecDeque;
use std::ffi::CStr;
use std::time::Duration;

use smithay::backend::renderer::gles::{ffi, GlesRenderer};

use crate::utils::get_monotonic_time;

/// Number of reusable (start, end) GL query pairs per output.
const POOL_SIZE: usize = 8;

/// Sanity upper bound for a single measured GPU duration to guard against clock glitches.
const MAX_VALID_GPU_DURATION: Duration = Duration::from_millis(500);

#[derive(Clone, Copy)]
struct QueryPair {
    start: ffi::types::GLuint,
    end: ffi::types::GLuint,
}

struct PendingQuery {
    slot: usize,
    gpu_clock_start: Option<u64>,
    cpu_before_begin: Duration,
    cpu_total: Duration,
}

/// Token representing an in-progress GPU frame measurement started by [`GpuRenderTimer::begin`].
pub struct GpuFrameStart {
    slot: usize,
    gpu_clock_start: Option<u64>,
    cpu_before_begin: Duration,
}

enum TimerState {
    Uninitialized,
    Unsupported {
        context: usize,
    },
    Active {
        context: usize,
        queries: [QueryPair; POOL_SIZE],
        pending: VecDeque<PendingQuery>,
        next_slot: usize,
    },
}

/// Non-blocking per-output GPU render timer backed by `GL_EXT_disjoint_timer_query`.
///
/// Measures the full wall-clock duration from the start of a redraw until both the GPU has
/// finished executing the compositor's commands (via `glQueryCounterEXT(GL_TIMESTAMP_EXT)`
/// synchronized against `glGetInteger64v(GL_TIMESTAMP_EXT)`) and the CPU/KMS submission finishes.
pub struct GpuRenderTimer {
    state: TimerState,
}

impl Default for GpuRenderTimer {
    fn default() -> Self {
        Self::new()
    }
}

impl GpuRenderTimer {
    pub fn new() -> Self {
        Self {
            state: TimerState::Uninitialized,
        }
    }

    pub fn has_pending(&self) -> bool {
        matches!(&self.state, TimerState::Active { pending, .. } if !pending.is_empty())
    }

    pub fn is_supported(&self) -> bool {
        matches!(self.state, TimerState::Active { .. })
    }

    fn ensure_initialized(&mut self, renderer: &mut GlesRenderer) {
        let context = renderer.egl_context().get_context_handle() as usize;
        match &self.state {
            TimerState::Active { context: c, .. } | TimerState::Unsupported { context: c }
                if *c == context =>
            {
                return;
            }
            _ => {
                // Context changed (e.g. GPU reset) or first use; re-probe on this context.
                self.state = TimerState::Uninitialized;
            }
        }

        let init = renderer.with_context(|gl| {
            if !probe_support(gl) {
                return None;
            }

            let mut raw = [0 as ffi::types::GLuint; POOL_SIZE * 2];
            unsafe {
                gl.GenQueriesEXT(raw.len() as ffi::types::GLsizei, raw.as_mut_ptr());
                if gl.GetError() != ffi::NO_ERROR || raw.contains(&0) {
                    gl.DeleteQueriesEXT(raw.len() as ffi::types::GLsizei, raw.as_ptr());
                    while gl.GetError() != ffi::NO_ERROR {}
                    return None;
                }
            }

            let mut queries = [QueryPair { start: 0, end: 0 }; POOL_SIZE];
            for (i, pair) in queries.iter_mut().enumerate() {
                pair.start = raw[i * 2];
                pair.end = raw[i * 2 + 1];
            }
            Some(queries)
        });

        match init {
            Ok(Some(queries)) => {
                debug!("GPU render timer enabled (GL_EXT_disjoint_timer_query)");
                self.state = TimerState::Active {
                    context,
                    queries,
                    pending: VecDeque::with_capacity(POOL_SIZE),
                    next_slot: 0,
                };
            }
            Ok(None) => {
                debug!("GL_EXT_disjoint_timer_query unavailable; GPU render timer disabled");
                self.state = TimerState::Unsupported { context };
            }
            Err(err) => {
                warn!("error probing GL_EXT_disjoint_timer_query: {err:?}");
            }
        }
    }

    /// Starts measuring a frame on the GPU.
    ///
    /// Does not consume a pending slot until [`Self::commit_pending`] is called, so aborted or
    /// non-composited frames incur no query leak.
    pub fn begin(
        &mut self,
        renderer: &mut GlesRenderer,
        redraw_start: Duration,
    ) -> Option<GpuFrameStart> {
        self.ensure_initialized(renderer);

        let TimerState::Active {
            queries,
            pending,
            next_slot,
            ..
        } = &self.state
        else {
            return None;
        };

        if pending.len() >= POOL_SIZE {
            return None;
        }

        let slot = *next_slot;
        let start_query = queries[slot].start;

        let res = renderer.with_context(|gl| unsafe {
            let cpu_before_begin = get_monotonic_time().saturating_sub(redraw_start);

            let gpu_clock_start = if gl.GetInteger64v.is_loaded() {
                while gl.GetError() != ffi::NO_ERROR {}
                let mut ts: ffi::types::GLint64 = 0;
                gl.GetInteger64v(ffi::TIMESTAMP_EXT, &mut ts);
                if gl.GetError() == ffi::NO_ERROR && ts > 0 {
                    Some(ts as u64)
                } else {
                    None
                }
            } else {
                None
            };

            gl.QueryCounterEXT(start_query, ffi::TIMESTAMP_EXT);

            (gpu_clock_start, cpu_before_begin)
        });

        match res {
            Ok((gpu_clock_start, cpu_before_begin)) => Some(GpuFrameStart {
                slot,
                gpu_clock_start,
                cpu_before_begin,
            }),
            Err(err) => {
                warn!("error starting GPU render timer: {err:?}");
                None
            }
        }
    }

    /// Emits the end-of-frame GPU timestamp right after rendering commands are submitted.
    ///
    /// Flushes so the GPU writes the timestamp as soon as the frame finishes rather than
    /// waiting for the next frame's flush.
    pub fn end_gpu(&mut self, renderer: &mut GlesRenderer, start: &GpuFrameStart) -> bool {
        let context = renderer.egl_context().get_context_handle() as usize;
        let TimerState::Active {
            context: active_ctx,
            queries,
            ..
        } = &self.state
        else {
            return false;
        };
        if *active_ctx != context {
            return false;
        }

        let end_query = queries[start.slot].end;
        renderer
            .with_context(|gl| unsafe {
                gl.QueryCounterEXT(end_query, ffi::TIMESTAMP_EXT);
                gl.Flush();
            })
            .is_ok()
    }

    /// Commits a started and GPU-ended frame into the pending ring buffer once queued to KMS.
    pub fn commit_pending(&mut self, start: GpuFrameStart, cpu_total: Duration) {
        let TimerState::Active {
            pending, next_slot, ..
        } = &mut self.state
        else {
            return;
        };

        if pending.len() >= POOL_SIZE {
            return;
        }

        *next_slot = (start.slot + 1) % POOL_SIZE;
        pending.push_back(PendingQuery {
            slot: start.slot,
            gpu_clock_start: start.gpu_clock_start,
            cpu_before_begin: start.cpu_before_begin,
            cpu_total,
        });
    }

    /// Non-blockingly polls completed GPU timestamp queries and invokes `on_sample` with each
    /// measured total render duration (covering both CPU submission and GPU completion).
    pub fn collect(&mut self, renderer: &mut GlesRenderer, mut on_sample: impl FnMut(Duration)) {
        let context = renderer.egl_context().get_context_handle() as usize;
        let TimerState::Active {
            context: active_ctx,
            queries,
            pending,
            ..
        } = &mut self.state
        else {
            return;
        };

        if *active_ctx != context {
            self.state = TimerState::Uninitialized;
            return;
        }

        if pending.is_empty() {
            return;
        }

        let _ = renderer.with_context(|gl| unsafe {
            let mut disjoint: ffi::types::GLint = 0;
            gl.GetIntegerv(ffi::GPU_DISJOINT_EXT, &mut disjoint);
            if disjoint != 0 {
                debug!(
                    "GPU timer disjoint detected, discarding {} pending samples",
                    pending.len()
                );
                pending.clear();
                while gl.GetError() != ffi::NO_ERROR {}
                return;
            }

            while let Some(front) = pending.front() {
                let pair = queries[front.slot];

                while gl.GetError() != ffi::NO_ERROR {}
                let mut available: ffi::types::GLuint = 0;
                gl.GetQueryObjectuivEXT(pair.end, ffi::QUERY_RESULT_AVAILABLE_EXT, &mut available);
                if gl.GetError() != ffi::NO_ERROR {
                    pending.pop_front();
                    continue;
                }
                if available == 0 {
                    break;
                }

                let mut ts_start: ffi::types::GLuint64 = 0;
                let mut ts_end: ffi::types::GLuint64 = 0;
                gl.GetQueryObjectui64vEXT(pair.start, ffi::QUERY_RESULT_EXT, &mut ts_start);
                gl.GetQueryObjectui64vEXT(pair.end, ffi::QUERY_RESULT_EXT, &mut ts_end);
                let err = gl.GetError();

                let entry = pending.pop_front().unwrap();
                if err != ffi::NO_ERROR {
                    continue;
                }

                let gpu_wall = entry
                    .gpu_clock_start
                    .and_then(|clk| ts_end.checked_sub(clk))
                    .map(Duration::from_nanos)
                    .filter(|&d| d < MAX_VALID_GPU_DURATION);

                let sample = if let Some(wall) = gpu_wall {
                    (entry.cpu_before_begin + wall).max(entry.cpu_total)
                } else {
                    let gpu_exec = Duration::from_nanos(ts_end.saturating_sub(ts_start));
                    if gpu_exec >= MAX_VALID_GPU_DURATION {
                        continue;
                    }
                    entry.cpu_total + gpu_exec
                };

                on_sample(sample);
            }
        });
    }

    /// Deletes GL query objects when tearing down the surface.
    pub fn cleanup(&mut self, renderer: &mut GlesRenderer) {
        let context = renderer.egl_context().get_context_handle() as usize;
        if let TimerState::Active {
            context: active_ctx,
            queries,
            ..
        } = &self.state
        {
            if *active_ctx == context {
                let mut raw = [0 as ffi::types::GLuint; POOL_SIZE * 2];
                for (i, pair) in queries.iter().enumerate() {
                    raw[i * 2] = pair.start;
                    raw[i * 2 + 1] = pair.end;
                }
                let _ = renderer.with_context(|gl| unsafe {
                    gl.DeleteQueriesEXT(raw.len() as ffi::types::GLsizei, raw.as_ptr());
                });
            }
        }
        self.state = TimerState::Uninitialized;
    }
}

fn probe_support(gl: &ffi::Gles2) -> bool {
    if !gl.GenQueriesEXT.is_loaded()
        || !gl.DeleteQueriesEXT.is_loaded()
        || !gl.QueryCounterEXT.is_loaded()
        || !gl.GetQueryObjectuivEXT.is_loaded()
        || !gl.GetQueryObjectui64vEXT.is_loaded()
        || !gl.GetQueryivEXT.is_loaded()
    {
        return false;
    }

    unsafe {
        while gl.GetError() != ffi::NO_ERROR {}

        let exts_ptr = gl.GetString(ffi::EXTENSIONS);
        if exts_ptr.is_null() {
            return false;
        }
        let Ok(exts) = CStr::from_ptr(exts_ptr.cast()).to_str() else {
            return false;
        };
        if !exts
            .split_ascii_whitespace()
            .any(|e| e == "GL_EXT_disjoint_timer_query")
        {
            return false;
        }

        let mut bits: ffi::types::GLint = 0;
        gl.GetQueryivEXT(ffi::TIMESTAMP_EXT, ffi::QUERY_COUNTER_BITS_EXT, &mut bits);
        if gl.GetError() != ffi::NO_ERROR || bits <= 0 {
            return false;
        }

        let mut disjoint: ffi::types::GLint = 0;
        gl.GetIntegerv(ffi::GPU_DISJOINT_EXT, &mut disjoint);
        while gl.GetError() != ffi::NO_ERROR {}

        true
    }
}

#[cfg(test)]
mod tests {
    use smithay::backend::allocator::Fourcc;
    use smithay::backend::egl::native::EGLSurfacelessDisplay;
    use smithay::backend::egl::{EGLContext, EGLDisplay};
    use smithay::backend::renderer::gles::GlesTexture;
    use smithay::backend::renderer::{
        Bind as _, Color32F, Frame as _, Offscreen as _, Renderer as _,
    };
    use smithay::utils::{Physical, Rectangle, Size, Transform};

    use super::*;

    fn create_headless_renderer() -> Option<GlesRenderer> {
        unsafe {
            let display = EGLDisplay::new(EGLSurfacelessDisplay).ok()?;
            let context = EGLContext::new(&display).ok()?;
            GlesRenderer::new(context).ok()
        }
    }

    #[test]
    fn gpu_render_timer_measures_real_frames_and_wraps_pool() {
        let Some(mut renderer) = create_headless_renderer() else {
            eprintln!("skipping gpu_render_timer test: no surfaceless EGL display available");
            return;
        };

        let mut timer = GpuRenderTimer::new();
        let mut tex: GlesTexture = renderer
            .create_buffer(Fourcc::Argb8888, (256, 256).into())
            .expect("create offscreen buffer");

        let mut samples = Vec::new();
        let frames = POOL_SIZE * 2 + 3;

        for _ in 0..frames {
            let redraw_start = get_monotonic_time();
            let start = timer.begin(&mut renderer, redraw_start);
            if !timer.is_supported() {
                eprintln!(
                    "skipping gpu_render_timer test: GL_EXT_disjoint_timer_query unsupported"
                );
                return;
            }
            let start = start.expect("timer slot available");

            {
                let mut target = renderer.bind(&mut tex).expect("bind offscreen texture");
                let size: Size<i32, Physical> = (256, 256).into();
                let mut frame = renderer
                    .render(&mut target, size, Transform::Normal)
                    .expect("start frame");
                frame
                    .clear(
                        Color32F::new(0.2, 0.4, 0.6, 1.0),
                        &[Rectangle::from_size(size)],
                    )
                    .expect("clear");
                let _sync = frame.finish().expect("finish frame");
            }

            assert!(timer.end_gpu(&mut renderer, &start));
            let cpu_total = get_monotonic_time().saturating_sub(redraw_start);
            timer.commit_pending(start, cpu_total);

            // Force GPU completion so collect() retrieves the sample deterministically.
            renderer
                .with_context(|gl| unsafe { gl.Finish() })
                .expect("glFinish");

            timer.collect(&mut renderer, |d| samples.push(d));
        }

        assert_eq!(samples.len(), frames);
        assert!(samples
            .iter()
            .all(|&d| d > Duration::ZERO && d < MAX_VALID_GPU_DURATION));
        assert!(!timer.has_pending());

        timer.cleanup(&mut renderer);
        assert!(!timer.is_supported());
    }
}
