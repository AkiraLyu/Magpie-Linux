use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameWait {
    WaitForFrame,
    WaitForLimiter,
    ForceFrame,
}

#[derive(Debug, Clone)]
pub struct FrameTimer {
    min_interval: Duration,
    max_interval: Option<Duration>,
    last_frame: Option<Instant>,
    next_frame: Instant,
    frame_count: u64,
}

impl FrameTimer {
    pub fn new(min_fps: Option<f32>, max_fps: Option<f32>) -> Self {
        let min_interval = max_fps
            .filter(|fps| *fps > 0.0)
            .map(|fps| Duration::from_secs_f32(1.0 / fps))
            .unwrap_or_default();
        let max_interval = min_fps
            .filter(|fps| *fps > 0.0)
            .map(|fps| Duration::from_secs_f32(1.0 / fps));
        Self {
            min_interval,
            max_interval,
            last_frame: None,
            next_frame: Instant::now(),
            frame_count: 0,
        }
    }

    pub fn wait_state(&mut self) -> FrameWait {
        self.next_frame = Instant::now();
        let Some(last_frame) = self.last_frame else {
            return FrameWait::WaitForFrame;
        };
        let elapsed = self.next_frame.saturating_duration_since(last_frame);
        if self.max_interval.is_some_and(|max| elapsed >= max) {
            return FrameWait::ForceFrame;
        }
        if elapsed < self.min_interval {
            return FrameWait::WaitForLimiter;
        }
        FrameWait::WaitForFrame
    }

    pub fn mark_render(&mut self) {
        self.last_frame = Some(self.next_frame);
        self.frame_count += 1;
    }

    pub fn frame_count(&self) -> u64 {
        self.frame_count
    }
}
