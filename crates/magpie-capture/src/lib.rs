use gst::prelude::*;
use magpie_portal::PortalStream;
use std::time::{Duration, Instant};

#[derive(Debug, thiserror::Error)]
pub enum CaptureError {
    #[error("PipeWire stream did not include a node id or pipewire serial")]
    MissingTarget,
    #[error("failed to initialize GStreamer: {0}")]
    GstInit(String),
    #[error("failed to build GStreamer pipeline: {0}")]
    Pipeline(String),
    #[error("GStreamer element `{0}` was not found")]
    MissingElement(&'static str),
    #[error("GStreamer element `{name}` has unexpected type `{actual}`")]
    WrongElementType { name: &'static str, actual: String },
    #[error("failed to set GStreamer pipeline state: {0}")]
    State(String),
    #[error("failed to read GStreamer sample caps")]
    MissingCaps,
    #[error("failed to map GStreamer buffer for reading: {0}")]
    BufferMap(String),
    #[error("unsupported GStreamer video format `{0}`")]
    UnsupportedFormat(String),
    #[error("invalid crop rectangle {crop:?} for frame size {width}x{height}")]
    InvalidCrop {
        crop: [u32; 4],
        width: u32,
        height: u32,
    },
    #[error("capture backend error: {0}")]
    Backend(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelFormat {
    Rgba8,
    Bgra8,
}

#[derive(Debug, Clone)]
pub struct CapturedFrame {
    pub width: u32,
    pub height: u32,
    pub format: PixelFormat,
    pub stride: usize,
    pub pts: Option<Duration>,
    pub data: FrameData,
}

#[derive(Debug, Clone)]
pub enum FrameData {
    Cpu(Vec<u8>),
    DmaBuf {
        fd: i32,
        offset: u32,
        stride: u32,
        modifier: Option<u64>,
    },
}

pub trait CaptureSource {
    fn start(&mut self) -> Result<(), CaptureError>;

    fn next_frame(&mut self) -> Result<Option<CapturedFrame>, CaptureError>;
}

#[derive(Debug, Clone)]
pub struct GStreamerPipeWireConfig {
    pub pipewire_fd: i32,
    pub stream: PortalStream,
    pub prefer_dmabuf: bool,
    pub fps_limit: Option<f32>,
    /// Crop rectangle as [left, top, width, height] in captured stream pixels.
    pub crop: Option<[u32; 4]>,
}

impl GStreamerPipeWireConfig {
    pub fn pipewire_source_selector(&self) -> Result<String, CaptureError> {
        if let Some(serial) = self.stream.pipewire_serial {
            return Ok(format!("target-object={serial}"));
        }
        if let Some(node_id) = self.stream.node_id {
            return Ok(format!("path={node_id}"));
        }
        Err(CaptureError::MissingTarget)
    }

    pub fn appsink_pipeline_description(&self) -> Result<String, CaptureError> {
        let source_selector = self.pipewire_source_selector()?;
        let pipeline_tail = if self.use_dmabuf_caps() {
            "video/x-raw(memory:DMABuf),format=DMA_DRM ! appsink name=frames sync=false max-buffers=2 drop=true"
        } else {
            "video/x-raw ! videoconvert ! video/x-raw,format=RGBA ! appsink name=frames sync=false max-buffers=2 drop=true"
        };
        Ok(format!(
            "pipewiresrc fd={} {} do-timestamp=true ! queue max-size-buffers=2 leaky=downstream ! {}",
            self.pipewire_fd, source_selector, pipeline_tail
        ))
    }

    pub fn use_dmabuf_caps(&self) -> bool {
        self.prefer_dmabuf && self.crop.is_none()
    }
}

pub struct GStreamerPipeWireCapture {
    pub config: GStreamerPipeWireConfig,
    pipeline: Option<gst::Pipeline>,
    appsink: Option<gst_app::AppSink>,
    last_emit: Option<Instant>,
}

impl std::fmt::Debug for GStreamerPipeWireCapture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GStreamerPipeWireCapture")
            .field("config", &self.config)
            .field("started", &self.pipeline.is_some())
            .finish()
    }
}

impl GStreamerPipeWireCapture {
    pub fn new(config: GStreamerPipeWireConfig) -> Self {
        Self {
            config,
            pipeline: None,
            appsink: None,
            last_emit: None,
        }
    }
}

impl Drop for GStreamerPipeWireCapture {
    fn drop(&mut self) {
        if let Some(pipeline) = &self.pipeline {
            let _ = pipeline.set_state(gst::State::Null);
        }
    }
}

impl CaptureSource for GStreamerPipeWireCapture {
    fn start(&mut self) -> Result<(), CaptureError> {
        gst::init().map_err(|err| CaptureError::GstInit(err.to_string()))?;

        match start_pipeline(&self.config) {
            Ok((pipeline, appsink)) => {
                self.appsink = Some(appsink);
                self.pipeline = Some(pipeline);
                Ok(())
            }
            Err(primary) if self.config.use_dmabuf_caps() => {
                let mut fallback_config = self.config.clone();
                fallback_config.prefer_dmabuf = false;
                match start_pipeline(&fallback_config) {
                    Ok((pipeline, appsink)) => {
                        self.config = fallback_config;
                        self.appsink = Some(appsink);
                        self.pipeline = Some(pipeline);
                        Ok(())
                    }
                    Err(fallback) => Err(CaptureError::Backend(format!(
                        "DMABuf pipeline failed ({primary}); CPU fallback failed ({fallback})"
                    ))),
                }
            }
            Err(err) => Err(err),
        }
    }

    fn next_frame(&mut self) -> Result<Option<CapturedFrame>, CaptureError> {
        if let (Some(interval), Some(last_emit)) = (self.min_frame_interval(), self.last_emit)
            && last_emit.elapsed() < interval
        {
            return Ok(None);
        }

        let Some(appsink) = &self.appsink else {
            return Ok(None);
        };
        let Some(sample) = appsink.try_pull_sample(gst::ClockTime::from_mseconds(0)) else {
            return Ok(None);
        };

        let mut frame = match sample_to_frame(&sample) {
            Ok(frame) => frame,
            Err(err)
                if self.config.use_dmabuf_caps()
                    && should_restart_cpu_fallback_after_frame_error(&err) =>
            {
                self.restart_with_cpu_fallback(&err)?;
                return Ok(None);
            }
            Err(err) => return Err(err),
        };
        if let Some(crop) = self.config.crop {
            frame = crop_frame(frame, crop)?;
        }
        self.last_emit = Some(Instant::now());
        Ok(Some(frame))
    }
}

fn start_pipeline(
    config: &GStreamerPipeWireConfig,
) -> Result<(gst::Pipeline, gst_app::AppSink), CaptureError> {
    use gst::prelude::*;

    let description = config.appsink_pipeline_description()?;
    let element =
        gst::parse::launch(&description).map_err(|err| CaptureError::Pipeline(err.to_string()))?;
    let pipeline =
        element
            .downcast::<gst::Pipeline>()
            .map_err(|element| CaptureError::WrongElementType {
                name: "pipeline",
                actual: element.type_().name().to_string(),
            })?;
    let appsink = pipeline
        .by_name("frames")
        .ok_or(CaptureError::MissingElement("frames"))?
        .downcast::<gst_app::AppSink>()
        .map_err(|element| CaptureError::WrongElementType {
            name: "frames",
            actual: element.type_().name().to_string(),
        })?;

    if let Err(err) = pipeline.set_state(gst::State::Playing) {
        let _ = pipeline.set_state(gst::State::Null);
        return Err(CaptureError::State(format!("{err:?}")));
    }

    Ok((pipeline, appsink))
}

impl GStreamerPipeWireCapture {
    fn min_frame_interval(&self) -> Option<Duration> {
        let fps = self.config.fps_limit?;
        if fps <= 0.0 || !fps.is_finite() {
            return None;
        }
        Some(Duration::from_secs_f64(1.0 / fps as f64))
    }

    fn restart_with_cpu_fallback(&mut self, primary: &CaptureError) -> Result<(), CaptureError> {
        if let Some(pipeline) = self.pipeline.take() {
            let _ = pipeline.set_state(gst::State::Null);
        }
        self.appsink = None;

        let mut fallback_config = self.config.clone();
        fallback_config.prefer_dmabuf = false;
        match start_pipeline(&fallback_config) {
            Ok((pipeline, appsink)) => {
                self.config = fallback_config;
                self.appsink = Some(appsink);
                self.pipeline = Some(pipeline);
                self.last_emit = None;
                Ok(())
            }
            Err(fallback) => Err(CaptureError::Backend(format!(
                "DMABuf frame failed ({primary}); CPU fallback failed ({fallback})"
            ))),
        }
    }
}

fn sample_to_frame(sample: &gst::Sample) -> Result<CapturedFrame, CaptureError> {
    let caps = sample.caps().ok_or(CaptureError::MissingCaps)?;
    let info = gst_video::VideoInfo::from_caps(caps)
        .map_err(|err| CaptureError::Backend(err.to_string()))?;
    let format = match info.format() {
        gst_video::VideoFormat::Rgba => PixelFormat::Rgba8,
        gst_video::VideoFormat::Bgra => PixelFormat::Bgra8,
        other => return Err(CaptureError::UnsupportedFormat(format!("{other:?}"))),
    };

    let buffer = sample
        .buffer()
        .ok_or_else(|| CaptureError::Backend("sample did not include a buffer".to_string()))?;
    let map = buffer
        .map_readable()
        .map_err(|err| CaptureError::BufferMap(err.to_string()))?;
    let data = map.as_slice().to_vec();
    let stride = info.stride()[0].max(0) as usize;

    Ok(CapturedFrame {
        width: info.width(),
        height: info.height(),
        format,
        stride,
        pts: buffer.pts().map(|pts| Duration::from_nanos(pts.nseconds())),
        data: FrameData::Cpu(data),
    })
}

fn should_restart_cpu_fallback_after_frame_error(err: &CaptureError) -> bool {
    match err {
        CaptureError::UnsupportedFormat(format) => {
            let format = format.to_ascii_lowercase();
            format.contains("dma") || format.contains("drm")
        }
        CaptureError::BufferMap(_) => true,
        _ => false,
    }
}

fn crop_frame(frame: CapturedFrame, crop: [u32; 4]) -> Result<CapturedFrame, CaptureError> {
    let [left, top, width, height] = crop;
    let right = left.checked_add(width);
    let bottom = top.checked_add(height);
    if width == 0
        || height == 0
        || right.is_none_or(|right| right > frame.width)
        || bottom.is_none_or(|bottom| bottom > frame.height)
    {
        return Err(CaptureError::InvalidCrop {
            crop,
            width: frame.width,
            height: frame.height,
        });
    }

    let FrameData::Cpu(data) = frame.data else {
        return Err(CaptureError::Backend(
            "cropping DMABuf frames is not implemented".to_string(),
        ));
    };

    let bytes_per_pixel = 4usize;
    let row_bytes = width as usize * bytes_per_pixel;
    let mut cropped = Vec::with_capacity(row_bytes * height as usize);
    for row in 0..height as usize {
        let src_start = (top as usize + row) * frame.stride + left as usize * bytes_per_pixel;
        let src_end = src_start + row_bytes;
        cropped.extend_from_slice(&data[src_start..src_end]);
    }

    Ok(CapturedFrame {
        width,
        height,
        format: frame.format,
        stride: row_bytes,
        pts: frame.pts,
        data: FrameData::Cpu(cropped),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use magpie_portal::{PortalSourceType, PortalStream};

    #[test]
    fn crops_cpu_frames() {
        let frame = CapturedFrame {
            width: 4,
            height: 3,
            format: PixelFormat::Rgba8,
            stride: 16,
            pts: None,
            data: FrameData::Cpu((0u8..48).collect()),
        };

        let cropped = crop_frame(frame, [1, 1, 2, 2]).unwrap();

        assert_eq!(cropped.width, 2);
        assert_eq!(cropped.height, 2);
        assert_eq!(cropped.stride, 8);
        let FrameData::Cpu(data) = cropped.data else {
            panic!("expected CPU frame");
        };
        assert_eq!(
            data,
            vec![
                20, 21, 22, 23, 24, 25, 26, 27, 36, 37, 38, 39, 40, 41, 42, 43
            ]
        );
    }

    #[test]
    fn rejects_invalid_crop() {
        let frame = CapturedFrame {
            width: 4,
            height: 3,
            format: PixelFormat::Rgba8,
            stride: 16,
            pts: None,
            data: FrameData::Cpu(vec![0; 48]),
        };

        assert!(matches!(
            crop_frame(frame, [3, 2, 2, 2]),
            Err(CaptureError::InvalidCrop { .. })
        ));
    }

    #[test]
    fn pipeline_prefers_dmabuf_when_enabled() {
        let config = test_config(true);

        let description = config.appsink_pipeline_description().unwrap();

        assert!(description.contains("path=42"));
        assert!(!description.contains("target-object=42"));
        assert!(description.contains("video/x-raw(memory:DMABuf),format=DMA_DRM"));
        assert!(!description.contains("videoconvert"));
    }

    #[test]
    fn pipeline_uses_pipewire_serial_when_available() {
        let mut config = test_config(false);
        config.stream.pipewire_serial = Some(9001);

        let description = config.appsink_pipeline_description().unwrap();

        assert!(description.contains("target-object=9001"));
        assert!(!description.contains("path=42"));
    }

    #[test]
    fn pipeline_can_disable_dmabuf_caps() {
        let config = test_config(false);

        let description = config.appsink_pipeline_description().unwrap();

        assert!(!description.contains("memory:DMABuf"));
        assert!(description.contains("video/x-raw ! videoconvert ! video/x-raw,format=RGBA"));
    }

    #[test]
    fn pipeline_uses_cpu_caps_when_crop_is_requested() {
        let mut config = test_config(true);
        config.crop = Some([10, 20, 320, 180]);

        let description = config.appsink_pipeline_description().unwrap();

        assert!(!config.use_dmabuf_caps());
        assert!(!description.contains("memory:DMABuf"));
        assert!(description.contains("video/x-raw ! videoconvert ! video/x-raw,format=RGBA"));
    }

    #[test]
    fn dmabuf_start_failure_reports_cpu_fallback_failure() {
        let mut capture = GStreamerPipeWireCapture::new(GStreamerPipeWireConfig {
            pipewire_fd: 7,
            stream: PortalStream {
                node_id: None,
                pipewire_serial: None,
                mapping_id: None,
                size: Some((640, 360)),
                source_type: PortalSourceType::Window,
            },
            prefer_dmabuf: true,
            fps_limit: None,
            crop: None,
        });

        let err = capture.start().expect_err("missing target should fail");

        assert!(matches!(err, CaptureError::Backend(_)));
        assert!(err.to_string().contains("DMABuf pipeline failed"));
        assert!(err.to_string().contains("CPU fallback failed"));
    }

    #[test]
    fn dmabuf_frame_errors_trigger_cpu_fallback() {
        assert!(should_restart_cpu_fallback_after_frame_error(
            &CaptureError::UnsupportedFormat("DmaDrm".to_string())
        ));
        assert!(should_restart_cpu_fallback_after_frame_error(
            &CaptureError::UnsupportedFormat("DMA_DRM".to_string())
        ));
        assert!(should_restart_cpu_fallback_after_frame_error(
            &CaptureError::BufferMap("memory is not CPU readable".to_string())
        ));
        assert!(!should_restart_cpu_fallback_after_frame_error(
            &CaptureError::UnsupportedFormat("I420".to_string())
        ));
        assert!(!should_restart_cpu_fallback_after_frame_error(
            &CaptureError::MissingCaps
        ));
    }

    fn test_config(prefer_dmabuf: bool) -> GStreamerPipeWireConfig {
        GStreamerPipeWireConfig {
            pipewire_fd: 7,
            stream: PortalStream {
                node_id: Some(42),
                pipewire_serial: None,
                mapping_id: None,
                size: Some((640, 360)),
                source_type: PortalSourceType::Window,
            },
            prefer_dmabuf,
            fps_limit: None,
            crop: None,
        }
    }
}
