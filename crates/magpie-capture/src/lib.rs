use gst::prelude::*;
use magpie_portal::PortalStream;
use std::time::Duration;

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
}

impl GStreamerPipeWireConfig {
    pub fn target_object(&self) -> Result<String, CaptureError> {
        self.stream
            .target_object()
            .ok_or(CaptureError::MissingTarget)
    }

    pub fn appsink_pipeline_description(&self) -> Result<String, CaptureError> {
        let target = self.target_object()?;
        let memory_caps = if self.prefer_dmabuf {
            "video/x-raw(memory:DMABuf),format=DMA_DRM; video/x-raw,format=RGBA"
        } else {
            "video/x-raw,format=RGBA"
        };
        Ok(format!(
            "pipewiresrc fd={} target-object={} do-timestamp=true ! queue max-size-buffers=2 leaky=downstream ! {} ! videoconvert ! video/x-raw,format=RGBA ! appsink name=frames sync=false max-buffers=2 drop=true",
            self.pipewire_fd, target, memory_caps
        ))
    }
}

pub struct GStreamerPipeWireCapture {
    pub config: GStreamerPipeWireConfig,
    pipeline: Option<gst::Pipeline>,
    appsink: Option<gst_app::AppSink>,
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
        use gst::prelude::*;

        gst::init().map_err(|err| CaptureError::GstInit(err.to_string()))?;

        let description = self.config.appsink_pipeline_description()?;
        let element = gst::parse::launch(&description)
            .map_err(|err| CaptureError::Pipeline(err.to_string()))?;
        let pipeline = element.downcast::<gst::Pipeline>().map_err(|element| {
            CaptureError::WrongElementType {
                name: "pipeline",
                actual: element.type_().name().to_string(),
            }
        })?;
        let appsink = pipeline
            .by_name("frames")
            .ok_or(CaptureError::MissingElement("frames"))?
            .downcast::<gst_app::AppSink>()
            .map_err(|element| CaptureError::WrongElementType {
                name: "frames",
                actual: element.type_().name().to_string(),
            })?;

        pipeline
            .set_state(gst::State::Playing)
            .map_err(|err| CaptureError::State(format!("{err:?}")))?;

        self.appsink = Some(appsink);
        self.pipeline = Some(pipeline);
        Ok(())
    }

    fn next_frame(&mut self) -> Result<Option<CapturedFrame>, CaptureError> {
        let Some(appsink) = &self.appsink else {
            return Ok(None);
        };
        let Some(sample) = appsink.try_pull_sample(gst::ClockTime::from_mseconds(0)) else {
            return Ok(None);
        };

        sample_to_frame(&sample).map(Some)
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
