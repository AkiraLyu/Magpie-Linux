use async_trait::async_trait;
use magpie_core::{CaptureOptions, InputMode};

#[derive(Debug, thiserror::Error)]
pub enum PortalError {
    #[error("portal backend is not enabled in this build")]
    BackendDisabled,
    #[error("the selected portal session did not return a PipeWire stream")]
    MissingStream,
    #[error("input mode `{0:?}` is not supported by this portal backend")]
    UnsupportedInputMode(InputMode),
    #[error("portal request failed: {0}")]
    Request(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PortalSourceType {
    Monitor,
    Window,
    Virtual,
}

#[derive(Debug, Clone)]
pub struct PortalStream {
    pub node_id: Option<u32>,
    pub pipewire_serial: Option<u64>,
    pub mapping_id: Option<String>,
    pub size: Option<(u32, u32)>,
    pub source_type: PortalSourceType,
}

impl PortalStream {
    pub fn target_object(&self) -> Option<String> {
        self.pipewire_serial
            .map(|serial| serial.to_string())
            .or_else(|| self.node_id.map(|node| node.to_string()))
    }
}

#[derive(Debug, Clone)]
pub struct PortalSession {
    pub pipewire_fd: i32,
    pub stream: PortalStream,
    pub restore_token: Option<String>,
    pub input_mode: InputMode,
}

#[derive(Debug, Clone, Copy)]
pub struct PointerMotion {
    pub dx: f64,
    pub dy: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct PointerPosition {
    pub x: f64,
    pub y: f64,
}

#[derive(Debug, Clone, Copy)]
pub enum PointerButtonState {
    Pressed,
    Released,
}

#[derive(Debug, Clone, Copy)]
pub enum KeyState {
    Pressed,
    Released,
}

#[async_trait]
pub trait PortalClient: Send + Sync {
    async fn start_window_session(
        &self,
        capture: &CaptureOptions,
        input_mode: InputMode,
    ) -> Result<PortalSession, PortalError>;
}

#[async_trait]
pub trait PortalInput: Send + Sync {
    async fn pointer_motion(&self, motion: PointerMotion) -> Result<(), PortalError>;

    async fn pointer_position(&self, position: PointerPosition) -> Result<(), PortalError>;

    async fn pointer_button(
        &self,
        button: u32,
        state: PointerButtonState,
    ) -> Result<(), PortalError>;

    async fn keyboard_key(&self, keycode: u32, state: KeyState) -> Result<(), PortalError>;
}

#[derive(Debug, Default)]
pub struct DisabledPortalClient;

#[async_trait]
impl PortalClient for DisabledPortalClient {
    async fn start_window_session(
        &self,
        _capture: &CaptureOptions,
        _input_mode: InputMode,
    ) -> Result<PortalSession, PortalError> {
        Err(PortalError::BackendDisabled)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct InputMapper {
    pub source_size: (u32, u32),
    pub dest_size: (u32, u32),
}

impl InputMapper {
    pub fn dest_to_source(&self, point: PointerPosition) -> PointerPosition {
        let sx = if self.dest_size.0 <= 1 {
            0.0
        } else {
            point.x / (self.dest_size.0 - 1) as f64 * (self.source_size.0.saturating_sub(1)) as f64
        };
        let sy = if self.dest_size.1 <= 1 {
            0.0
        } else {
            point.y / (self.dest_size.1 - 1) as f64 * (self.source_size.1.saturating_sub(1)) as f64
        };
        PointerPosition {
            x: sx.clamp(0.0, self.source_size.0.saturating_sub(1) as f64),
            y: sy.clamp(0.0, self.source_size.1.saturating_sub(1) as f64),
        }
    }
}
