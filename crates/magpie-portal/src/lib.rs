use async_trait::async_trait;
use futures_util::StreamExt;
use magpie_core::{CaptureOptions, InputMode, config::CursorMode};
use std::{
    collections::HashMap,
    os::fd::IntoRawFd,
    sync::atomic::{AtomicU64, Ordering},
};
use zbus::{
    Connection, Proxy,
    proxy::SignalStream,
    zvariant::{ObjectPath, OwnedFd, OwnedObjectPath, OwnedValue, Value},
};

const PORTAL_DESTINATION: &str = "org.freedesktop.portal.Desktop";
const PORTAL_PATH: &str = "/org/freedesktop/portal/desktop";
const REMOTE_DESKTOP_IFACE: &str = "org.freedesktop.portal.RemoteDesktop";
const SCREEN_CAST_IFACE: &str = "org.freedesktop.portal.ScreenCast";
const REQUEST_IFACE: &str = "org.freedesktop.portal.Request";

static TOKEN_COUNTER: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, thiserror::Error)]
pub enum PortalError {
    #[error("portal backend is not enabled in this build")]
    BackendDisabled,
    #[error("D-Bus portal error: {0}")]
    Dbus(#[from] zbus::Error),
    #[error("D-Bus variant error: {0}")]
    Variant(#[from] zbus::zvariant::Error),
    #[error("portal request was cancelled or denied with response code {0}")]
    RequestDenied(u32),
    #[error("portal response did not include a session handle")]
    MissingSessionHandle,
    #[error("the selected portal session did not return a PipeWire stream")]
    MissingStream,
    #[error("portal response did not include a PipeWire fd")]
    MissingPipeWireFd,
    #[error("input mode `{0:?}` is not supported by this portal backend")]
    UnsupportedInputMode(InputMode),
    #[error("portal response field `{field}` had an unexpected shape: {message}")]
    UnexpectedField {
        field: &'static str,
        message: String,
    },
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
    pub session_handle: String,
    pub stream: PortalStream,
    pub restore_token: Option<String>,
    pub input_mode: InputMode,
    pub connection: Option<Connection>,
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

    async fn pointer_axis(&self, dx: f64, dy: f64) -> Result<(), PortalError>;

    async fn keyboard_key(&self, keycode: u32, state: KeyState) -> Result<(), PortalError>;
}

#[derive(Debug, Clone)]
pub struct XdgDesktopPortalClient {
    parent_window: String,
    persist_mode: u32,
}

impl Default for XdgDesktopPortalClient {
    fn default() -> Self {
        Self {
            parent_window: String::new(),
            persist_mode: 0,
        }
    }
}

impl XdgDesktopPortalClient {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_parent_window(mut self, parent_window: impl Into<String>) -> Self {
        self.parent_window = parent_window.into();
        self
    }

    pub fn with_persist_mode(mut self, persist_mode: u32) -> Self {
        self.persist_mode = persist_mode;
        self
    }
}

#[async_trait]
impl PortalClient for XdgDesktopPortalClient {
    async fn start_window_session(
        &self,
        capture: &CaptureOptions,
        input_mode: InputMode,
    ) -> Result<PortalSession, PortalError> {
        let connection = Connection::session().await?;
        let screencast = portal_proxy(&connection, SCREEN_CAST_IFACE).await?;

        if matches!(input_mode, InputMode::Disabled) {
            let session_handle = create_screen_cast_session(&connection, &screencast).await?;
            select_window_source(
                &connection,
                &screencast,
                &session_handle,
                capture,
                capture.restore_token.as_deref(),
                self.persist_mode,
            )
            .await?;
            let start = start_screen_cast_session(
                &connection,
                &screencast,
                &session_handle,
                &self.parent_window,
            )
            .await?;
            let stream = select_preferred_stream(start.streams)?;
            let fd = open_pipewire_remote(&screencast, &session_handle).await?;

            let fd: std::os::fd::OwnedFd = fd.into();
            return Ok(PortalSession {
                pipewire_fd: fd.into_raw_fd(),
                session_handle: session_handle.to_string(),
                stream,
                restore_token: start.restore_token,
                input_mode,
                connection: Some(connection),
            });
        }

        let remote = portal_proxy(&connection, REMOTE_DESKTOP_IFACE).await?;
        let session_handle = create_remote_desktop_session(&connection, &remote).await?;
        if matches!(input_mode, InputMode::PortalRemoteDesktop)
            && let Err(err) = select_devices(
                &connection,
                &remote,
                &session_handle,
                capture.restore_token.as_deref(),
                self.persist_mode,
            )
            .await
        {
            if should_retry_devices_without_persistence(&err, self.persist_mode) {
                select_devices(&connection, &remote, &session_handle, None, 0).await?;
            } else {
                return Err(err);
            }
        }
        select_window_source(&connection, &screencast, &session_handle, capture, None, 0).await?;

        let start = start_remote_desktop_session(
            &connection,
            &remote,
            &session_handle,
            &self.parent_window,
        )
        .await?;
        let stream = select_preferred_stream(start.streams)?;
        let fd = open_pipewire_remote(&screencast, &session_handle).await?;

        let fd: std::os::fd::OwnedFd = fd.into();
        Ok(PortalSession {
            pipewire_fd: fd.into_raw_fd(),
            session_handle: session_handle.to_string(),
            stream,
            restore_token: start.restore_token,
            input_mode,
            connection: Some(connection),
        })
    }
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

#[derive(Debug, Clone)]
pub struct XdgRemoteDesktopInput {
    connection: Connection,
    session_handle: OwnedObjectPath,
    stream_node_id: Option<u32>,
}

impl XdgRemoteDesktopInput {
    pub async fn new(session: &PortalSession) -> Result<Self, PortalError> {
        let connection = match &session.connection {
            Some(connection) => connection.clone(),
            None => Connection::session().await?,
        };
        Ok(Self {
            connection,
            session_handle: ObjectPath::try_from(session.session_handle.as_str())?.into(),
            stream_node_id: session.stream.node_id,
        })
    }

    async fn proxy(&self) -> Result<Proxy<'_>, PortalError> {
        portal_proxy(&self.connection, REMOTE_DESKTOP_IFACE).await
    }
}

#[async_trait]
impl PortalInput for XdgRemoteDesktopInput {
    async fn pointer_motion(&self, motion: PointerMotion) -> Result<(), PortalError> {
        let proxy = self.proxy().await?;
        let _: () = proxy
            .call(
                "NotifyPointerMotion",
                &(
                    self.session_handle.clone(),
                    empty_options(),
                    motion.dx,
                    motion.dy,
                ),
            )
            .await?;
        Ok(())
    }

    async fn pointer_position(&self, position: PointerPosition) -> Result<(), PortalError> {
        let stream = self.stream_node_id.ok_or(PortalError::MissingStream)?;
        let proxy = self.proxy().await?;
        let _: () = proxy
            .call(
                "NotifyPointerMotionAbsolute",
                &(
                    self.session_handle.clone(),
                    empty_options(),
                    stream,
                    position.x,
                    position.y,
                ),
            )
            .await?;
        Ok(())
    }

    async fn pointer_button(
        &self,
        button: u32,
        state: PointerButtonState,
    ) -> Result<(), PortalError> {
        let proxy = self.proxy().await?;
        let state = match state {
            PointerButtonState::Released => 0u32,
            PointerButtonState::Pressed => 1u32,
        };
        let _: () = proxy
            .call(
                "NotifyPointerButton",
                &(
                    self.session_handle.clone(),
                    empty_options(),
                    button as i32,
                    state,
                ),
            )
            .await?;
        Ok(())
    }

    async fn pointer_axis(&self, dx: f64, dy: f64) -> Result<(), PortalError> {
        let proxy = self.proxy().await?;
        let _: () = proxy
            .call(
                "NotifyPointerAxis",
                &(self.session_handle.clone(), empty_options(), dx, dy),
            )
            .await?;
        Ok(())
    }

    async fn keyboard_key(&self, keycode: u32, state: KeyState) -> Result<(), PortalError> {
        let proxy = self.proxy().await?;
        let state = match state {
            KeyState::Released => 0u32,
            KeyState::Pressed => 1u32,
        };
        let _: () = proxy
            .call(
                "NotifyKeyboardKeycode",
                &(
                    self.session_handle.clone(),
                    empty_options(),
                    keycode as i32,
                    state,
                ),
            )
            .await?;
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct InputMapper {
    pub source_size: (u32, u32),
    pub source_origin: (u32, u32),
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
        let min_x = self.source_origin.0 as f64;
        let min_y = self.source_origin.1 as f64;
        let max_x = self
            .source_origin
            .0
            .saturating_add(self.source_size.0.saturating_sub(1)) as f64;
        let max_y = self
            .source_origin
            .1
            .saturating_add(self.source_size.1.saturating_sub(1)) as f64;
        PointerPosition {
            x: (min_x + sx).clamp(min_x, max_x),
            y: (min_y + sy).clamp(min_y, max_y),
        }
    }
}

#[derive(Debug)]
struct PortalStartResponse {
    streams: Vec<PortalStream>,
    restore_token: Option<String>,
}

async fn portal_proxy<'a>(
    connection: &'a Connection,
    interface: &'a str,
) -> Result<Proxy<'a>, PortalError> {
    Ok(Proxy::new(connection, PORTAL_DESTINATION, PORTAL_PATH, interface).await?)
}

async fn create_remote_desktop_session(
    connection: &Connection,
    remote: &Proxy<'_>,
) -> Result<OwnedObjectPath, PortalError> {
    let mut options = empty_options();
    let handle_token = next_token("create_request");
    let (request_path, mut signals) = prepare_request_response(connection, &handle_token).await?;
    options.insert("handle_token", Value::from(handle_token));
    options.insert(
        "session_handle_token",
        Value::from(next_token("remote_session")),
    );
    let handle: OwnedObjectPath = remote.call("CreateSession", &(options)).await?;
    let response = wait_prepared_response(connection, &handle, &request_path, &mut signals).await?;
    let session_handle = value_as::<String>(&response.results, "session_handle")?
        .ok_or(PortalError::MissingSessionHandle)?;
    Ok(ObjectPath::try_from(session_handle.as_str())?.into())
}

async fn create_screen_cast_session(
    connection: &Connection,
    screencast: &Proxy<'_>,
) -> Result<OwnedObjectPath, PortalError> {
    let mut options = empty_options();
    let handle_token = next_token("create_request");
    let (request_path, mut signals) = prepare_request_response(connection, &handle_token).await?;
    options.insert("handle_token", Value::from(handle_token));
    options.insert(
        "session_handle_token",
        Value::from(next_token("screencast_session")),
    );
    let handle: OwnedObjectPath = screencast.call("CreateSession", &(options)).await?;
    let response = wait_prepared_response(connection, &handle, &request_path, &mut signals).await?;
    let session_handle = value_as::<String>(&response.results, "session_handle")?
        .ok_or(PortalError::MissingSessionHandle)?;
    Ok(ObjectPath::try_from(session_handle.as_str())?.into())
}

async fn select_devices(
    connection: &Connection,
    remote: &Proxy<'_>,
    session_handle: &OwnedObjectPath,
    restore_token: Option<&str>,
    persist_mode: u32,
) -> Result<(), PortalError> {
    let mut options = empty_options();
    let handle_token = next_token("devices_request");
    let (request_path, mut signals) = prepare_request_response(connection, &handle_token).await?;
    options.insert("handle_token", Value::from(handle_token));
    options.insert("types", Value::from(1u32 | 2u32));
    if persist_mode != 0 {
        options.insert("persist_mode", Value::from(persist_mode));
    }
    if let Some(restore_token) = restore_token.filter(|_| persist_mode != 0) {
        options.insert("restore_token", Value::from(restore_token.to_string()));
    }
    let handle: OwnedObjectPath = remote
        .call("SelectDevices", &(session_handle.clone(), options))
        .await?;
    wait_prepared_response(connection, &handle, &request_path, &mut signals).await?;
    Ok(())
}

fn should_retry_devices_without_persistence(err: &PortalError, persist_mode: u32) -> bool {
    persist_mode != 0
        && err
            .to_string()
            .contains("Remote desktop sessions cannot persist")
}

async fn select_window_source(
    connection: &Connection,
    screencast: &Proxy<'_>,
    session_handle: &OwnedObjectPath,
    capture: &CaptureOptions,
    restore_token: Option<&str>,
    persist_mode: u32,
) -> Result<(), PortalError> {
    let mut options = empty_options();
    let handle_token = next_token("sources_request");
    let (request_path, mut signals) = prepare_request_response(connection, &handle_token).await?;
    options.insert("handle_token", Value::from(handle_token));
    options.insert("types", Value::from(2u32));
    options.insert("multiple", Value::from(false));
    options.insert(
        "cursor_mode",
        Value::from(cursor_mode_flag(&capture.cursor_mode)),
    );
    if let Some(restore_token) = restore_token {
        options.insert("restore_token", Value::from(restore_token.to_string()));
    }
    if persist_mode != 0 {
        options.insert("persist_mode", Value::from(persist_mode));
    }
    let handle: OwnedObjectPath = screencast
        .call("SelectSources", &(session_handle.clone(), options))
        .await?;
    wait_prepared_response(connection, &handle, &request_path, &mut signals).await?;
    Ok(())
}

async fn start_remote_desktop_session(
    connection: &Connection,
    remote: &Proxy<'_>,
    session_handle: &OwnedObjectPath,
    parent_window: &str,
) -> Result<PortalStartResponse, PortalError> {
    let mut options = empty_options();
    let handle_token = next_token("start_request");
    let (request_path, mut signals) = prepare_request_response(connection, &handle_token).await?;
    options.insert("handle_token", Value::from(handle_token));
    let handle: OwnedObjectPath = remote
        .call(
            "Start",
            &(session_handle.clone(), parent_window.to_string(), options),
        )
        .await?;
    let response = wait_prepared_response(connection, &handle, &request_path, &mut signals).await?;
    let streams =
        value_as::<Vec<(u32, HashMap<String, OwnedValue>)>>(&response.results, "streams")?
            .unwrap_or_default()
            .into_iter()
            .map(stream_from_portal)
            .collect::<Result<Vec<_>, _>>()?;
    let restore_token = value_as::<String>(&response.results, "restore_token")?;
    Ok(PortalStartResponse {
        streams,
        restore_token,
    })
}

async fn start_screen_cast_session(
    connection: &Connection,
    screencast: &Proxy<'_>,
    session_handle: &OwnedObjectPath,
    parent_window: &str,
) -> Result<PortalStartResponse, PortalError> {
    let mut options = empty_options();
    let handle_token = next_token("start_request");
    let (request_path, mut signals) = prepare_request_response(connection, &handle_token).await?;
    options.insert("handle_token", Value::from(handle_token));
    let handle: OwnedObjectPath = screencast
        .call(
            "Start",
            &(session_handle.clone(), parent_window.to_string(), options),
        )
        .await?;
    let response = wait_prepared_response(connection, &handle, &request_path, &mut signals).await?;
    let streams =
        value_as::<Vec<(u32, HashMap<String, OwnedValue>)>>(&response.results, "streams")?
            .unwrap_or_default()
            .into_iter()
            .map(stream_from_portal)
            .collect::<Result<Vec<_>, _>>()?;
    let restore_token = value_as::<String>(&response.results, "restore_token")?;
    Ok(PortalStartResponse {
        streams,
        restore_token,
    })
}

fn select_preferred_stream(streams: Vec<PortalStream>) -> Result<PortalStream, PortalError> {
    streams
        .iter()
        .find(|stream| stream.source_type == PortalSourceType::Window)
        .cloned()
        .or_else(|| streams.first().cloned())
        .ok_or(PortalError::MissingStream)
}

async fn open_pipewire_remote(
    screencast: &Proxy<'_>,
    session_handle: &OwnedObjectPath,
) -> Result<OwnedFd, PortalError> {
    let fd: OwnedFd = screencast
        .call(
            "OpenPipeWireRemote",
            &(session_handle.clone(), empty_options()),
        )
        .await?;
    Ok(fd)
}

struct RequestResponse {
    results: HashMap<String, OwnedValue>,
}

async fn prepare_request_response(
    connection: &Connection,
    handle_token: &str,
) -> Result<(OwnedObjectPath, SignalStream<'static>), PortalError> {
    let request_path = request_path_for_token(connection, handle_token)?;
    let request = Proxy::new(
        connection,
        PORTAL_DESTINATION,
        request_path.as_str(),
        REQUEST_IFACE,
    )
    .await?;
    let signals = request.receive_signal("Response").await?;
    Ok((request_path, signals))
}

async fn wait_prepared_response(
    connection: &Connection,
    handle: &OwnedObjectPath,
    expected_handle: &OwnedObjectPath,
    signals: &mut SignalStream<'_>,
) -> Result<RequestResponse, PortalError> {
    if handle.as_str() != expected_handle.as_str() {
        return wait_response(connection, handle).await;
    }

    response_from_signals(signals).await
}

async fn wait_response(
    connection: &Connection,
    handle: &OwnedObjectPath,
) -> Result<RequestResponse, PortalError> {
    let request = Proxy::new(
        connection,
        PORTAL_DESTINATION,
        handle.as_str(),
        REQUEST_IFACE,
    )
    .await?;
    let mut signals = request.receive_signal("Response").await?;
    response_from_signals(&mut signals).await
}

async fn response_from_signals(
    signals: &mut SignalStream<'_>,
) -> Result<RequestResponse, PortalError> {
    let message = signals
        .next()
        .await
        .ok_or_else(|| PortalError::Request("portal request signal stream ended".to_string()))?;
    let (response, results): (u32, HashMap<String, OwnedValue>) = message.body().deserialize()?;
    if response != 0 {
        return Err(PortalError::RequestDenied(response));
    }
    Ok(RequestResponse { results })
}

fn request_path_for_token(
    connection: &Connection,
    handle_token: &str,
) -> Result<OwnedObjectPath, PortalError> {
    let sender = connection
        .unique_name()
        .ok_or_else(|| PortalError::Request("D-Bus connection has no unique name".to_string()))?;
    request_path_for_sender(sender.as_str(), handle_token)
}

fn request_path_for_sender(
    sender: &str,
    handle_token: &str,
) -> Result<OwnedObjectPath, PortalError> {
    let sender = sender.trim_start_matches(':').replace('.', "_");
    let path = format!("{PORTAL_PATH}/request/{sender}/{handle_token}");
    Ok(ObjectPath::try_from(path.as_str())?.into())
}

fn stream_from_portal(
    (node_id, props): (u32, HashMap<String, OwnedValue>),
) -> Result<PortalStream, PortalError> {
    let source_type = value_as::<u32>(&props, "source_type")?
        .map(source_type_from_flag)
        .unwrap_or(PortalSourceType::Window);
    let size = value_as::<(i32, i32)>(&props, "size")?.and_then(|(width, height)| {
        if width > 0 && height > 0 {
            Some((width as u32, height as u32))
        } else {
            None
        }
    });
    Ok(PortalStream {
        node_id: Some(node_id),
        pipewire_serial: value_as::<u64>(&props, "pipewire-serial")?,
        mapping_id: value_as::<String>(&props, "mapping_id")?,
        size,
        source_type,
    })
}

fn source_type_from_flag(flag: u32) -> PortalSourceType {
    match flag {
        1 => PortalSourceType::Monitor,
        4 => PortalSourceType::Virtual,
        _ => PortalSourceType::Window,
    }
}

fn cursor_mode_flag(cursor_mode: &CursorMode) -> u32 {
    match cursor_mode {
        CursorMode::Hidden => 1,
        CursorMode::Embedded => 2,
        CursorMode::Metadata => 4,
    }
}

fn empty_options<'a>() -> HashMap<&'a str, Value<'a>> {
    HashMap::new()
}

fn value_as<T>(
    results: &HashMap<String, OwnedValue>,
    key: &'static str,
) -> Result<Option<T>, PortalError>
where
    T: TryFrom<OwnedValue>,
    T::Error: std::fmt::Display,
{
    let Some(value) = results.get(key) else {
        return Ok(None);
    };
    let value = value.try_clone()?;
    T::try_from(value)
        .map(Some)
        .map_err(|err| PortalError::UnexpectedField {
            field: key,
            message: err.to_string(),
        })
}

fn next_token(prefix: &str) -> String {
    let value = TOKEN_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("magpie_{prefix}_{value}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_destination_points_to_source_extent() {
        let mapper = InputMapper {
            source_size: (100, 50),
            source_origin: (0, 0),
            dest_size: (200, 100),
        };

        let origin = mapper.dest_to_source(PointerPosition { x: 0.0, y: 0.0 });
        let end = mapper.dest_to_source(PointerPosition { x: 199.0, y: 99.0 });

        assert_eq!((origin.x, origin.y), (0.0, 0.0));
        assert_eq!((end.x, end.y), (99.0, 49.0));
    }

    #[test]
    fn applies_source_origin_for_cropped_input() {
        let mapper = InputMapper {
            source_size: (100, 50),
            source_origin: (10, 20),
            dest_size: (200, 100),
        };

        let origin = mapper.dest_to_source(PointerPosition { x: -5.0, y: -5.0 });
        let end = mapper.dest_to_source(PointerPosition { x: 205.0, y: 105.0 });

        assert_eq!((origin.x, origin.y), (10.0, 20.0));
        assert_eq!((end.x, end.y), (109.0, 69.0));
    }

    #[test]
    fn parses_portal_stream_metadata() {
        let props = HashMap::from([
            ("source_type".to_string(), owned(2u32)),
            ("pipewire-serial".to_string(), owned(99u64)),
            ("mapping_id".to_string(), owned("window-1".to_string())),
            ("size".to_string(), owned((1920i32, 1080i32))),
        ]);

        let stream = stream_from_portal((42, props)).expect("stream should parse");

        assert_eq!(stream.node_id, Some(42));
        assert_eq!(stream.pipewire_serial, Some(99));
        assert_eq!(stream.mapping_id.as_deref(), Some("window-1"));
        assert_eq!(stream.size, Some((1920, 1080)));
        assert_eq!(stream.source_type, PortalSourceType::Window);
        assert_eq!(stream.target_object().as_deref(), Some("99"));
    }

    #[test]
    fn selects_window_stream_before_other_sources() {
        let monitor = PortalStream {
            node_id: Some(1),
            pipewire_serial: None,
            mapping_id: None,
            size: Some((1920, 1080)),
            source_type: PortalSourceType::Monitor,
        };
        let window = PortalStream {
            node_id: Some(2),
            pipewire_serial: Some(200),
            mapping_id: None,
            size: Some((1280, 720)),
            source_type: PortalSourceType::Window,
        };
        let virtual_source = PortalStream {
            node_id: Some(3),
            pipewire_serial: None,
            mapping_id: None,
            size: Some((800, 600)),
            source_type: PortalSourceType::Virtual,
        };

        let selected =
            select_preferred_stream(vec![monitor, virtual_source, window]).expect("stream exists");

        assert_eq!(selected.source_type, PortalSourceType::Window);
        assert_eq!(selected.node_id, Some(2));
        assert_eq!(selected.target_object().as_deref(), Some("200"));
    }

    #[test]
    fn builds_request_path_from_sender_and_token() {
        let path = request_path_for_sender(":1.234", "magpie_start_request_9")
            .expect("request path should be valid");

        assert_eq!(
            path.as_str(),
            "/org/freedesktop/portal/desktop/request/1_234/magpie_start_request_9"
        );
    }

    #[test]
    fn retries_remote_desktop_devices_when_persistence_is_rejected() {
        let err = PortalError::Request("Remote desktop sessions cannot persist".to_string());

        assert!(should_retry_devices_without_persistence(&err, 2));
        assert!(!should_retry_devices_without_persistence(&err, 0));
    }

    #[test]
    fn does_not_retry_unrelated_device_selection_errors() {
        let err = PortalError::Request("permission denied".to_string());

        assert!(!should_retry_devices_without_persistence(&err, 2));
    }

    #[test]
    fn remote_desktop_client_defaults_to_non_persistent_input() {
        let client = XdgDesktopPortalClient::default();

        assert_eq!(client.persist_mode, 0);
    }

    fn owned(value: impl Into<Value<'static>>) -> OwnedValue {
        OwnedValue::try_from(value.into()).expect("test value should be owned")
    }
}
