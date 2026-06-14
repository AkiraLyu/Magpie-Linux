use anyhow::{Context, Result, bail};
use magpie_capture::{
    CaptureSource, CapturedFrame, FrameData, GStreamerPipeWireCapture, GStreamerPipeWireConfig,
    PixelFormat,
};
use magpie_core::{
    CaptureOptions, CaptureSourcePolicy, CursorMode, EffectGraphSize, EffectLibrary, EffectOption,
    InputMode,
};
use magpie_portal::{
    InputMapper, KeyState, PointerButtonState, PointerPosition, PortalClient, PortalInput,
    PortalSession, PortalSourceType, PortalStream, XdgDesktopPortalClient, XdgRemoteDesktopInput,
};
use magpie_render::{
    AppendBicubic, CompiledEffectGraph, CpuFrame, CpuFrameFormat, DxcCompiler, EffectGraph,
    OffscreenRgbaImage, PresenterButtonState, PresenterFilter, PresenterInputEvent,
    PresenterMouseButton, PresenterOptions, PresenterWindowMode, RenderError,
    create_compute_pipelines, render_compiled_effect_graph_to_buffer, request_headless_device,
    run_cpu_frame_presenter_with_input,
};
use std::{
    collections::HashSet,
    fmt, fs,
    path::PathBuf,
    sync::{Arc, Mutex},
    thread,
    time::{Duration, Instant},
};
use tokio::{sync::mpsc, time::timeout};

#[derive(Debug, Clone)]
pub struct ScaleSessionRequest {
    pub capture: CaptureOptions,
    pub input_mode: InputMode,
    pub effects: Vec<EffectOption>,
    pub library: EffectLibrary,
    pub target_size: EffectGraphSize,
    pub input_size_hint: EffectGraphSize,
    pub dxc: PathBuf,
    pub validate_pipelines: bool,
    pub portal_timeout: Option<Duration>,
    pub capture_timeout: Duration,
    pub stats_interval: Option<Duration>,
    pub window_title: String,
    pub window_mode: PresenterWindowMode,
    pub screenshot_dir: Option<PathBuf>,
    pub screenshot_on_start: bool,
    pub mode: ScaleSessionMode,
}

#[derive(Debug, Clone)]
pub struct ScalePlanRequest {
    pub effects: Vec<EffectOption>,
    pub library: EffectLibrary,
    pub input_size: EffectGraphSize,
    pub target_size: EffectGraphSize,
    pub dxc: PathBuf,
    pub compile_effects: bool,
    pub validate_pipelines: bool,
}

#[derive(Debug)]
pub struct ScalePlan {
    pub graph: EffectGraph,
    pub summary: ScalingPlanSummary,
    pub presenter_filter: PresenterFilter,
    pub compiled_graph: Option<CompiledEffectGraph>,
    pub compiled_summary: Option<CompiledGraphSummary>,
    pub pipeline_validation: Option<PipelineValidationSummary>,
}

#[derive(Debug, Clone)]
pub enum ScaleSessionMode {
    Present,
    CaptureFrame,
    RenderFrame,
    CaptureSmoke { frame_count: u32 },
}

#[derive(Debug)]
pub enum ScaleSessionOutcome {
    Presented,
    CapturedFrame(CapturedFrame),
    RenderedFrame(OffscreenRgbaImage),
    SmokeCaptured { frames: u32 },
}

#[derive(Debug, Clone)]
pub enum ScaleSessionEvent {
    InputFallback {
        reason: String,
    },
    InputForwardingEnabled,
    PortalSession(PortalSessionSummary),
    NonWindowSource {
        source_type: PortalSourceType,
    },
    GStreamerPipeline(String),
    CaptureFrame {
        index: u32,
        frame: CapturedFrameSummary,
    },
    ScalingPlan(ScalingPlanSummary),
    PresenterFilter(PresenterFilter),
    CompiledGraph(CompiledGraphSummary),
    ValidatedPipelines(PipelineValidationSummary),
}

#[derive(Debug, Clone)]
pub struct PortalSessionSummary {
    pub session_handle: String,
    pub stream: PortalStreamSummary,
    pub restore_token: Option<String>,
    pub input_mode: InputMode,
}

#[derive(Debug, Clone)]
pub struct PortalStreamSummary {
    pub node_id: Option<u32>,
    pub pipewire_serial: Option<u64>,
    pub size: Option<(u32, u32)>,
    pub mapping_id: Option<String>,
    pub source_type: PortalSourceType,
}

#[derive(Debug, Clone)]
pub struct CapturedFrameSummary {
    pub width: u32,
    pub height: u32,
    pub format: PixelFormat,
    pub stride: usize,
    pub memory: CapturedFrameMemory,
    pub pts: Option<Duration>,
}

#[derive(Debug, Clone)]
pub enum CapturedFrameMemory {
    Cpu {
        bytes: usize,
    },
    DmaBuf {
        fd: i32,
        offset: u32,
        stride: u32,
        modifier: Option<u64>,
    },
}

#[derive(Debug, Clone)]
pub struct ScalingPlanSummary {
    pub input_size: EffectGraphSize,
    pub nodes: Vec<ScalingPlanNodeSummary>,
}

#[derive(Debug, Clone)]
pub struct ScalingPlanNodeSummary {
    pub index: usize,
    pub name: String,
    pub appended: bool,
    pub input_size: EffectGraphSize,
    pub output_size: EffectGraphSize,
}

#[derive(Debug, Clone)]
pub struct CompiledGraphSummary {
    pub label: String,
    pub nodes: usize,
    pub passes: usize,
    pub spirv_bytes: usize,
}

#[derive(Debug, Clone)]
pub struct PipelineValidationSummary {
    pub nodes: usize,
    pub passes: usize,
}

pub async fn run_scale_session(
    request: ScaleSessionRequest,
    mut events: impl FnMut(ScaleSessionEvent) -> Result<()>,
) -> Result<ScaleSessionOutcome> {
    let portal = XdgDesktopPortalClient::new();
    run_scale_session_with_portal(request, &portal, &mut events).await
}

pub fn plan_scale_effects(request: &ScalePlanRequest) -> Result<ScalePlan> {
    let graph = build_effect_graph(
        &request.library,
        &request.effects,
        request.input_size,
        request.target_size,
    )?;
    let summary = scaling_plan_summary(request.input_size, &graph);
    let presenter_filter = presenter_filter_for_graph(&graph);

    let should_compile = request.compile_effects || request.validate_pipelines;
    let compiled_graph = if should_compile {
        let compiler = effect_graph_compiler(&request.library, &request.dxc)?;
        Some(compile_graph_with_compiler(&compiler, &graph)?)
    } else {
        None
    };
    let compiled_summary = compiled_graph
        .as_ref()
        .map(|graph| compiled_graph_summary("compiled graph", graph));
    let pipeline_validation = if request.validate_pipelines {
        Some(validate_compiled_graph(compiled_graph.as_ref().expect(
            "compiled graph is present when validation is requested",
        ))?)
    } else {
        None
    };

    Ok(ScalePlan {
        graph,
        summary,
        presenter_filter,
        compiled_graph,
        compiled_summary,
        pipeline_validation,
    })
}

pub async fn run_scale_session_with_portal<P>(
    request: ScaleSessionRequest,
    portal: &P,
    events: &mut impl FnMut(ScaleSessionEvent) -> Result<()>,
) -> Result<ScaleSessionOutcome>
where
    P: PortalClient,
{
    let session_future = start_portal_session_with_input_fallback(
        portal,
        &request.capture,
        request.input_mode.clone(),
        events,
    );
    let session = if let Some(portal_timeout) = request.portal_timeout {
        timeout(portal_timeout, session_future)
            .await
            .map_err(|_| {
                anyhow::anyhow!(
                    "portal session did not complete within {}ms",
                    portal_timeout.as_millis()
                )
            })??
    } else {
        session_future.await?
    };
    events(ScaleSessionEvent::PortalSession((&session).into()))?;
    if session.stream.source_type != PortalSourceType::Window {
        events(ScaleSessionEvent::NonWindowSource {
            source_type: session.stream.source_type,
        })?;
    }
    enforce_capture_source_policy(&session.stream, request.capture.source_policy)?;

    let stream_size = session.stream.size;
    validate_capture_region(stream_size, request.capture.crop)?;
    let (_, source_origin) =
        capture_source_region(stream_size, request.capture.crop, request.input_size_hint);

    let gst = GStreamerPipeWireConfig {
        pipewire_fd: session.pipewire_fd,
        stream: session.stream.clone(),
        prefer_dmabuf: request.capture.prefer_dmabuf,
        fps_limit: request.capture.fps_limit,
        crop: request.capture.crop,
    };
    events(ScaleSessionEvent::GStreamerPipeline(
        gst.appsink_pipeline_description()?,
    ))?;

    match request.mode {
        ScaleSessionMode::CaptureFrame => {
            let (_capture, frame) = start_capture_with_first_frame(
                GStreamerPipeWireCapture::new(gst),
                request.capture_timeout,
            )?;
            events(ScaleSessionEvent::CaptureFrame {
                index: 1,
                frame: (&frame).into(),
            })?;
            Ok(ScaleSessionOutcome::CapturedFrame(frame))
        }
        ScaleSessionMode::RenderFrame => {
            let (_capture, frame) = start_capture_with_first_frame(
                GStreamerPipeWireCapture::new(gst),
                request.capture_timeout,
            )?;
            events(ScaleSessionEvent::CaptureFrame {
                index: 1,
                frame: (&frame).into(),
            })?;
            let image = render_captured_frame(&request, frame, events)?;
            Ok(ScaleSessionOutcome::RenderedFrame(image))
        }
        ScaleSessionMode::CaptureSmoke { frame_count } => {
            run_capture_smoke(
                GStreamerPipeWireCapture::new(gst),
                frame_count,
                request.capture_timeout,
                events,
            )?;
            Ok(ScaleSessionOutcome::SmokeCaptured {
                frames: frame_count,
            })
        }
        ScaleSessionMode::Present => {
            run_present_session(request, session, gst, source_origin, events).await?;
            Ok(ScaleSessionOutcome::Presented)
        }
    }
}

fn enforce_capture_source_policy(
    stream: &PortalStream,
    source_policy: CaptureSourcePolicy,
) -> Result<()> {
    if matches!(source_policy, CaptureSourcePolicy::WindowRequired)
        && stream.source_type != PortalSourceType::Window
    {
        bail!(
            "portal returned a {:?} stream while a Window stream is required",
            stream.source_type
        );
    }
    Ok(())
}

async fn start_portal_session_with_input_fallback<P>(
    portal: &P,
    capture: &CaptureOptions,
    input_mode: InputMode,
    events: &mut impl FnMut(ScaleSessionEvent) -> Result<()>,
) -> Result<PortalSession>
where
    P: PortalClient,
{
    match portal
        .start_window_session(capture, input_mode.clone())
        .await
    {
        Ok(session) => Ok(session),
        Err(err) if matches!(input_mode, InputMode::PortalRemoteDesktop) => {
            let reason = err.to_string();
            events(ScaleSessionEvent::InputFallback {
                reason: reason.clone(),
            })?;
            portal
                .start_window_session(capture, InputMode::Disabled)
                .await
                .with_context(|| {
                    format!("starting portal capture-only session after input fallback: {reason}")
                })
        }
        Err(err) => Err(err).context("starting portal capture session"),
    }
}

async fn run_present_session(
    request: ScaleSessionRequest,
    session: PortalSession,
    gst: GStreamerPipeWireConfig,
    source_origin: (u32, u32),
    events: &mut impl FnMut(ScaleSessionEvent) -> Result<()>,
) -> Result<()> {
    let (capture, first_frame) = start_capture_with_first_frame(
        GStreamerPipeWireCapture::new(gst),
        request.capture_timeout,
    )?;
    events(ScaleSessionEvent::CaptureFrame {
        index: 1,
        frame: (&first_frame).into(),
    })?;

    let frame_source_size = (first_frame.width, first_frame.height);
    let graph_input_size = EffectGraphSize::new(first_frame.width, first_frame.height);
    let graph = build_effect_graph(
        &request.library,
        &request.effects,
        graph_input_size,
        request.target_size,
    )?;
    events(ScaleSessionEvent::ScalingPlan(scaling_plan_summary(
        graph_input_size,
        &graph,
    )))?;
    let presenter_filter = presenter_filter_for_graph(&graph);
    events(ScaleSessionEvent::PresenterFilter(presenter_filter))?;

    let graph_compiler = effect_graph_compiler(&request.library, &request.dxc)?;
    let compiled_graph = compile_graph_with_compiler(&graph_compiler, &graph)?;
    events(ScaleSessionEvent::CompiledGraph(compiled_graph_summary(
        "compiled graph",
        &compiled_graph,
    )))?;

    if request.validate_pipelines {
        events(ScaleSessionEvent::ValidatedPipelines(
            validate_compiled_graph(&compiled_graph)?,
        ))?;
    }

    let input_source_size =
        input_mapper_source_size(session.stream.size, request.capture.crop, frame_source_size);
    let update_input_source_size =
        input_mapper_tracks_captured_frames(session.stream.size, request.capture.crop);
    let input_mapper = Arc::new(Mutex::new(InputMapper {
        source_size: input_source_size,
        source_origin,
        dest_size: (graph.final_size.width, graph.final_size.height),
    }));
    let input_tx = if matches!(session.input_mode, InputMode::PortalRemoteDesktop) {
        let tx = start_input_forwarder(&session, input_mapper.clone())
            .await
            .context("starting portal input forwarder")?;
        events(ScaleSessionEvent::InputForwardingEnabled)?;
        Some(tx)
    } else {
        None
    };
    let input_mapper = input_tx.as_ref().map(|_| RuntimeInputMapper {
        mapper: input_mapper,
        update_source_size_from_frames: update_input_source_size,
    });

    let draw_software_cursor = !matches!(request.capture.cursor_mode, CursorMode::Embedded);
    let presenter_options = PresenterOptions::new(request.window_title, graph.final_size)
        .with_filter(presenter_filter)
        .with_software_cursor(draw_software_cursor)
        .with_window_mode(request.window_mode)
        .with_effect_graph(compiled_graph)
        .with_effect_graph_builder(runtime_effect_graph_builder(
            request.library,
            request.effects,
            graph_compiler,
        ));
    let presenter_options = if let Some(screenshot_dir) = request.screenshot_dir {
        presenter_options.with_screenshot_dir(screenshot_dir)
    } else {
        presenter_options
    }
    .with_screenshot_on_start(request.screenshot_on_start);

    run_presenter(
        capture,
        Some(first_frame),
        presenter_options,
        input_tx,
        input_mapper,
        request.stats_interval,
    )
}

fn build_effect_graph(
    library: &EffectLibrary,
    effects: &[EffectOption],
    input_size: EffectGraphSize,
    target_size: EffectGraphSize,
) -> Result<EffectGraph> {
    EffectGraph::build(
        library,
        effects,
        input_size,
        target_size,
        AppendBicubic::WindowedFill,
    )
    .map_err(Into::into)
}

fn effect_graph_compiler(library: &EffectLibrary, dxc: &std::path::Path) -> Result<DxcCompiler> {
    Ok(DxcCompiler::new(dxc.to_path_buf())
        .with_include_dirs(collect_include_dirs(library.effects_dir())?))
}

fn collect_include_dirs(root: &std::path::Path) -> Result<Vec<PathBuf>> {
    fn visit(path: &std::path::Path, dirs: &mut Vec<PathBuf>) -> Result<()> {
        dirs.push(path.to_path_buf());
        for entry in fs::read_dir(path).with_context(|| format!("reading {}", path.display()))? {
            let entry = entry?;
            let file_type = entry.file_type()?;
            if file_type.is_dir() {
                visit(&entry.path(), dirs)?;
            }
        }
        Ok(())
    }

    let mut dirs = Vec::new();
    visit(root, &mut dirs)?;
    Ok(dirs)
}

fn compile_graph_with_compiler(
    compiler: &DxcCompiler,
    graph: &EffectGraph,
) -> std::result::Result<CompiledEffectGraph, RenderError> {
    compiler.compile_graph(graph)
}

fn runtime_effect_graph_builder(
    library: EffectLibrary,
    effects: Vec<EffectOption>,
    compiler: DxcCompiler,
) -> impl Fn(EffectGraphSize, EffectGraphSize) -> std::result::Result<CompiledEffectGraph, RenderError>
+ Send
+ Sync
+ 'static {
    move |input_size, target_size| {
        let graph = EffectGraph::build(
            &library,
            &effects,
            input_size,
            target_size,
            AppendBicubic::WindowedFill,
        )?;
        compiler.compile_graph(&graph)
    }
}

fn validate_compiled_graph(
    compiled_graph: &CompiledEffectGraph,
) -> Result<PipelineValidationSummary> {
    let (device, _queue) = request_headless_device()?;
    let pipelines = create_compute_pipelines(&device, compiled_graph)?;
    Ok(PipelineValidationSummary {
        nodes: pipelines.nodes.len(),
        passes: pipelines.pass_count(),
    })
}

fn presenter_filter_for_graph(graph: &EffectGraph) -> PresenterFilter {
    if graph
        .nodes
        .last()
        .map(|node| node.option.name.eq_ignore_ascii_case("Bicubic"))
        .unwrap_or(false)
    {
        return PresenterFilter::Bicubic;
    }

    if graph.nodes.len() == 1 && graph.nodes[0].option.name.eq_ignore_ascii_case("Nearest") {
        return PresenterFilter::Nearest;
    }

    PresenterFilter::Linear
}

fn validate_capture_region(stream_size: Option<(u32, u32)>, crop: Option<[u32; 4]>) -> Result<()> {
    let (Some((stream_width, stream_height)), Some([left, top, width, height])) =
        (stream_size, crop)
    else {
        return Ok(());
    };
    let right = left.checked_add(width);
    let bottom = top.checked_add(height);
    if right.is_none_or(|right| right > stream_width)
        || bottom.is_none_or(|bottom| bottom > stream_height)
    {
        bail!(
            "crop left={left} top={top} width={width} height={height} exceeds portal stream {stream_width}x{stream_height}"
        );
    }
    Ok(())
}

fn capture_source_region(
    stream_size: Option<(u32, u32)>,
    crop: Option<[u32; 4]>,
    fallback: EffectGraphSize,
) -> ((u32, u32), (u32, u32)) {
    if let Some([left, top, width, height]) = crop {
        return ((width, height), (left, top));
    }
    (
        stream_size.unwrap_or((fallback.width, fallback.height)),
        (0, 0),
    )
}

fn run_capture_smoke(
    mut capture: GStreamerPipeWireCapture,
    frame_count: u32,
    timeout: Duration,
    events: &mut impl FnMut(ScaleSessionEvent) -> Result<()>,
) -> Result<()> {
    capture.start().context("starting GStreamer capture")?;
    let deadline = Instant::now() + timeout;
    let mut received = 0u32;

    while received < frame_count && Instant::now() < deadline {
        if let Some(frame) = capture.next_frame().context("pulling captured frame")? {
            received += 1;
            events(ScaleSessionEvent::CaptureFrame {
                index: received,
                frame: (&frame).into(),
            })?;
        } else {
            thread::sleep(Duration::from_millis(8));
        }
    }

    if received < frame_count {
        bail!("captured {received}/{frame_count} frames before timeout");
    }
    Ok(())
}

fn render_captured_frame(
    request: &ScaleSessionRequest,
    frame: CapturedFrame,
    events: &mut impl FnMut(ScaleSessionEvent) -> Result<()>,
) -> Result<OffscreenRgbaImage> {
    let input_size = EffectGraphSize::new(frame.width, frame.height);
    let cpu = captured_frame_to_cpu(frame).map_err(anyhow::Error::msg)?;
    let plan = plan_scale_effects(&ScalePlanRequest {
        effects: request.effects.clone(),
        library: request.library.clone(),
        input_size,
        target_size: request.target_size,
        dxc: request.dxc.clone(),
        compile_effects: true,
        validate_pipelines: request.validate_pipelines,
    })?;
    events(ScaleSessionEvent::ScalingPlan(plan.summary.clone()))?;
    events(ScaleSessionEvent::PresenterFilter(plan.presenter_filter))?;
    if let Some(summary) = plan.compiled_summary.clone() {
        events(ScaleSessionEvent::CompiledGraph(summary))?;
    }
    if let Some(summary) = plan.pipeline_validation.clone() {
        events(ScaleSessionEvent::ValidatedPipelines(summary))?;
    }
    let compiled_graph = plan
        .compiled_graph
        .ok_or_else(|| anyhow::anyhow!("render-frame mode did not compile an effect graph"))?;
    let output = render_compiled_effect_graph_to_buffer(compiled_graph, &cpu)?;
    output.to_rgba8().map_err(Into::into)
}

fn start_capture_with_first_frame(
    mut capture: GStreamerPipeWireCapture,
    timeout: Duration,
) -> Result<(GStreamerPipeWireCapture, CapturedFrame)> {
    capture.start().context("starting GStreamer capture")?;
    let first_frame = wait_for_captured_frame(&mut capture, timeout)?;
    Ok((capture, first_frame))
}

fn wait_for_captured_frame(
    capture: &mut GStreamerPipeWireCapture,
    timeout: Duration,
) -> Result<CapturedFrame> {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if let Some(frame) = capture.next_frame().context("pulling captured frame")? {
            return Ok(frame);
        }
        thread::sleep(Duration::from_millis(8));
    }
    bail!("captured no frames before timeout");
}

#[derive(Debug)]
struct CaptureStats {
    interval: Option<Duration>,
    started: Instant,
    last_emit: Instant,
    frames: u64,
    last_emit_frames: u64,
    pts_base: Option<(Duration, Instant)>,
}

impl CaptureStats {
    fn new(interval: Option<Duration>) -> Self {
        let now = Instant::now();
        Self {
            interval,
            started: now,
            last_emit: now,
            frames: 0,
            last_emit_frames: 0,
            pts_base: None,
        }
    }

    fn record(&mut self, frame: &CapturedFrame) {
        self.frames += 1;
        let Some(interval) = self.interval else {
            return;
        };
        let now = Instant::now();
        let since_emit = now.saturating_duration_since(self.last_emit);
        if since_emit < interval {
            return;
        }
        let recent_frames = self.frames.saturating_sub(self.last_emit_frames);
        let recent_fps = recent_frames as f64 / since_emit.as_secs_f64().max(f64::EPSILON);
        let total_elapsed = now
            .saturating_duration_since(self.started)
            .as_secs_f64()
            .max(f64::EPSILON);
        let avg_fps = self.frames as f64 / total_elapsed;
        let latency = frame.pts.map(|pts| {
            let (base_pts, base_instant) = *self.pts_base.get_or_insert((pts, now));
            let elapsed = now.saturating_duration_since(base_instant);
            capture_latency_elapsed(base_pts, pts, elapsed)
        });
        eprintln!(
            "{}",
            capture_stats_line(self.frames, recent_fps, avg_fps, frame, latency)
        );
        self.last_emit = now;
        self.last_emit_frames = self.frames;
    }
}

fn capture_stats_line(
    frames: u64,
    recent_fps: f64,
    avg_fps: f64,
    frame: &CapturedFrame,
    latency: Option<Duration>,
) -> String {
    let latency = latency
        .map(|latency| format!(" latency={}ms", latency.as_millis()))
        .unwrap_or_default();
    format!(
        "stats: frames={} fps={:.1} avg={:.1} last={}{}",
        frames,
        recent_fps,
        avg_fps,
        CapturedFrameSummary::from(frame),
        latency
    )
}

fn capture_latency_elapsed(
    base_pts: Duration,
    frame_pts: Duration,
    elapsed_since_base: Duration,
) -> Duration {
    if let Some(expected_elapsed) = frame_pts.checked_sub(base_pts) {
        elapsed_since_base.saturating_sub(expected_elapsed)
    } else {
        elapsed_since_base + (base_pts - frame_pts)
    }
}

fn run_presenter(
    mut capture: GStreamerPipeWireCapture,
    mut first_frame: Option<CapturedFrame>,
    options: PresenterOptions,
    input_tx: Option<mpsc::UnboundedSender<PresenterInputEvent>>,
    input_mapper: Option<RuntimeInputMapper>,
    stats_interval: Option<Duration>,
) -> Result<()> {
    let mut stats = CaptureStats::new(stats_interval);
    let input_mapper_for_frames = input_mapper.clone();
    let input_mapper_for_events = input_mapper;
    run_cpu_frame_presenter_with_input(
        options,
        move || {
            if let Some(frame) = first_frame.take() {
                record_captured_frame(&mut stats, &input_mapper_for_frames, &frame)?;
                return captured_frame_to_cpu(frame).map(Some);
            }
            match capture.next_frame() {
                Ok(Some(frame)) => {
                    record_captured_frame(&mut stats, &input_mapper_for_frames, &frame)?;
                    captured_frame_to_cpu(frame).map(Some)
                }
                Ok(None) => {
                    thread::sleep(Duration::from_millis(4));
                    Ok(None)
                }
                Err(err) => Err(err.to_string()),
            }
        },
        move |event| {
            if update_input_mapper_from_presenter_event(&input_mapper_for_events, &event)? {
                return Ok(());
            }
            if let Some(input_tx) = &input_tx {
                input_tx
                    .send(event)
                    .map_err(|err| format!("input forwarder stopped: {err}"))?;
            }
            Ok(())
        },
    )
    .context("running wgpu presenter")
}

type SharedInputMapper = Arc<Mutex<InputMapper>>;

#[derive(Clone)]
struct RuntimeInputMapper {
    mapper: SharedInputMapper,
    update_source_size_from_frames: bool,
}

fn update_input_mapper_from_presenter_event(
    input_mapper: &Option<RuntimeInputMapper>,
    event: &PresenterInputEvent,
) -> std::result::Result<bool, String> {
    let PresenterInputEvent::Resized { width, height } = event else {
        return Ok(false);
    };
    if let Some(input_mapper) = input_mapper {
        input_mapper
            .mapper
            .lock()
            .map_err(|_| "input mapper lock poisoned".to_string())?
            .dest_size = (u32::max(*width, 1), u32::max(*height, 1));
    }
    Ok(true)
}

fn record_captured_frame(
    stats: &mut CaptureStats,
    input_mapper: &Option<RuntimeInputMapper>,
    frame: &CapturedFrame,
) -> std::result::Result<(), String> {
    stats.record(frame);
    if let Some(input_mapper) = input_mapper
        && input_mapper.update_source_size_from_frames
    {
        input_mapper
            .mapper
            .lock()
            .map_err(|_| "input mapper lock poisoned".to_string())?
            .source_size = (frame.width, frame.height);
    }
    Ok(())
}

fn input_mapper_source_size(
    stream_size: Option<(u32, u32)>,
    crop: Option<[u32; 4]>,
    captured_frame_size: (u32, u32),
) -> (u32, u32) {
    crop.map(|[_, _, width, height]| (width, height))
        .or(stream_size)
        .unwrap_or(captured_frame_size)
}

fn input_mapper_tracks_captured_frames(
    stream_size: Option<(u32, u32)>,
    crop: Option<[u32; 4]>,
) -> bool {
    stream_size.is_none() && crop.is_none()
}

async fn start_input_forwarder(
    session: &PortalSession,
    mapper: SharedInputMapper,
) -> Result<mpsc::UnboundedSender<PresenterInputEvent>> {
    let input = XdgRemoteDesktopInput::new(session)
        .await
        .context("connecting to RemoteDesktop input session")?;
    let (tx, mut rx) = mpsc::unbounded_channel();
    tokio::spawn(async move {
        let mut forwarder = RuntimeInputForwarder::new(input, mapper);
        while let Some(event) = rx.recv().await {
            if let Err(err) = forwarder.forward(event).await {
                eprintln!("input forwarding failed: {err}");
            }
        }
        forwarder.release_all().await;
    });
    Ok(tx)
}

struct RuntimeInputForwarder<I> {
    input: I,
    mapper: SharedInputMapper,
    pressed_buttons: HashSet<u32>,
    pressed_keys: HashSet<u32>,
}

impl<I> RuntimeInputForwarder<I>
where
    I: PortalInput,
{
    fn new(input: I, mapper: SharedInputMapper) -> Self {
        Self {
            input,
            mapper,
            pressed_buttons: HashSet::new(),
            pressed_keys: HashSet::new(),
        }
    }

    async fn forward(&mut self, event: PresenterInputEvent) -> std::result::Result<(), String> {
        match event {
            PresenterInputEvent::Resized { .. } => Ok(()),
            PresenterInputEvent::Focused { focused } => {
                if !focused {
                    self.release_all().await;
                }
                Ok(())
            }
            PresenterInputEvent::PointerMoved { x, y } => {
                let mapper = self.current_mapper()?;
                let position = mapper.dest_to_source(PointerPosition { x, y });
                self.input
                    .pointer_position(position)
                    .await
                    .map_err(|err| err.to_string())
            }
            PresenterInputEvent::PointerButton { button, state } => {
                self.forward_button(evdev_button(button), state).await
            }
            PresenterInputEvent::MouseWheel { dx, dy } => self
                .input
                .pointer_axis(dx, dy)
                .await
                .map_err(|err| err.to_string()),
            PresenterInputEvent::Keyboard {
                physical_key,
                native_keycode,
                state,
            } => {
                if let Some(keycode) = keyboard_evdev_keycode(&physical_key, native_keycode) {
                    self.forward_key(keycode, state).await?;
                }
                Ok(())
            }
        }
    }

    async fn forward_button(
        &mut self,
        button: u32,
        state: PresenterButtonState,
    ) -> std::result::Result<(), String> {
        match state {
            PresenterButtonState::Pressed => {
                if self.pressed_buttons.contains(&button) {
                    return Ok(());
                }
                self.input
                    .pointer_button(button, PointerButtonState::Pressed)
                    .await
                    .map_err(|err| err.to_string())?;
                self.pressed_buttons.insert(button);
            }
            PresenterButtonState::Released => {
                self.input
                    .pointer_button(button, PointerButtonState::Released)
                    .await
                    .map_err(|err| err.to_string())?;
                self.pressed_buttons.remove(&button);
            }
        }
        Ok(())
    }

    async fn forward_key(
        &mut self,
        keycode: u32,
        state: PresenterButtonState,
    ) -> std::result::Result<(), String> {
        match state {
            PresenterButtonState::Pressed => {
                if self.pressed_keys.contains(&keycode) {
                    return Ok(());
                }
                self.input
                    .keyboard_key(keycode, KeyState::Pressed)
                    .await
                    .map_err(|err| err.to_string())?;
                self.pressed_keys.insert(keycode);
            }
            PresenterButtonState::Released => {
                self.input
                    .keyboard_key(keycode, KeyState::Released)
                    .await
                    .map_err(|err| err.to_string())?;
                self.pressed_keys.remove(&keycode);
            }
        }
        Ok(())
    }

    async fn release_all(&mut self) {
        for button in self.pressed_buttons.drain().collect::<Vec<_>>() {
            if let Err(err) = self
                .input
                .pointer_button(button, PointerButtonState::Released)
                .await
            {
                eprintln!("input forwarding failed while releasing button {button}: {err}");
            }
        }
        for keycode in self.pressed_keys.drain().collect::<Vec<_>>() {
            if let Err(err) = self.input.keyboard_key(keycode, KeyState::Released).await {
                eprintln!("input forwarding failed while releasing key {keycode}: {err}");
            }
        }
    }

    fn current_mapper(&self) -> std::result::Result<InputMapper, String> {
        self.mapper
            .lock()
            .map(|mapper| *mapper)
            .map_err(|_| "input mapper lock poisoned".to_string())
    }
}

fn evdev_button(button: PresenterMouseButton) -> u32 {
    match button {
        PresenterMouseButton::Left => 0x110,
        PresenterMouseButton::Right => 0x111,
        PresenterMouseButton::Middle => 0x112,
        PresenterMouseButton::Back => 0x113,
        PresenterMouseButton::Forward => 0x114,
        PresenterMouseButton::Other(code) => code as u32,
    }
}

fn xkb_to_evdev_keycode(xkb_keycode: u32) -> Option<u32> {
    xkb_keycode.checked_sub(8)
}

fn keyboard_evdev_keycode(physical_key: &str, native_keycode: Option<u32>) -> Option<u32> {
    native_keycode
        .and_then(xkb_to_evdev_keycode)
        .or_else(|| presenter_physical_key_to_evdev(physical_key))
}

fn presenter_physical_key_to_evdev(physical_key: &str) -> Option<u32> {
    let key = physical_key.strip_prefix("Code(")?.strip_suffix(')')?;
    Some(match key {
        "Escape" => 1,
        "Digit1" => 2,
        "Digit2" => 3,
        "Digit3" => 4,
        "Digit4" => 5,
        "Digit5" => 6,
        "Digit6" => 7,
        "Digit7" => 8,
        "Digit8" => 9,
        "Digit9" => 10,
        "Digit0" => 11,
        "Minus" => 12,
        "Equal" => 13,
        "Backspace" => 14,
        "Tab" => 15,
        "KeyQ" => 16,
        "KeyW" => 17,
        "KeyE" => 18,
        "KeyR" => 19,
        "KeyT" => 20,
        "KeyY" => 21,
        "KeyU" => 22,
        "KeyI" => 23,
        "KeyO" => 24,
        "KeyP" => 25,
        "BracketLeft" => 26,
        "BracketRight" => 27,
        "Enter" => 28,
        "ControlLeft" => 29,
        "KeyA" => 30,
        "KeyS" => 31,
        "KeyD" => 32,
        "KeyF" => 33,
        "KeyG" => 34,
        "KeyH" => 35,
        "KeyJ" => 36,
        "KeyK" => 37,
        "KeyL" => 38,
        "Semicolon" => 39,
        "Quote" => 40,
        "Backquote" => 41,
        "ShiftLeft" => 42,
        "Backslash" => 43,
        "KeyZ" => 44,
        "KeyX" => 45,
        "KeyC" => 46,
        "KeyV" => 47,
        "KeyB" => 48,
        "KeyN" => 49,
        "KeyM" => 50,
        "Comma" => 51,
        "Period" => 52,
        "Slash" => 53,
        "ShiftRight" => 54,
        "NumpadMultiply" => 55,
        "AltLeft" => 56,
        "Space" => 57,
        "CapsLock" => 58,
        "F1" => 59,
        "F2" => 60,
        "F3" => 61,
        "F4" => 62,
        "F5" => 63,
        "F6" => 64,
        "F7" => 65,
        "F8" => 66,
        "F9" => 67,
        "F10" => 68,
        "NumLock" => 69,
        "ScrollLock" => 70,
        "Numpad7" => 71,
        "Numpad8" => 72,
        "Numpad9" => 73,
        "NumpadSubtract" => 74,
        "Numpad4" => 75,
        "Numpad5" => 76,
        "Numpad6" => 77,
        "NumpadAdd" => 78,
        "Numpad1" => 79,
        "Numpad2" => 80,
        "Numpad3" => 81,
        "Numpad0" => 82,
        "NumpadDecimal" => 83,
        "F11" => 87,
        "F12" => 88,
        "NumpadEnter" => 96,
        "ControlRight" => 97,
        "NumpadDivide" => 98,
        "AltRight" => 100,
        "Home" => 102,
        "ArrowUp" => 103,
        "PageUp" => 104,
        "ArrowLeft" => 105,
        "ArrowRight" => 106,
        "End" => 107,
        "ArrowDown" => 108,
        "PageDown" => 109,
        "Insert" => 110,
        "Delete" => 111,
        "MetaLeft" => 125,
        "MetaRight" => 126,
        _ => return None,
    })
}

fn captured_frame_to_cpu(frame: CapturedFrame) -> std::result::Result<CpuFrame, String> {
    let format = match frame.format {
        PixelFormat::Rgba8 => CpuFrameFormat::Rgba8,
        PixelFormat::Bgra8 => CpuFrameFormat::Bgra8,
    };
    let FrameData::Cpu(data) = frame.data else {
        return Err(
            "captured frame is DMABuf-backed; direct wgpu import is not implemented yet. Re-run with --no-dmabuf to force CPU upload fallback.".to_string(),
        );
    };
    Ok(CpuFrame {
        width: frame.width,
        height: frame.height,
        stride: frame.stride,
        format,
        data,
    })
}

fn scaling_plan_summary(input_size: EffectGraphSize, graph: &EffectGraph) -> ScalingPlanSummary {
    ScalingPlanSummary {
        input_size,
        nodes: graph
            .nodes
            .iter()
            .enumerate()
            .map(|(idx, node)| ScalingPlanNodeSummary {
                index: idx + 1,
                name: node.option.name.clone(),
                appended: node.appended,
                input_size: node.input_size,
                output_size: node.output_size,
            })
            .collect(),
    }
}

fn compiled_graph_summary(
    label: impl Into<String>,
    graph: &CompiledEffectGraph,
) -> CompiledGraphSummary {
    let spirv_bytes = graph
        .nodes
        .iter()
        .flat_map(|node| node.passes.iter())
        .map(|pass| pass.spirv.len())
        .sum::<usize>();
    CompiledGraphSummary {
        label: label.into(),
        nodes: graph.nodes.len(),
        passes: graph.pass_count(),
        spirv_bytes,
    }
}

impl From<&PortalSession> for PortalSessionSummary {
    fn from(session: &PortalSession) -> Self {
        Self {
            session_handle: session.session_handle.clone(),
            stream: (&session.stream).into(),
            restore_token: session.restore_token.clone(),
            input_mode: session.input_mode.clone(),
        }
    }
}

impl From<&PortalStream> for PortalStreamSummary {
    fn from(stream: &PortalStream) -> Self {
        Self {
            node_id: stream.node_id,
            pipewire_serial: stream.pipewire_serial,
            size: stream.size,
            mapping_id: stream.mapping_id.clone(),
            source_type: stream.source_type,
        }
    }
}

impl From<&CapturedFrame> for CapturedFrameSummary {
    fn from(frame: &CapturedFrame) -> Self {
        let memory = match &frame.data {
            FrameData::Cpu(data) => CapturedFrameMemory::Cpu { bytes: data.len() },
            FrameData::DmaBuf {
                fd,
                offset,
                stride,
                modifier,
            } => CapturedFrameMemory::DmaBuf {
                fd: *fd,
                offset: *offset,
                stride: *stride,
                modifier: *modifier,
            },
        };
        Self {
            width: frame.width,
            height: frame.height,
            format: frame.format,
            stride: frame.stride,
            memory,
            pts: frame.pts,
        }
    }
}

impl fmt::Display for CapturedFrameSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let memory = match self.memory {
            CapturedFrameMemory::Cpu { bytes } => format!("cpu={bytes} bytes"),
            CapturedFrameMemory::DmaBuf {
                fd,
                offset,
                stride,
                modifier,
            } => format!("dmabuf fd={fd} offset={offset} stride={stride} modifier={modifier:?}"),
        };
        let pts = self
            .pts
            .map(|pts| format!(" pts={}ms", pts.as_millis()))
            .unwrap_or_default();
        write!(
            f,
            "{}x{} {} stride={} {memory}{pts}",
            self.width,
            self.height,
            display_format(self.format),
            self.stride
        )
    }
}

fn display_format(format: PixelFormat) -> &'static str {
    match format {
        PixelFormat::Rgba8 => "RGBA8",
        PixelFormat::Bgra8 => "BGRA8",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use magpie_portal::PortalError;

    #[test]
    fn capture_source_region_uses_crop_size_and_origin() {
        let (size, origin) = capture_source_region(
            Some((1920, 1080)),
            Some([100, 50, 640, 360]),
            EffectGraphSize::new(1280, 720),
        );

        assert_eq!(size, (640, 360));
        assert_eq!(origin, (100, 50));
    }

    #[test]
    fn validates_crop_against_known_stream_size() {
        assert!(validate_capture_region(Some((800, 600)), Some([10, 10, 100, 100])).is_ok());
        assert!(validate_capture_region(Some((800, 600)), Some([700, 500, 200, 200])).is_err());
    }

    #[test]
    fn window_preferred_allows_non_window_portal_streams() {
        let stream = test_portal_stream(PortalSourceType::Monitor);

        enforce_capture_source_policy(&stream, CaptureSourcePolicy::WindowPreferred)
            .expect("default source policy should allow monitor fallback streams");
    }

    #[test]
    fn window_required_rejects_non_window_portal_streams() {
        let stream = test_portal_stream(PortalSourceType::Virtual);

        let err = enforce_capture_source_policy(&stream, CaptureSourcePolicy::WindowRequired)
            .expect_err("strict source policy should reject non-window streams");

        assert!(err.to_string().contains("Virtual"));
        assert!(err.to_string().contains("Window stream is required"));
    }

    #[test]
    fn window_required_accepts_window_portal_streams() {
        let stream = test_portal_stream(PortalSourceType::Window);

        enforce_capture_source_policy(&stream, CaptureSourcePolicy::WindowRequired)
            .expect("strict source policy should accept window streams");
    }

    fn test_portal_stream(source_type: PortalSourceType) -> PortalStream {
        PortalStream {
            node_id: Some(42),
            pipewire_serial: Some(7),
            mapping_id: None,
            size: Some((640, 360)),
            source_type,
        }
    }

    #[test]
    fn plans_scale_effects_without_compilation() {
        let request = ScalePlanRequest {
            effects: vec![EffectOption {
                scale: (2.0, 2.0),
                ..EffectOption::new("Nearest")
            }],
            library: EffectLibrary::new(
                PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../Magpie/src/Effects"),
            ),
            input_size: EffectGraphSize::new(320, 180),
            target_size: EffectGraphSize::new(640, 360),
            dxc: PathBuf::from("dxc"),
            compile_effects: false,
            validate_pipelines: false,
        };

        let plan = plan_scale_effects(&request).expect("scale plan should build");

        assert_eq!(plan.summary.input_size, EffectGraphSize::new(320, 180));
        assert_eq!(plan.summary.nodes.len(), 1);
        assert_eq!(plan.summary.nodes[0].name, "Nearest");
        assert_eq!(plan.presenter_filter, PresenterFilter::Nearest);
        assert!(plan.compiled_graph.is_none());
        assert!(plan.pipeline_validation.is_none());
    }

    #[test]
    fn captured_frame_summary_formats_cpu_frames() {
        let frame = CapturedFrame {
            width: 2,
            height: 1,
            format: PixelFormat::Rgba8,
            stride: 8,
            pts: Some(Duration::from_millis(16)),
            data: FrameData::Cpu(vec![0; 8]),
        };

        assert_eq!(
            CapturedFrameSummary::from(&frame).to_string(),
            "2x1 RGBA8 stride=8 cpu=8 bytes pts=16ms"
        );
    }

    #[test]
    fn capture_latency_uses_pts_relative_to_first_observed_frame() {
        assert_eq!(
            capture_latency_elapsed(
                Duration::from_millis(100),
                Duration::from_millis(150),
                Duration::from_millis(70),
            ),
            Duration::from_millis(20)
        );
        assert_eq!(
            capture_latency_elapsed(
                Duration::from_millis(100),
                Duration::from_millis(150),
                Duration::from_millis(30),
            ),
            Duration::ZERO
        );
        assert_eq!(
            capture_latency_elapsed(
                Duration::from_millis(100),
                Duration::from_millis(80),
                Duration::from_millis(30),
            ),
            Duration::from_millis(50)
        );
    }

    #[test]
    fn capture_stats_line_includes_latency_when_available() {
        let frame = CapturedFrame {
            width: 2,
            height: 1,
            format: PixelFormat::Rgba8,
            stride: 8,
            pts: Some(Duration::from_millis(16)),
            data: FrameData::Cpu(vec![0; 8]),
        };

        let line = capture_stats_line(12, 59.94, 58.1, &frame, Some(Duration::from_millis(7)));

        assert_eq!(
            line,
            "stats: frames=12 fps=59.9 avg=58.1 last=2x1 RGBA8 stride=8 cpu=8 bytes pts=16ms latency=7ms"
        );
    }

    #[test]
    fn converts_cpu_captured_frames_for_presenter_upload() {
        let frame = CapturedFrame {
            width: 2,
            height: 1,
            format: PixelFormat::Bgra8,
            stride: 8,
            pts: None,
            data: FrameData::Cpu(vec![1, 2, 3, 4, 5, 6, 7, 8]),
        };

        let cpu = captured_frame_to_cpu(frame).expect("CPU frame should convert");

        assert_eq!(cpu.width, 2);
        assert_eq!(cpu.height, 1);
        assert_eq!(cpu.stride, 8);
        assert_eq!(cpu.format, CpuFrameFormat::Bgra8);
        assert_eq!(cpu.data, vec![1, 2, 3, 4, 5, 6, 7, 8]);
    }

    #[test]
    fn dmabuf_captured_frames_suggest_cpu_fallback_for_presenter() {
        let frame = CapturedFrame {
            width: 2,
            height: 1,
            format: PixelFormat::Rgba8,
            stride: 8,
            pts: None,
            data: FrameData::DmaBuf {
                fd: 7,
                offset: 0,
                stride: 8,
                modifier: None,
            },
        };

        let err = captured_frame_to_cpu(frame).expect_err("DMABuf frame should not convert");

        assert!(err.contains("DMABuf-backed"));
        assert!(err.contains("--no-dmabuf"));
    }

    #[test]
    fn maps_presenter_physical_keys_to_evdev_codes() {
        assert_eq!(presenter_physical_key_to_evdev("Code(KeyA)"), Some(30));
        assert_eq!(
            presenter_physical_key_to_evdev("Code(ArrowRight)"),
            Some(106)
        );
        assert_eq!(presenter_physical_key_to_evdev("KeyA"), None);
    }

    #[test]
    fn input_mapping_prefers_stream_logical_size_over_frame_pixels() {
        assert_eq!(
            input_mapper_source_size(Some((1536, 864)), None, (1920, 1080)),
            (1536, 864)
        );
        assert!(!input_mapper_tracks_captured_frames(
            Some((1536, 864)),
            None
        ));
    }

    #[test]
    fn input_mapping_tracks_frames_only_when_stream_size_is_unknown() {
        assert_eq!(
            input_mapper_source_size(None, None, (1280, 720)),
            (1280, 720)
        );
        assert!(input_mapper_tracks_captured_frames(None, None));
        assert_eq!(
            input_mapper_source_size(None, Some([10, 20, 400, 300]), (1280, 720)),
            (400, 300)
        );
        assert!(!input_mapper_tracks_captured_frames(
            None,
            Some([10, 20, 400, 300])
        ));
    }

    #[test]
    fn input_mapping_updates_destination_size_after_presenter_resize() {
        let mapper = Arc::new(Mutex::new(InputMapper {
            source_size: (640, 360),
            source_origin: (0, 0),
            dest_size: (1280, 720),
        }));
        let runtime_mapper = Some(RuntimeInputMapper {
            mapper: mapper.clone(),
            update_source_size_from_frames: false,
        });

        let updated = update_input_mapper_from_presenter_event(
            &runtime_mapper,
            &PresenterInputEvent::Resized {
                width: 1920,
                height: 1080,
            },
        )
        .expect("resize should update mapper");

        assert!(updated);
        assert_eq!(mapper.lock().unwrap().dest_size, (1920, 1080));
        let position = mapper
            .lock()
            .unwrap()
            .dest_to_source(PointerPosition { x: 960.0, y: 540.0 });
        assert!((position.x - 960.0 / 1919.0 * 639.0).abs() < f64::EPSILON);
        assert!((position.y - 540.0 / 1079.0 * 359.0).abs() < f64::EPSILON);
    }

    #[test]
    fn input_mapping_clamps_zero_presenter_resize() {
        let mapper = Arc::new(Mutex::new(InputMapper {
            source_size: (640, 360),
            source_origin: (0, 0),
            dest_size: (1280, 720),
        }));
        let runtime_mapper = Some(RuntimeInputMapper {
            mapper: mapper.clone(),
            update_source_size_from_frames: false,
        });

        update_input_mapper_from_presenter_event(
            &runtime_mapper,
            &PresenterInputEvent::Resized {
                width: 0,
                height: 0,
            },
        )
        .expect("zero resize should clamp mapper");

        assert_eq!(mapper.lock().unwrap().dest_size, (1, 1));
    }

    #[derive(Debug, Default)]
    struct RecordingInput {
        events: Mutex<Vec<String>>,
    }

    impl RecordingInput {
        fn events(&self) -> Vec<String> {
            self.events.lock().unwrap().clone()
        }
    }

    #[async_trait]
    impl PortalInput for RecordingInput {
        async fn pointer_motion(
            &self,
            motion: magpie_portal::PointerMotion,
        ) -> std::result::Result<(), PortalError> {
            self.events
                .lock()
                .unwrap()
                .push(format!("motion:{:.1},{:.1}", motion.dx, motion.dy));
            Ok(())
        }

        async fn pointer_position(
            &self,
            position: PointerPosition,
        ) -> std::result::Result<(), PortalError> {
            self.events
                .lock()
                .unwrap()
                .push(format!("position:{:.1},{:.1}", position.x, position.y));
            Ok(())
        }

        async fn pointer_button(
            &self,
            button: u32,
            state: PointerButtonState,
        ) -> std::result::Result<(), PortalError> {
            self.events
                .lock()
                .unwrap()
                .push(format!("button:{button}:{state:?}"));
            Ok(())
        }

        async fn pointer_axis(&self, dx: f64, dy: f64) -> std::result::Result<(), PortalError> {
            self.events
                .lock()
                .unwrap()
                .push(format!("axis:{dx:.1},{dy:.1}"));
            Ok(())
        }

        async fn keyboard_key(
            &self,
            keycode: u32,
            state: KeyState,
        ) -> std::result::Result<(), PortalError> {
            self.events
                .lock()
                .unwrap()
                .push(format!("key:{keycode}:{state:?}"));
            Ok(())
        }
    }

    fn test_input_mapper() -> SharedInputMapper {
        Arc::new(Mutex::new(InputMapper {
            source_size: (640, 360),
            source_origin: (0, 0),
            dest_size: (1280, 720),
        }))
    }

    #[tokio::test]
    async fn input_forwarder_releases_pressed_inputs_on_focus_loss() {
        let input = RecordingInput::default();
        let mut forwarder = RuntimeInputForwarder::new(input, test_input_mapper());

        forwarder
            .forward(PresenterInputEvent::PointerButton {
                button: PresenterMouseButton::Left,
                state: PresenterButtonState::Pressed,
            })
            .await
            .expect("button press should forward");
        forwarder
            .forward(PresenterInputEvent::Keyboard {
                physical_key: "Code(KeyA)".to_string(),
                native_keycode: None,
                state: PresenterButtonState::Pressed,
            })
            .await
            .expect("key press should forward");
        forwarder
            .forward(PresenterInputEvent::Focused { focused: false })
            .await
            .expect("focus loss should release tracked inputs");

        assert_eq!(
            forwarder.input.events(),
            vec![
                "button:272:Pressed",
                "key:30:Pressed",
                "button:272:Released",
                "key:30:Released",
            ]
        );
        assert!(forwarder.pressed_buttons.is_empty());
        assert!(forwarder.pressed_keys.is_empty());
    }

    #[tokio::test]
    async fn input_forwarder_deduplicates_repeated_key_presses() {
        let input = RecordingInput::default();
        let mut forwarder = RuntimeInputForwarder::new(input, test_input_mapper());
        let press_a = PresenterInputEvent::Keyboard {
            physical_key: "Code(KeyA)".to_string(),
            native_keycode: None,
            state: PresenterButtonState::Pressed,
        };

        forwarder
            .forward(press_a.clone())
            .await
            .expect("first key press should forward");
        forwarder
            .forward(press_a)
            .await
            .expect("duplicate key press should be ignored");
        forwarder
            .forward(PresenterInputEvent::Keyboard {
                physical_key: "Code(KeyA)".to_string(),
                native_keycode: None,
                state: PresenterButtonState::Released,
            })
            .await
            .expect("key release should forward");

        assert_eq!(
            forwarder.input.events(),
            vec!["key:30:Pressed", "key:30:Released"]
        );
        assert!(forwarder.pressed_keys.is_empty());
    }

    #[derive(Debug, Default)]
    struct FallbackPortal {
        calls: Mutex<Vec<InputMode>>,
    }

    #[async_trait]
    impl PortalClient for FallbackPortal {
        async fn start_window_session(
            &self,
            _capture: &CaptureOptions,
            input_mode: InputMode,
        ) -> std::result::Result<PortalSession, PortalError> {
            self.calls.lock().unwrap().push(input_mode.clone());
            if matches!(input_mode, InputMode::PortalRemoteDesktop) {
                return Err(PortalError::Request("input denied".to_string()));
            }
            Ok(PortalSession {
                pipewire_fd: -1,
                session_handle: "/org/freedesktop/portal/desktop/session/test".to_string(),
                stream: PortalStream {
                    node_id: Some(42),
                    pipewire_serial: Some(7),
                    mapping_id: None,
                    size: Some((640, 360)),
                    source_type: PortalSourceType::Window,
                },
                restore_token: None,
                input_mode,
                connection: None,
            })
        }
    }

    #[tokio::test]
    async fn falls_back_to_capture_only_when_input_session_fails() {
        let portal = FallbackPortal::default();
        let mut events = Vec::new();

        let session = start_portal_session_with_input_fallback(
            &portal,
            &CaptureOptions::default(),
            InputMode::PortalRemoteDesktop,
            &mut |event| {
                events.push(event);
                Ok(())
            },
        )
        .await
        .expect("fallback session should start");

        assert!(matches!(session.input_mode, InputMode::Disabled));
        let calls = portal.calls.lock().unwrap();
        assert_eq!(calls.len(), 2);
        assert!(matches!(calls[0], InputMode::PortalRemoteDesktop));
        assert!(matches!(calls[1], InputMode::Disabled));
        assert!(matches!(
            &events[..],
            [ScaleSessionEvent::InputFallback { reason }] if reason.contains("input denied")
        ));
    }
}
