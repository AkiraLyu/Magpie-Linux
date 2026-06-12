use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand};
use magpie_capture::{
    CaptureSource, CapturedFrame, FrameData, GStreamerPipeWireCapture, GStreamerPipeWireConfig,
    PixelFormat,
};
use magpie_core::{
    CaptureOptions, Config, CursorMode, EffectGraphSize, EffectLibrary, EffectOption, InputMode,
    ScalingMode, ScalingType,
};
use magpie_portal::{
    InputMapper, KeyState, PointerButtonState, PointerPosition, PortalClient, PortalInput,
    PortalSession, XdgDesktopPortalClient, XdgRemoteDesktopInput,
};
use magpie_render::{
    AppendBicubic, CompiledEffectGraph, CpuFrame, CpuFrameFormat, DxcCompiler, EffectGraph,
    PresenterButtonState, PresenterFilter, PresenterInputEvent, PresenterMouseButton,
    PresenterOptions, RenderError, create_compute_pipelines, request_headless_device,
    run_cpu_frame_presenter_with_input,
};
use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    thread,
    time::{Duration, Instant},
};
use tokio::sync::mpsc;

#[derive(Debug, Parser)]
#[command(name = "magpie")]
#[command(about = "Wayland/portal-first Linux rewrite of Magpie")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Start a scaling session or print the session plan.
    Scale(ScaleArgs),
    /// Inspect MagpieFX effects from the configured effects directory.
    Effects(EffectsArgs),
    /// Parse or compile effects and write a compatibility report.
    ShaderCheck(ShaderCheckArgs),
    /// Create the default config file.
    InitConfig(InitConfigArgs),
}

#[derive(Debug, Args)]
struct ScaleArgs {
    /// Use a built-in preset. Defaults to the configured default preset.
    #[arg(long)]
    preset: Option<String>,
    /// Add an effect by MagpieFX name. Can be passed multiple times.
    #[arg(long = "effect")]
    effects: Vec<String>,
    /// Parameter override in effect:param=value or param=value form.
    #[arg(long = "param")]
    params: Vec<String>,
    /// Scaling mode for the last explicitly provided effect.
    #[arg(long, value_parser = parse_scaling_type)]
    scaling_type: Option<ScalingType>,
    /// Scale pair for the last explicitly provided effect, e.g. 2x2 or 1920x1080.
    #[arg(long, value_parser = parse_pair)]
    scale: Option<(f32, f32)>,
    /// Input size used for planning before real capture starts.
    #[arg(long, default_value = "1280x720", value_parser = parse_size)]
    input_size: EffectGraphSize,
    /// Target scaled window size used for planning before real capture starts.
    #[arg(long, default_value = "1920x1080", value_parser = parse_size)]
    target_size: EffectGraphSize,
    /// Override the effects directory.
    #[arg(long)]
    effects_dir: Option<PathBuf>,
    /// Compile the selected MagpieFX graph to SPIR-V before starting capture.
    #[arg(long)]
    compile_effects: bool,
    /// Create wgpu compute pipelines for the selected graph before starting capture.
    #[arg(long)]
    validate_pipelines: bool,
    /// Path to the dxc executable for --compile-effects.
    #[arg(long, default_value = "dxc")]
    dxc: PathBuf,
    /// Do not attempt portal/GStreamer startup.
    #[arg(long)]
    dry_run: bool,
    /// Disable input forwarding.
    #[arg(long)]
    no_input: bool,
    /// Limit capture/presenter output FPS.
    #[arg(long)]
    fps_limit: Option<f32>,
    /// Crop capture frames as left,top,width,height.
    #[arg(long, value_parser = parse_crop)]
    crop: Option<[u32; 4]>,
    /// Cursor handling for the portal screencast stream.
    #[arg(long, value_parser = parse_cursor_mode)]
    cursor_mode: Option<CursorMode>,
    /// Do not send the saved portal restore token for this run.
    #[arg(long)]
    ignore_restore_token: bool,
    /// Remove the saved portal restore token before starting this run.
    #[arg(long)]
    clear_restore_token: bool,
    /// Disable DMABuf caps negotiation and force CPU RGBA capture.
    #[arg(long)]
    no_dmabuf: bool,
    /// Start GStreamer and capture this many frames before exiting.
    #[arg(long, default_value_t = 0)]
    capture_smoke_frames: u32,
    /// Capture one frame to a binary PPM image and exit.
    #[arg(long)]
    capture_frame: Option<PathBuf>,
    /// Timeout for --capture-smoke-frames.
    #[arg(long, default_value_t = 3000)]
    capture_timeout_ms: u64,
    /// Print capture frame statistics while the presenter is running; 0 disables stats.
    #[arg(long, default_value_t = 0)]
    stats_interval_ms: u64,
}

#[derive(Debug, Args)]
struct EffectsArgs {
    #[command(subcommand)]
    command: EffectsCommand,
}

#[derive(Debug, Subcommand)]
enum EffectsCommand {
    /// List available .hlsl effects.
    List {
        #[arg(long)]
        effects_dir: Option<PathBuf>,
    },
    /// Parse and print one effect.
    Inspect {
        name: String,
        #[arg(long)]
        effects_dir: Option<PathBuf>,
    },
    /// List configured scaling presets.
    Presets,
}

#[derive(Debug, Args)]
struct ShaderCheckArgs {
    /// Override the effects directory.
    #[arg(long)]
    effects_dir: Option<PathBuf>,
    /// Invoke dxc and compile every parsed pass to SPIR-V.
    #[arg(long)]
    compile: bool,
    /// Path to the dxc executable.
    #[arg(long, default_value = "dxc")]
    dxc: PathBuf,
    /// Optional markdown report path.
    #[arg(long)]
    report: Option<PathBuf>,
}

#[derive(Debug, Args)]
struct InitConfigArgs {
    /// Overwrite an existing config file.
    #[arg(long)]
    force: bool,
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Scale(args) => scale(args).await,
        Command::Effects(args) => effects(args),
        Command::ShaderCheck(args) => shader_check(args),
        Command::InitConfig(args) => init_config(args),
    }
}

async fn scale(args: ScaleArgs) -> Result<()> {
    let config_path = Config::path();
    let mut config = Config::load_or_default(&config_path)
        .with_context(|| format!("loading config {}", config_path.display()))?;
    let effects_dir = args
        .effects_dir
        .clone()
        .unwrap_or(config.effects_dir.clone());
    let library = EffectLibrary::new(effects_dir);
    let mut effects = resolve_effects(&args, &config)?;
    apply_params(&mut effects, &args.params)?;

    let mut capture = config.capture.clone();
    if let Some(fps_limit) = args.fps_limit {
        capture.fps_limit = Some(fps_limit);
    }
    if let Some(crop) = args.crop {
        capture.crop = Some(crop);
    }
    if let Some(cursor_mode) = args.cursor_mode {
        capture.cursor_mode = cursor_mode;
    }
    let cleared_restore_token = apply_restore_token_options(
        &mut config,
        &mut capture,
        args.clear_restore_token,
        args.ignore_restore_token,
    );
    if args.no_dmabuf {
        capture.prefer_dmabuf = false;
    }

    println!("Session configuration");
    println!("  config: {}", config_path.display());
    println!("  effects: {}", library.effects_dir().display());
    println!(
        "  target: {}x{}",
        args.target_size.width, args.target_size.height
    );
    if let Some(fps_limit) = capture.fps_limit {
        println!("  fps limit: {fps_limit}");
    }
    if let Some(crop) = capture.crop {
        println!(
            "  crop: left={} top={} width={} height={}",
            crop[0], crop[1], crop[2], crop[3]
        );
    }
    if args.stats_interval_ms > 0 {
        println!("  stats interval: {}ms", args.stats_interval_ms);
    }
    println!("  cursor mode: {:?}", capture.cursor_mode);
    if args.ignore_restore_token {
        println!("  restore token: ignored for this run");
    }
    if cleared_restore_token {
        config.save(&config_path).with_context(|| {
            format!("saving cleared restore token to {}", config_path.display())
        })?;
        println!("  restore token: cleared in {}", config_path.display());
    }
    println!(
        "  dmabuf: {}",
        if capture.prefer_dmabuf {
            "preferred"
        } else {
            "disabled"
        }
    );

    if args.dry_run {
        let graph = build_effect_graph(&library, &effects, args.input_size, args.target_size)?;
        print_scaling_plan("planned", args.input_size, &graph);
        let presenter_filter = presenter_filter_for_graph(&graph);
        println!("  presenter filter: {presenter_filter:?}");
        let compiled_graph = compile_selected_graph(
            &args,
            &library,
            &graph,
            args.compile_effects || args.validate_pipelines,
        )?;

        if args.validate_pipelines {
            validate_compiled_graph(compiled_graph.as_ref().unwrap())?;
        }

        return Ok(());
    }

    let input_mode = if args.no_input {
        InputMode::Disabled
    } else {
        config.input.clone()
    };

    let portal = XdgDesktopPortalClient::new();
    let session = portal
        .start_window_session(&capture, input_mode)
        .await
        .context("starting portal RemoteDesktop/ScreenCast session")?;
    println!("Portal session");
    println!("  session: {}", session.session_handle);
    println!(
        "  stream: node={:?} serial={:?} size={:?} mapping={:?} source={:?}",
        session.stream.node_id,
        session.stream.pipewire_serial,
        session.stream.size,
        session.stream.mapping_id,
        session.stream.source_type
    );
    if let Some(restore_token) = &session.restore_token
        && config.capture.restore_token.as_deref() != Some(restore_token.as_str())
    {
        config.capture.restore_token = Some(restore_token.clone());
        config.save(&config_path).with_context(|| {
            format!(
                "saving refreshed restore token to {}",
                config_path.display()
            )
        })?;
        println!("  restore token: refreshed in {}", config_path.display());
    }

    let stream_size = session.stream.size;
    validate_capture_region(stream_size, capture.crop)?;
    let (_, source_origin) = capture_source_region(stream_size, capture.crop, args.input_size);

    let gst = GStreamerPipeWireConfig {
        pipewire_fd: session.pipewire_fd,
        stream: session.stream.clone(),
        prefer_dmabuf: capture.prefer_dmabuf,
        fps_limit: capture.fps_limit,
        crop: capture.crop,
    };
    println!(
        "GStreamer pipeline: {}",
        gst.appsink_pipeline_description()?
    );

    if let Some(path) = &args.capture_frame {
        let (_capture, frame) = start_capture_with_first_frame(
            GStreamerPipeWireCapture::new(gst),
            Duration::from_millis(args.capture_timeout_ms),
        )?;
        write_captured_frame(path, &frame)?;
        println!("Captured frame written to {}", path.display());
        return Ok(());
    }

    if args.capture_smoke_frames > 0 {
        run_capture_smoke(
            GStreamerPipeWireCapture::new(gst),
            args.capture_smoke_frames,
            Duration::from_millis(args.capture_timeout_ms),
        )?;
        return Ok(());
    }

    let (capture, first_frame) = start_capture_with_first_frame(
        GStreamerPipeWireCapture::new(gst),
        Duration::from_millis(args.capture_timeout_ms),
    )?;
    println!("  first frame: {}", format_frame(&first_frame));

    let source_size = (first_frame.width, first_frame.height);
    let graph_input_size = EffectGraphSize::new(first_frame.width, first_frame.height);
    let graph = build_effect_graph(&library, &effects, graph_input_size, args.target_size)?;
    print_scaling_plan("captured", graph_input_size, &graph);
    let presenter_filter = presenter_filter_for_graph(&graph);
    println!("  presenter filter: {presenter_filter:?}");
    let graph_compiler = effect_graph_compiler(&args, &library)?;
    let compiled_graph = compile_selected_graph_with_compiler(
        &graph_compiler,
        &graph,
        args.compile_effects || args.validate_pipelines || args.capture_smoke_frames == 0,
    )?;

    if args.validate_pipelines {
        validate_compiled_graph(compiled_graph.as_ref().unwrap())?;
    }

    let input_mapper = Arc::new(Mutex::new(InputMapper {
        source_size,
        source_origin,
        dest_size: (graph.final_size.width, graph.final_size.height),
    }));
    let input_tx = if matches!(session.input_mode, InputMode::PortalRemoteDesktop) {
        Some(
            start_input_forwarder(&session, input_mapper.clone())
                .await
                .context("starting portal input forwarder")?,
        )
    } else {
        None
    };
    let input_mapper = input_tx.as_ref().map(|_| input_mapper);

    let mut presenter_options =
        PresenterOptions::new("Magpie Linux", graph.final_size).with_filter(presenter_filter);
    if let Some(compiled_graph) = compiled_graph {
        presenter_options = presenter_options
            .with_effect_graph(compiled_graph)
            .with_effect_graph_builder(runtime_effect_graph_builder(
                library.clone(),
                effects.clone(),
                args.target_size,
                graph_compiler,
            ));
    }

    run_presenter(
        capture,
        Some(first_frame),
        presenter_options,
        input_tx,
        input_mapper,
        stats_interval(args.stats_interval_ms),
    )?;
    Ok(())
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

fn print_scaling_plan(input_label: &str, input_size: EffectGraphSize, graph: &EffectGraph) {
    println!("Scaling plan");
    println!(
        "  input ({input_label}): {}x{}",
        input_size.width, input_size.height
    );
    for (idx, node) in graph.nodes.iter().enumerate() {
        let suffix = if node.appended { " (auto Bicubic)" } else { "" };
        println!(
            "  {}. {}{}: {}x{} -> {}x{}",
            idx + 1,
            node.option.name,
            suffix,
            node.input_size.width,
            node.input_size.height,
            node.output_size.width,
            node.output_size.height
        );
    }
}

fn compile_selected_graph(
    args: &ScaleArgs,
    library: &EffectLibrary,
    graph: &EffectGraph,
    should_compile: bool,
) -> Result<Option<CompiledEffectGraph>> {
    if !should_compile {
        return Ok(None);
    }

    let compiler = effect_graph_compiler(args, library)?;
    compile_selected_graph_with_compiler(&compiler, graph, true)
}

fn compile_selected_graph_with_compiler(
    compiler: &DxcCompiler,
    graph: &EffectGraph,
    should_compile: bool,
) -> Result<Option<CompiledEffectGraph>> {
    if !should_compile {
        return Ok(None);
    }

    let compiled = compile_graph_with_compiler(compiler, graph)?;
    print_compiled_graph_stats("compiled graph", &compiled);
    Ok(Some(compiled))
}

fn effect_graph_compiler(args: &ScaleArgs, library: &EffectLibrary) -> Result<DxcCompiler> {
    Ok(DxcCompiler::new(args.dxc.clone())
        .with_include_dirs(collect_include_dirs(library.effects_dir())?))
}

fn compile_graph_with_compiler(
    compiler: &DxcCompiler,
    graph: &EffectGraph,
) -> std::result::Result<CompiledEffectGraph, RenderError> {
    compiler.compile_graph(graph)
}

fn print_compiled_graph_stats(label: &str, compiled: &CompiledEffectGraph) {
    let spirv_bytes = compiled
        .nodes
        .iter()
        .flat_map(|node| node.passes.iter())
        .map(|pass| pass.spirv.len())
        .sum::<usize>();
    println!(
        "  {label}: {} nodes, {} passes, {} bytes SPIR-V",
        compiled.nodes.len(),
        compiled.pass_count(),
        spirv_bytes
    );
}

fn runtime_effect_graph_builder(
    library: EffectLibrary,
    effects: Vec<EffectOption>,
    target_size: EffectGraphSize,
    compiler: DxcCompiler,
) -> impl Fn(EffectGraphSize) -> std::result::Result<CompiledEffectGraph, RenderError>
+ Send
+ Sync
+ 'static {
    move |input_size| {
        let graph = EffectGraph::build(
            &library,
            &effects,
            input_size,
            target_size,
            AppendBicubic::WindowedFill,
        )?;
        let compiled = compile_graph_with_compiler(&compiler, &graph)?;
        print_compiled_graph_stats("rebuilt graph", &compiled);
        Ok(compiled)
    }
}

fn validate_compiled_graph(compiled_graph: &CompiledEffectGraph) -> Result<()> {
    let (device, _queue) = request_headless_device()?;
    let pipelines = create_compute_pipelines(&device, compiled_graph)?;
    println!(
        "  validated pipelines: {} nodes, {} passes",
        pipelines.nodes.len(),
        pipelines.pass_count()
    );
    Ok(())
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

fn apply_restore_token_options(
    config: &mut Config,
    capture: &mut CaptureOptions,
    clear_restore_token: bool,
    ignore_restore_token: bool,
) -> bool {
    if clear_restore_token {
        let cleared = config.capture.restore_token.take().is_some();
        capture.restore_token = None;
        return cleared;
    }
    if ignore_restore_token {
        capture.restore_token = None;
    }
    false
}

fn stats_interval(stats_interval_ms: u64) -> Option<Duration> {
    (stats_interval_ms > 0).then(|| Duration::from_millis(stats_interval_ms))
}

fn effects(args: EffectsArgs) -> Result<()> {
    match args.command {
        EffectsCommand::List { effects_dir } => {
            let library = EffectLibrary::new(resolve_effects_dir(effects_dir)?);
            for name in library.list_effect_names()? {
                println!("{name}");
            }
        }
        EffectsCommand::Inspect { name, effects_dir } => {
            let library = EffectLibrary::new(resolve_effects_dir(effects_dir)?);
            let desc = library.load(&name)?;
            println!("Effect: {}", desc.name);
            if let Some(sort_name) = &desc.sort_name {
                println!("Sort name: {sort_name}");
            }
            println!(
                "Flags: muladd={} dynamic={} fp16={}",
                desc.flags.use_mul_add, desc.flags.use_dynamic, desc.flags.support_fp16
            );
            println!("Parameters: {}", desc.params.len());
            for param in &desc.params {
                println!("  {}", param.name);
            }
            println!("Textures: {}", desc.textures.len());
            for texture in &desc.textures {
                println!(
                    "  {} {:?} size={:?} source={:?}",
                    texture.name, texture.format, texture.size_expr, texture.source
                );
            }
            println!("Samplers: {}", desc.samplers.len());
            println!("Passes: {}", desc.passes.len());
            for pass in &desc.passes {
                println!(
                    "  pass {} {:?}: in={:?} out={:?} block={:?} threads={:?}",
                    pass.index,
                    pass.style,
                    pass.inputs,
                    pass.outputs,
                    pass.block_size,
                    pass.num_threads
                );
            }
        }
        EffectsCommand::Presets => {
            let config = Config::load_or_default(Config::path())?;
            for mode in &config.scaling_modes {
                println!("{}", format_mode(mode));
            }
        }
    }
    Ok(())
}

fn shader_check(args: ShaderCheckArgs) -> Result<()> {
    let effects_dir = resolve_effects_dir(args.effects_dir)?;
    let library = EffectLibrary::new(&effects_dir);
    let names = library.list_effect_names()?;
    let compiler =
        DxcCompiler::new(args.dxc).with_include_dirs(collect_include_dirs(&effects_dir)?);
    let mut rows = Vec::new();
    let mut parse_ok = 0usize;
    let mut compile_ok = 0usize;

    for name in names {
        match library.load(&name) {
            Ok(desc) => {
                parse_ok += 1;
                if args.compile {
                    match compiler.compile_effect(&desc) {
                        Ok(_) => {
                            compile_ok += 1;
                            rows.push((name, "ok".to_string(), "compiled".to_string()));
                        }
                        Err(err) => rows.push((name, "ok".to_string(), err.to_string())),
                    }
                } else {
                    rows.push((name, "ok".to_string(), "parse only".to_string()));
                }
            }
            Err(err) => rows.push((name, "parse failed".to_string(), err.to_string())),
        }
    }

    println!("Parsed {parse_ok}/{} effects", rows.len());
    if args.compile {
        println!("Compiled {compile_ok}/{parse_ok} parsed effects");
    }

    if let Some(report) = args.report {
        write_report(&report, args.compile, &rows)?;
        println!("Report written to {}", report.display());
    }
    Ok(())
}

fn collect_include_dirs(root: &Path) -> Result<Vec<PathBuf>> {
    fn visit(path: &Path, dirs: &mut Vec<PathBuf>) -> Result<()> {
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

fn init_config(args: InitConfigArgs) -> Result<()> {
    let path = Config::path();
    if path.exists() && !args.force {
        bail!(
            "config already exists at {}; pass --force to overwrite",
            path.display()
        );
    }
    Config::default().save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}

fn resolve_effects(args: &ScaleArgs, config: &Config) -> Result<Vec<EffectOption>> {
    if !args.effects.is_empty() {
        let mut effects = args
            .effects
            .iter()
            .map(EffectOption::new)
            .collect::<Vec<_>>();
        if let Some(last) = effects.last_mut() {
            if let Some(scaling_type) = args.scaling_type {
                last.scaling_type = scaling_type;
            }
            if let Some(scale) = args.scale {
                last.scale = scale;
            }
        }
        return Ok(effects);
    }

    let preset = args.preset.as_ref().unwrap_or(&config.default_preset);
    resolve_scaling_mode(config, preset).ok_or_else(|| anyhow::anyhow!("unknown preset `{preset}`"))
}

fn resolve_scaling_mode(config: &Config, preset: &str) -> Option<Vec<EffectOption>> {
    config
        .scaling_modes
        .iter()
        .find(|mode| mode.name.eq_ignore_ascii_case(preset))
        .map(|mode| mode.effects.clone())
}

fn apply_params(effects: &mut [EffectOption], params: &[String]) -> Result<()> {
    let mut by_name = effects
        .iter()
        .enumerate()
        .map(|(idx, effect)| (effect.name.clone(), idx))
        .collect::<HashMap<_, _>>();

    for param in params {
        let (lhs, value) = param
            .split_once('=')
            .ok_or_else(|| anyhow::anyhow!("parameter override `{param}` must be name=value"))?;
        let value = value
            .parse::<f32>()
            .with_context(|| format!("parsing parameter value `{value}`"))?;

        if let Some((effect_name, param_name)) = lhs.split_once(':') {
            let Some(idx) = by_name.remove(effect_name).or_else(|| {
                effects
                    .iter()
                    .position(|effect| effect.name.ends_with(effect_name))
            }) else {
                bail!("parameter override references unknown effect `{effect_name}`");
            };
            effects[idx]
                .parameters
                .insert(param_name.to_string(), value);
        } else if let Some(effect) = effects.last_mut() {
            effect.parameters.insert(lhs.to_string(), value);
        }
    }
    Ok(())
}

fn resolve_effects_dir(value: Option<PathBuf>) -> Result<PathBuf> {
    if let Some(value) = value {
        return Ok(value);
    }
    let config = Config::load_or_default(Config::path())?;
    Ok(config.effects_dir)
}

fn parse_scaling_type(value: &str) -> Result<ScalingType, String> {
    match value.to_ascii_lowercase().as_str() {
        "normal" => Ok(ScalingType::Normal),
        "fit" => Ok(ScalingType::Fit),
        "absolute" => Ok(ScalingType::Absolute),
        "fill" => Ok(ScalingType::Fill),
        _ => Err("expected normal, fit, absolute, or fill".to_string()),
    }
}

fn parse_pair(value: &str) -> Result<(f32, f32), String> {
    let (left, right) = value
        .split_once(['x', 'X', ','])
        .ok_or_else(|| "expected pair like 2x2".to_string())?;
    Ok((
        left.parse::<f32>().map_err(|err| err.to_string())?,
        right.parse::<f32>().map_err(|err| err.to_string())?,
    ))
}

fn parse_size(value: &str) -> Result<EffectGraphSize, String> {
    let (width, height) = value
        .split_once(['x', 'X', ','])
        .ok_or_else(|| "expected size like 1920x1080".to_string())?;
    Ok(EffectGraphSize::new(
        width.parse::<u32>().map_err(|err| err.to_string())?,
        height.parse::<u32>().map_err(|err| err.to_string())?,
    ))
}

fn parse_crop(value: &str) -> Result<[u32; 4], String> {
    let parts = value
        .split([',', 'x', 'X'])
        .map(str::trim)
        .map(str::parse::<u32>)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|err| err.to_string())?;
    let [left, top, width, height]: [u32; 4] = parts
        .try_into()
        .map_err(|_| "expected crop like left,top,width,height".to_string())?;
    if width == 0 || height == 0 {
        return Err("crop width and height must be non-zero".to_string());
    }
    Ok([left, top, width, height])
}

fn parse_cursor_mode(value: &str) -> Result<CursorMode, String> {
    match value.to_ascii_lowercase().as_str() {
        "hidden" => Ok(CursorMode::Hidden),
        "embedded" => Ok(CursorMode::Embedded),
        "metadata" => Ok(CursorMode::Metadata),
        _ => Err("expected hidden, embedded, or metadata".to_string()),
    }
}

fn format_mode(mode: &ScalingMode) -> String {
    let effects = mode
        .effects
        .iter()
        .map(|effect| {
            if effect.parameters.is_empty() {
                effect.name.clone()
            } else {
                format!("{} {:?}", effect.name, effect.parameters)
            }
        })
        .collect::<Vec<_>>()
        .join(" -> ");
    format!("{}: {}", mode.name, effects)
}

fn write_report(path: &Path, compile: bool, rows: &[(String, String, String)]) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut text = String::from("# MagpieFX Compatibility Report\n\n");
    text.push_str(if compile {
        "| Effect | Parse | Compile |\n| --- | --- | --- |\n"
    } else {
        "| Effect | Parse | Notes |\n| --- | --- | --- |\n"
    });
    for (effect, parse, detail) in rows {
        text.push_str(&format!(
            "| `{}` | {} | {} |\n",
            effect,
            parse,
            detail.replace('|', "\\|")
        ));
    }
    fs::write(path, text)?;
    Ok(())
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

fn run_capture_smoke(
    mut capture: GStreamerPipeWireCapture,
    frame_count: u32,
    timeout: Duration,
) -> Result<()> {
    capture.start().context("starting GStreamer capture")?;
    let deadline = Instant::now() + timeout;
    let mut received = 0u32;

    while received < frame_count && Instant::now() < deadline {
        if let Some(frame) = capture.next_frame().context("pulling captured frame")? {
            received += 1;
            println!("  frame {received}: {}", format_frame(&frame));
        } else {
            thread::sleep(Duration::from_millis(8));
        }
    }

    if received < frame_count {
        bail!("captured {received}/{frame_count} frames before timeout");
    }
    Ok(())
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
        eprintln!(
            "stats: frames={} fps={:.1} avg={:.1} last={}",
            self.frames,
            recent_fps,
            avg_fps,
            format_frame(frame)
        );
        self.last_emit = now;
        self.last_emit_frames = self.frames;
    }
}

fn run_presenter(
    mut capture: GStreamerPipeWireCapture,
    mut first_frame: Option<CapturedFrame>,
    options: PresenterOptions,
    input_tx: Option<mpsc::UnboundedSender<PresenterInputEvent>>,
    input_mapper: Option<SharedInputMapper>,
    stats_interval: Option<Duration>,
) -> Result<()> {
    let mut stats = CaptureStats::new(stats_interval);
    run_cpu_frame_presenter_with_input(
        options,
        move || {
            if let Some(frame) = first_frame.take() {
                record_captured_frame(&mut stats, &input_mapper, &frame)?;
                return captured_frame_to_cpu(frame).map(Some);
            }
            match capture.next_frame() {
                Ok(Some(frame)) => {
                    record_captured_frame(&mut stats, &input_mapper, &frame)?;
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

fn record_captured_frame(
    stats: &mut CaptureStats,
    input_mapper: &Option<SharedInputMapper>,
    frame: &CapturedFrame,
) -> std::result::Result<(), String> {
    stats.record(frame);
    if let Some(input_mapper) = input_mapper {
        input_mapper
            .lock()
            .map_err(|_| "input mapper lock poisoned".to_string())?
            .source_size = (frame.width, frame.height);
    }
    Ok(())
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
        while let Some(event) = rx.recv().await {
            let mapper = match mapper.lock() {
                Ok(mapper) => *mapper,
                Err(_) => {
                    eprintln!("input forwarding failed: input mapper lock poisoned");
                    continue;
                }
            };
            if let Err(err) = forward_input_event(&input, &mapper, event).await {
                eprintln!("input forwarding failed: {err}");
            }
        }
    });
    Ok(tx)
}

async fn forward_input_event(
    input: &XdgRemoteDesktopInput,
    mapper: &InputMapper,
    event: PresenterInputEvent,
) -> std::result::Result<(), magpie_portal::PortalError> {
    match event {
        PresenterInputEvent::PointerMoved { x, y } => {
            let position = mapper.dest_to_source(PointerPosition { x, y });
            input.pointer_position(position).await
        }
        PresenterInputEvent::PointerButton { button, state } => {
            input
                .pointer_button(evdev_button(button), portal_button_state(state))
                .await
        }
        PresenterInputEvent::MouseWheel { dx, dy } => input.pointer_axis(dx, dy).await,
        PresenterInputEvent::Keyboard {
            physical_key,
            native_keycode,
            state,
        } => {
            if let Some(keycode) = native_keycode
                .and_then(xkb_to_evdev_keycode)
                .or_else(|| presenter_physical_key_to_evdev(&physical_key))
            {
                input.keyboard_key(keycode, portal_key_state(state)).await?;
            }
            Ok(())
        }
    }
}

fn portal_button_state(state: PresenterButtonState) -> PointerButtonState {
    match state {
        PresenterButtonState::Pressed => PointerButtonState::Pressed,
        PresenterButtonState::Released => PointerButtonState::Released,
    }
}

fn portal_key_state(state: PresenterButtonState) -> KeyState {
    match state {
        PresenterButtonState::Pressed => KeyState::Pressed,
        PresenterButtonState::Released => KeyState::Released,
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

fn write_captured_frame(path: &Path, frame: &CapturedFrame) -> Result<()> {
    let bytes = captured_frame_to_ppm(frame)?;
    fs::write(path, bytes).with_context(|| format!("writing captured frame to {}", path.display()))
}

fn captured_frame_to_ppm(frame: &CapturedFrame) -> Result<Vec<u8>> {
    let FrameData::Cpu(data) = &frame.data else {
        bail!("captured frame is DMABuf-backed; use --no-dmabuf or CPU fallback to export PPM");
    };
    if frame.width == 0 || frame.height == 0 {
        bail!(
            "captured frame has invalid size {}x{}",
            frame.width,
            frame.height
        );
    }
    let row_pixels = frame.width as usize;
    let min_stride = row_pixels * 4;
    if frame.stride < min_stride {
        bail!(
            "captured frame stride {} is smaller than required row size {}",
            frame.stride,
            min_stride
        );
    }
    let required = frame
        .stride
        .saturating_mul(frame.height.saturating_sub(1) as usize)
        .saturating_add(min_stride);
    if data.len() < required {
        bail!(
            "captured frame has {} bytes, but {} bytes are required",
            data.len(),
            required
        );
    }

    let mut out = format!("P6\n{} {}\n255\n", frame.width, frame.height).into_bytes();
    out.reserve(row_pixels * frame.height as usize * 3);
    for row in 0..frame.height as usize {
        let row_start = row * frame.stride;
        for col in 0..row_pixels {
            let pixel = row_start + col * 4;
            match frame.format {
                PixelFormat::Rgba8 => out.extend_from_slice(&data[pixel..pixel + 3]),
                PixelFormat::Bgra8 => {
                    out.push(data[pixel + 2]);
                    out.push(data[pixel + 1]);
                    out.push(data[pixel]);
                }
            }
        }
    }
    Ok(out)
}

fn captured_frame_to_cpu(frame: CapturedFrame) -> Result<CpuFrame, String> {
    let format = match frame.format {
        PixelFormat::Rgba8 => CpuFrameFormat::Rgba8,
        PixelFormat::Bgra8 => CpuFrameFormat::Bgra8,
    };
    let FrameData::Cpu(data) = frame.data else {
        return Err("DMABuf direct presenter import is not implemented yet".to_string());
    };
    Ok(CpuFrame {
        width: frame.width,
        height: frame.height,
        stride: frame.stride,
        format,
        data,
    })
}

fn format_frame(frame: &CapturedFrame) -> String {
    let bytes = match &frame.data {
        FrameData::Cpu(data) => format!("cpu={} bytes", data.len()),
        FrameData::DmaBuf {
            fd,
            offset,
            stride,
            modifier,
        } => format!("dmabuf fd={fd} offset={offset} stride={stride} modifier={modifier:?}"),
    };
    let pts = frame
        .pts
        .map(|pts| format!(" pts={}ms", pts.as_millis()))
        .unwrap_or_default();
    format!(
        "{}x{} {} stride={} {bytes}{pts}",
        frame.width,
        frame.height,
        display_format(frame.format),
        frame.stride
    )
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

    #[test]
    fn capture_source_region_uses_portal_stream_size() {
        let (size, origin) =
            capture_source_region(Some((1920, 1080)), None, EffectGraphSize::new(1280, 720));

        assert_eq!(size, (1920, 1080));
        assert_eq!(origin, (0, 0));
    }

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
    fn stats_interval_zero_disables_reporting() {
        assert_eq!(stats_interval(0), None);
        assert_eq!(stats_interval(250), Some(Duration::from_millis(250)));
    }

    #[test]
    fn captured_frames_update_input_mapper_source_size() {
        let mapper = Arc::new(Mutex::new(InputMapper {
            source_size: (320, 180),
            source_origin: (10, 20),
            dest_size: (640, 360),
        }));
        let frame = CapturedFrame {
            width: 800,
            height: 450,
            format: PixelFormat::Rgba8,
            stride: 3200,
            pts: None,
            data: FrameData::Cpu(Vec::new()),
        };
        let mut stats = CaptureStats::new(None);

        record_captured_frame(&mut stats, &Some(mapper.clone()), &frame).unwrap();

        let mapper = mapper.lock().unwrap();
        assert_eq!(mapper.source_size, (800, 450));
        assert_eq!(mapper.source_origin, (10, 20));
        assert_eq!(mapper.dest_size, (640, 360));
    }

    #[test]
    fn parses_cursor_modes() {
        assert_eq!(parse_cursor_mode("hidden").unwrap(), CursorMode::Hidden);
        assert_eq!(parse_cursor_mode("EMBEDDED").unwrap(), CursorMode::Embedded);
        assert_eq!(parse_cursor_mode("metadata").unwrap(), CursorMode::Metadata);
        assert!(parse_cursor_mode("warp").is_err());
    }

    #[test]
    fn ignore_restore_token_only_changes_runtime_capture() {
        let mut config = Config::default();
        config.capture.restore_token = Some("saved".to_string());
        let mut capture = config.capture.clone();

        let cleared = apply_restore_token_options(&mut config, &mut capture, false, true);

        assert!(!cleared);
        assert_eq!(config.capture.restore_token.as_deref(), Some("saved"));
        assert_eq!(capture.restore_token, None);
    }

    #[test]
    fn clear_restore_token_updates_config_and_capture() {
        let mut config = Config::default();
        config.capture.restore_token = Some("saved".to_string());
        let mut capture = config.capture.clone();

        let cleared = apply_restore_token_options(&mut config, &mut capture, true, false);

        assert!(cleared);
        assert_eq!(config.capture.restore_token, None);
        assert_eq!(capture.restore_token, None);
    }

    #[test]
    fn resolves_custom_scaling_mode_from_config() {
        let mut config = Config::default();
        config.scaling_modes = vec![ScalingMode {
            name: "My Chain".to_string(),
            effects: vec![EffectOption::new("Nearest")],
        }];

        let effects = resolve_scaling_mode(&config, "my chain").expect("mode should resolve");

        assert_eq!(effects.len(), 1);
        assert_eq!(effects[0].name, "Nearest");
    }

    #[test]
    fn exports_rgba_cpu_frame_as_ppm() {
        let frame = CapturedFrame {
            width: 2,
            height: 1,
            format: PixelFormat::Rgba8,
            stride: 8,
            pts: None,
            data: FrameData::Cpu(vec![1, 2, 3, 255, 4, 5, 6, 255]),
        };

        let ppm = captured_frame_to_ppm(&frame).expect("ppm should export");

        assert_eq!(ppm, b"P6\n2 1\n255\n\x01\x02\x03\x04\x05\x06");
    }

    #[test]
    fn exports_bgra_cpu_frame_as_ppm_rgb() {
        let frame = CapturedFrame {
            width: 1,
            height: 1,
            format: PixelFormat::Bgra8,
            stride: 4,
            pts: None,
            data: FrameData::Cpu(vec![3, 2, 1, 255]),
        };

        let ppm = captured_frame_to_ppm(&frame).expect("ppm should export");

        assert_eq!(ppm, b"P6\n1 1\n255\n\x01\x02\x03");
    }
}
