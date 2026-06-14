use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand};
use magpie_capture::{CapturedFrame, FrameData, PixelFormat};
use magpie_core::{
    CaptureOptions, CaptureSourcePolicy, Config, CursorMode, EffectGraphSize, EffectLibrary,
    EffectOption, InputMode, ScalingMode, ScalingType,
};
use magpie_render::{
    CpuFrame, CpuFrameFormat, DxcCompiler, OffscreenRgbaImage, PresenterWindowMode,
    render_compiled_effect_graph_to_buffer,
};
use magpie_runtime::{
    ScalePlanRequest, ScaleSessionEvent, ScaleSessionMode, ScaleSessionOutcome,
    ScaleSessionRequest, ScalingPlanSummary, plan_scale_effects, run_scale_session,
};
use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
    time::Duration,
};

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
    /// Render a deterministic test frame through an effect graph without portal capture.
    RenderSmoke(RenderSmokeArgs),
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
    /// Open the presenter as a borderless fullscreen window.
    #[arg(long)]
    fullscreen: bool,
    /// Directory for F12 presenter screenshots.
    #[arg(long)]
    screenshot_dir: Option<PathBuf>,
    /// Write one presenter screenshot after the first rendered frame.
    #[arg(long)]
    screenshot_on_start: bool,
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
    /// Fail if the portal returns a monitor or virtual stream instead of a window stream.
    #[arg(long)]
    require_window_source: bool,
    /// Start GStreamer and capture this many frames before exiting.
    #[arg(long, default_value_t = 0)]
    capture_smoke_frames: u32,
    /// Capture one frame to a binary PPM image and exit.
    #[arg(long)]
    capture_frame: Option<PathBuf>,
    /// Capture one frame, render it through the selected effect graph, write a binary PPM, and exit.
    #[arg(long)]
    capture_rendered_frame: Option<PathBuf>,
    /// Timeout for --capture-smoke-frames.
    #[arg(long, default_value_t = 3000)]
    capture_timeout_ms: u64,
    /// Timeout for portal window selection/session startup; 0 waits indefinitely.
    #[arg(long, default_value_t = 0)]
    portal_timeout_ms: u64,
    /// Print capture frame statistics while the presenter is running; 0 disables stats.
    #[arg(long, default_value_t = 0)]
    stats_interval_ms: u64,
}

#[derive(Debug, Args)]
struct RenderSmokeArgs {
    /// Render every configured scaling preset instead of one selected graph.
    #[arg(long)]
    all_presets: bool,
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
    /// Input test image size.
    #[arg(long, default_value = "320x180", value_parser = parse_size)]
    input_size: EffectGraphSize,
    /// Target rendered size.
    #[arg(long, default_value = "640x360", value_parser = parse_size)]
    target_size: EffectGraphSize,
    /// Override the effects directory.
    #[arg(long)]
    effects_dir: Option<PathBuf>,
    /// Path to the dxc executable.
    #[arg(long, default_value = "dxc")]
    dxc: PathBuf,
    /// Optional binary PPM output path.
    #[arg(long)]
    output: Option<PathBuf>,
    /// Assert the rendered output size, e.g. 1920x1080.
    #[arg(long, value_parser = parse_size)]
    expect_size: Option<EffectGraphSize>,
    /// Assert one rendered pixel as x,y=#rrggbb or x,y=#rrggbbaa. Can be repeated.
    #[arg(long = "expect-pixel", value_parser = parse_expected_pixel)]
    expected_pixels: Vec<ExpectedPixel>,
    /// Assert the SHA-256 digest of the rendered RGBA bytes.
    #[arg(long)]
    expect_sha256: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ExpectedPixel {
    x: u32,
    y: u32,
    rgba: [u8; 4],
}

trait EffectSelectionArgs {
    fn preset(&self) -> Option<&String>;
    fn effect_names(&self) -> &[String];
    fn scaling_type(&self) -> Option<ScalingType>;
    fn scale(&self) -> Option<(f32, f32)>;
}

impl EffectSelectionArgs for ScaleArgs {
    fn preset(&self) -> Option<&String> {
        self.preset.as_ref()
    }

    fn effect_names(&self) -> &[String] {
        &self.effects
    }

    fn scaling_type(&self) -> Option<ScalingType> {
        self.scaling_type
    }

    fn scale(&self) -> Option<(f32, f32)> {
        self.scale
    }
}

impl EffectSelectionArgs for RenderSmokeArgs {
    fn preset(&self) -> Option<&String> {
        self.preset.as_ref()
    }

    fn effect_names(&self) -> &[String] {
        &self.effects
    }

    fn scaling_type(&self) -> Option<ScalingType> {
        self.scaling_type
    }

    fn scale(&self) -> Option<(f32, f32)> {
        self.scale
    }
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
        Command::RenderSmoke(args) => render_smoke(args),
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
    validate_scale_output_modes(&args)?;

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
    if args.require_window_source {
        capture.source_policy = CaptureSourcePolicy::WindowRequired;
    }

    println!("Session configuration");
    println!("  config: {}", config_path.display());
    println!("  effects dir: {}", library.effects_dir().display());
    println!(
        "  target: {}x{}",
        args.target_size.width, args.target_size.height
    );
    let window_mode = if args.fullscreen {
        PresenterWindowMode::BorderlessFullscreen
    } else {
        PresenterWindowMode::Windowed
    };
    println!("  window mode: {window_mode:?}");
    if let Some(screenshot_dir) = &args.screenshot_dir {
        println!("  screenshots: {} (F12)", screenshot_dir.display());
        if args.screenshot_on_start {
            println!("  screenshot on start: enabled");
        }
    }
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
    if args.portal_timeout_ms > 0 {
        println!("  portal timeout: {}ms", args.portal_timeout_ms);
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
    println!("  source policy: {:?}", capture.source_policy);

    if args.dry_run {
        let plan = plan_scale_effects(&ScalePlanRequest {
            effects: effects.clone(),
            library: library.clone(),
            input_size: args.input_size,
            target_size: args.target_size,
            dxc: args.dxc.clone(),
            compile_effects: args.compile_effects,
            validate_pipelines: args.validate_pipelines,
        })?;
        print_runtime_scaling_plan("planned", &plan.summary);
        println!("  presenter filter: {:?}", plan.presenter_filter);
        if let Some(summary) = plan.compiled_summary {
            print_compiled_graph_summary(&summary);
        }
        if let Some(summary) = plan.pipeline_validation {
            print_pipeline_validation_summary(&summary);
        }

        return Ok(());
    }

    let mode = if args.capture_frame.is_some() {
        ScaleSessionMode::CaptureFrame
    } else if args.capture_rendered_frame.is_some() {
        ScaleSessionMode::RenderFrame
    } else if args.capture_smoke_frames > 0 {
        ScaleSessionMode::CaptureSmoke {
            frame_count: args.capture_smoke_frames,
        }
    } else {
        ScaleSessionMode::Present
    };
    let input_mode = if args.no_input || !matches!(&mode, ScaleSessionMode::Present) {
        InputMode::Disabled
    } else {
        config.input.clone()
    };
    let request = ScaleSessionRequest {
        capture,
        input_mode,
        effects: effects.clone(),
        library: library.clone(),
        target_size: args.target_size,
        input_size_hint: args.input_size,
        dxc: args.dxc.clone(),
        validate_pipelines: args.validate_pipelines,
        portal_timeout: timeout_from_millis(args.portal_timeout_ms),
        capture_timeout: Duration::from_millis(args.capture_timeout_ms),
        stats_interval: stats_interval(args.stats_interval_ms),
        window_title: "Magpie Linux".to_string(),
        window_mode,
        screenshot_dir: args.screenshot_dir.clone(),
        screenshot_on_start: args.screenshot_on_start,
        mode,
    };
    let outcome = run_scale_session(request, |event| {
        handle_scale_session_event(event, &config_path, &mut config)
    })
    .await?;

    match outcome {
        ScaleSessionOutcome::CapturedFrame(frame) => {
            if let Some(path) = args.capture_frame.as_ref() {
                write_captured_frame(path, &frame)?;
                println!("Captured frame written to {}", path.display());
            }
        }
        ScaleSessionOutcome::RenderedFrame(image) => {
            if let Some(path) = args.capture_rendered_frame.as_ref() {
                write_rendered_frame(path, &image)?;
                println!(
                    "Rendered frame written to {} ({}x{}, sha256={})",
                    path.display(),
                    image.width,
                    image.height,
                    sha256_hex(&image.data)
                );
            }
        }
        ScaleSessionOutcome::Presented | ScaleSessionOutcome::SmokeCaptured { .. } => {}
    }
    Ok(())
}

fn render_smoke(args: RenderSmokeArgs) -> Result<()> {
    let config = Config::load_or_default(Config::path())?;
    let effects_dir = args
        .effects_dir
        .clone()
        .unwrap_or(config.effects_dir.clone());
    let library = EffectLibrary::new(effects_dir);
    if args.all_presets {
        return render_smoke_all_presets(&args, &config, library);
    }
    let mut effects = resolve_effects(&args, &config)?;
    apply_params(&mut effects, &args.params)?;

    println!("Render smoke");
    println!("  effects dir: {}", library.effects_dir().display());
    println!(
        "  input: {}x{}",
        args.input_size.width, args.input_size.height
    );
    println!(
        "  target: {}x{}",
        args.target_size.width, args.target_size.height
    );

    let plan = plan_scale_effects(&ScalePlanRequest {
        effects,
        library,
        input_size: args.input_size,
        target_size: args.target_size,
        dxc: args.dxc,
        compile_effects: true,
        validate_pipelines: false,
    })?;
    print_runtime_scaling_plan("test", &plan.summary);
    println!("  presenter filter: {:?}", plan.presenter_filter);
    if let Some(summary) = &plan.compiled_summary {
        print_compiled_graph_summary(summary);
    }

    let compiled_graph = plan
        .compiled_graph
        .ok_or_else(|| anyhow::anyhow!("render smoke did not compile an effect graph"))?;
    let frame = test_cpu_frame(args.input_size);
    let output = render_compiled_effect_graph_to_buffer(compiled_graph, &frame)?;
    let image = output.to_rgba8()?;
    println!(
        "  rendered: {}x{} {:?} readback stride={} rgba stride={}",
        output.size.width, output.size.height, output.format, output.bytes_per_row, image.stride
    );
    let rendered_sha256 = sha256_hex(&image.data);
    println!("  sha256: {rendered_sha256}");
    verify_render_smoke_expectations(
        &image,
        args.expect_size,
        &args.expected_pixels,
        args.expect_sha256.as_deref(),
    )?;
    if args.expect_size.is_some()
        || !args.expected_pixels.is_empty()
        || args.expect_sha256.is_some()
    {
        println!("  expectations: ok");
    }

    if let Some(path) = &args.output {
        fs::write(path, image.to_ppm())
            .with_context(|| format!("writing render smoke PPM to {}", path.display()))?;
        println!("Render smoke written to {}", path.display());
    }
    Ok(())
}

fn render_smoke_all_presets(
    args: &RenderSmokeArgs,
    config: &Config,
    library: EffectLibrary,
) -> Result<()> {
    validate_all_presets_render_args(args)?;

    println!("Render smoke presets");
    println!("  effects dir: {}", library.effects_dir().display());
    println!(
        "  input: {}x{}",
        args.input_size.width, args.input_size.height
    );
    println!(
        "  target: {}x{}",
        args.target_size.width, args.target_size.height
    );

    let mut rendered = 0usize;
    for mode in &config.scaling_modes {
        println!("Preset: {}", mode.name);
        let plan = plan_scale_effects(&ScalePlanRequest {
            effects: mode.effects.clone(),
            library: library.clone(),
            input_size: args.input_size,
            target_size: args.target_size,
            dxc: args.dxc.clone(),
            compile_effects: true,
            validate_pipelines: false,
        })
        .with_context(|| format!("planning preset `{}`", mode.name))?;
        print_runtime_scaling_plan("test", &plan.summary);
        println!("  presenter filter: {:?}", plan.presenter_filter);
        if let Some(summary) = &plan.compiled_summary {
            print_compiled_graph_summary(summary);
        }

        let compiled_graph = plan.compiled_graph.ok_or_else(|| {
            anyhow::anyhow!("render smoke did not compile preset `{}`", mode.name)
        })?;
        let frame = test_cpu_frame(args.input_size);
        let output = render_compiled_effect_graph_to_buffer(compiled_graph, &frame)
            .with_context(|| format!("rendering preset `{}`", mode.name))?;
        let image = output
            .to_rgba8()
            .with_context(|| format!("reading preset `{}` output", mode.name))?;
        verify_render_smoke_expectations(&image, args.expect_size, &[], None)?;
        println!(
            "  rendered: {}x{} {:?} readback stride={} rgba stride={}",
            output.size.width,
            output.size.height,
            output.format,
            output.bytes_per_row,
            image.stride
        );
        println!("  sha256: {}", sha256_hex(&image.data));
        rendered += 1;
    }

    println!(
        "Rendered {rendered}/{} configured presets",
        config.scaling_modes.len()
    );
    Ok(())
}

fn validate_all_presets_render_args(args: &RenderSmokeArgs) -> Result<()> {
    if args.preset.is_some() {
        bail!("--all-presets cannot be combined with --preset");
    }
    if !args.effects.is_empty() {
        bail!("--all-presets cannot be combined with --effect");
    }
    if !args.params.is_empty() {
        bail!("--all-presets cannot be combined with --param");
    }
    if args.scaling_type.is_some() || args.scale.is_some() {
        bail!("--all-presets cannot be combined with --scaling-type or --scale");
    }
    if args.output.is_some() {
        bail!("--all-presets cannot write one --output file");
    }
    if !args.expected_pixels.is_empty() {
        bail!("--all-presets cannot use --expect-pixel");
    }
    if args.expect_sha256.is_some() {
        bail!("--all-presets cannot use one --expect-sha256 value");
    }
    Ok(())
}

fn test_cpu_frame(size: EffectGraphSize) -> CpuFrame {
    let width = size.width.max(1);
    let height = size.height.max(1);
    let stride = width as usize * 4;
    let mut data = Vec::with_capacity(stride * height as usize);
    for y in 0..height {
        for x in 0..width {
            let r = scale_to_u8(x, width);
            let g = scale_to_u8(y, height);
            let checker = (((x / 16) + (y / 16)) % 2) as u8;
            let b = if checker == 0 { 48 } else { 220 };
            data.extend_from_slice(&[r, g, b, 255]);
        }
    }
    CpuFrame {
        width,
        height,
        stride,
        format: CpuFrameFormat::Rgba8,
        data,
    }
}

fn scale_to_u8(value: u32, extent: u32) -> u8 {
    if extent <= 1 {
        return 0;
    }
    ((value as f32 / (extent - 1) as f32) * 255.0).round() as u8
}

fn verify_render_smoke_expectations(
    image: &OffscreenRgbaImage,
    expected_size: Option<EffectGraphSize>,
    expected_pixels: &[ExpectedPixel],
    expected_sha256: Option<&str>,
) -> Result<()> {
    if let Some(size) = expected_size
        && (image.width != size.width || image.height != size.height)
    {
        bail!(
            "rendered size {}x{} did not match expected {}x{}",
            image.width,
            image.height,
            size.width,
            size.height
        );
    }

    for expected in expected_pixels {
        if expected.x >= image.width || expected.y >= image.height {
            bail!(
                "expected pixel {},{} is outside rendered image {}x{}",
                expected.x,
                expected.y,
                image.width,
                image.height
            );
        }
        let offset = expected.y as usize * image.stride + expected.x as usize * 4;
        let actual = image
            .data
            .get(offset..offset + 4)
            .ok_or_else(|| anyhow::anyhow!("rendered image data ended before pixel {offset}"))?;
        if actual != expected.rgba {
            bail!(
                "pixel {},{} was {}, expected {}",
                expected.x,
                expected.y,
                format_rgba(actual),
                format_rgba(&expected.rgba)
            );
        }
    }
    if let Some(expected_sha256) = expected_sha256 {
        let expected_sha256 = normalize_sha256_hex(expected_sha256)?;
        let actual_sha256 = sha256_hex(&image.data);
        if actual_sha256 != expected_sha256 {
            bail!("rendered sha256 was {actual_sha256}, expected {expected_sha256}");
        }
    }
    Ok(())
}

fn normalize_sha256_hex(value: &str) -> Result<String> {
    let value = value.trim();
    let value = value.strip_prefix("sha256:").unwrap_or(value);
    if value.len() != 64 || !value.as_bytes().iter().all(|byte| byte.is_ascii_hexdigit()) {
        bail!("expected a 64-character SHA-256 hex digest");
    }
    Ok(value.to_ascii_lowercase())
}

fn sha256_hex(data: &[u8]) -> String {
    const H0: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    let mut h = H0;
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity((data.len() + 72).div_ceil(64) * 64);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() + 8) % 64 != 0 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for (idx, word) in chunk.chunks_exact(4).enumerate().take(16) {
            w[idx] = u32::from_be_bytes(word.try_into().expect("word has four bytes"));
        }
        for idx in 16..64 {
            let s0 =
                w[idx - 15].rotate_right(7) ^ w[idx - 15].rotate_right(18) ^ (w[idx - 15] >> 3);
            let s1 = w[idx - 2].rotate_right(17) ^ w[idx - 2].rotate_right(19) ^ (w[idx - 2] >> 10);
            w[idx] = w[idx - 16]
                .wrapping_add(s0)
                .wrapping_add(w[idx - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for idx in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[idx])
                .wrapping_add(w[idx]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    h.iter().map(|word| format!("{word:08x}")).collect()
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

fn timeout_from_millis(timeout_ms: u64) -> Option<Duration> {
    (timeout_ms > 0).then(|| Duration::from_millis(timeout_ms))
}

fn validate_scale_output_modes(args: &ScaleArgs) -> Result<()> {
    let selected = [
        args.capture_frame.is_some(),
        args.capture_rendered_frame.is_some(),
        args.capture_smoke_frames > 0,
    ]
    .into_iter()
    .filter(|selected| *selected)
    .count();
    if selected > 1 {
        bail!(
            "--capture-frame, --capture-rendered-frame, and --capture-smoke-frames are mutually exclusive"
        );
    }
    if selected > 0 && args.screenshot_dir.is_some() {
        bail!("--screenshot-dir is only available while the presenter is running");
    }
    if args.screenshot_on_start && args.screenshot_dir.is_none() {
        bail!("--screenshot-on-start requires --screenshot-dir");
    }
    Ok(())
}

fn handle_scale_session_event(
    event: ScaleSessionEvent,
    config_path: &Path,
    config: &mut Config,
) -> Result<()> {
    match event {
        ScaleSessionEvent::InputFallback { reason } => {
            eprintln!(
                "portal input unavailable ({reason}); retrying with capture-only portal session"
            );
        }
        ScaleSessionEvent::InputForwardingEnabled => {
            println!("  portal input: enabled");
        }
        ScaleSessionEvent::PortalSession(session) => {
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
                config.save(config_path).with_context(|| {
                    format!(
                        "saving refreshed restore token to {}",
                        config_path.display()
                    )
                })?;
                println!("  restore token: refreshed in {}", config_path.display());
            }
        }
        ScaleSessionEvent::NonWindowSource { source_type } => {
            eprintln!(
                "portal returned a {source_type:?} stream; window source was requested, but the backend may expose monitor streams for RemoteDesktop sessions"
            );
        }
        ScaleSessionEvent::GStreamerPipeline(description) => {
            println!("GStreamer pipeline: {description}");
        }
        ScaleSessionEvent::CaptureFrame { index, frame } => {
            if index == 1 {
                println!("  first frame: {frame}");
            } else {
                println!("  frame {index}: {frame}");
            }
        }
        ScaleSessionEvent::ScalingPlan(plan) => print_runtime_scaling_plan("captured", &plan),
        ScaleSessionEvent::PresenterFilter(filter) => {
            println!("  presenter filter: {filter:?}");
        }
        ScaleSessionEvent::CompiledGraph(summary) => {
            print_compiled_graph_summary(&summary);
        }
        ScaleSessionEvent::ValidatedPipelines(summary) => {
            print_pipeline_validation_summary(&summary);
        }
    }
    Ok(())
}

fn print_compiled_graph_summary(summary: &magpie_runtime::CompiledGraphSummary) {
    println!(
        "  {}: {} nodes, {} passes, {} bytes SPIR-V",
        summary.label, summary.nodes, summary.passes, summary.spirv_bytes
    );
}

fn print_pipeline_validation_summary(summary: &magpie_runtime::PipelineValidationSummary) {
    println!(
        "  validated pipelines: {} nodes, {} passes",
        summary.nodes, summary.passes
    );
}

fn print_runtime_scaling_plan(input_label: &str, plan: &ScalingPlanSummary) {
    println!("Scaling plan");
    println!(
        "  input ({input_label}): {}x{}",
        plan.input_size.width, plan.input_size.height
    );
    for node in &plan.nodes {
        let suffix = if node.appended { " (auto Bicubic)" } else { "" };
        println!(
            "  {}. {}{}: {}x{} -> {}x{}",
            node.index,
            node.name,
            suffix,
            node.input_size.width,
            node.input_size.height,
            node.output_size.width,
            node.output_size.height
        );
    }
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

fn resolve_effects(args: &impl EffectSelectionArgs, config: &Config) -> Result<Vec<EffectOption>> {
    if !args.effect_names().is_empty() {
        let mut effects = args
            .effect_names()
            .iter()
            .map(EffectOption::new)
            .collect::<Vec<_>>();
        if let Some(last) = effects.last_mut() {
            if let Some(scaling_type) = args.scaling_type() {
                last.scaling_type = scaling_type;
            }
            if let Some(scale) = args.scale() {
                last.scale = scale;
            }
        }
        return Ok(effects);
    }

    let preset = args.preset().unwrap_or(&config.default_preset);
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

fn parse_expected_pixel(value: &str) -> Result<ExpectedPixel, String> {
    let (position, color) = value
        .split_once('=')
        .ok_or_else(|| "expected pixel like x,y=#rrggbb".to_string())?;
    let (x, y) = position
        .split_once([',', 'x', 'X'])
        .ok_or_else(|| "expected pixel position like x,y".to_string())?;
    Ok(ExpectedPixel {
        x: x.trim().parse::<u32>().map_err(|err| err.to_string())?,
        y: y.trim().parse::<u32>().map_err(|err| err.to_string())?,
        rgba: parse_rgba_hex(color.trim())?,
    })
}

fn parse_rgba_hex(value: &str) -> Result<[u8; 4], String> {
    let hex = value
        .strip_prefix('#')
        .or_else(|| value.strip_prefix("0x"))
        .or_else(|| value.strip_prefix("0X"))
        .unwrap_or(value);
    if hex.len() != 6 && hex.len() != 8 {
        return Err("expected color as #rrggbb or #rrggbbaa".to_string());
    }

    let channel = |start: usize| {
        u8::from_str_radix(&hex[start..start + 2], 16).map_err(|err| err.to_string())
    };
    Ok([
        channel(0)?,
        channel(2)?,
        channel(4)?,
        if hex.len() == 8 { channel(6)? } else { 255 },
    ])
}

fn format_rgba(rgba: &[u8]) -> String {
    format!(
        "#{:02x}{:02x}{:02x}{:02x}",
        rgba[0], rgba[1], rgba[2], rgba[3]
    )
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

fn write_captured_frame(path: &Path, frame: &CapturedFrame) -> Result<()> {
    let bytes = captured_frame_to_ppm(frame)?;
    fs::write(path, bytes).with_context(|| format!("writing captured frame to {}", path.display()))
}

fn write_rendered_frame(path: &Path, image: &OffscreenRgbaImage) -> Result<()> {
    fs::write(path, image.to_ppm())
        .with_context(|| format!("writing rendered frame to {}", path.display()))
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stats_interval_zero_disables_reporting() {
        assert_eq!(stats_interval(0), None);
        assert_eq!(stats_interval(250), Some(Duration::from_millis(250)));
    }

    #[test]
    fn timeout_zero_waits_indefinitely() {
        assert_eq!(timeout_from_millis(0), None);
        assert_eq!(timeout_from_millis(250), Some(Duration::from_millis(250)));
    }

    #[test]
    fn parses_capture_rendered_frame_scale_arg() {
        let cli = Cli::try_parse_from(["magpie", "scale", "--capture-rendered-frame", "out.ppm"])
            .expect("scale args should parse");

        let Command::Scale(args) = cli.command else {
            panic!("expected scale command");
        };
        assert_eq!(
            args.capture_rendered_frame.as_deref(),
            Some(Path::new("out.ppm"))
        );
        assert!(validate_scale_output_modes(&args).is_ok());
    }

    #[test]
    fn parses_screenshot_dir_scale_arg() {
        let cli = Cli::try_parse_from(["magpie", "scale", "--screenshot-dir", "/tmp/shots"])
            .expect("scale args should parse");

        let Command::Scale(args) = cli.command else {
            panic!("expected scale command");
        };
        assert_eq!(
            args.screenshot_dir.as_deref(),
            Some(Path::new("/tmp/shots"))
        );
        assert!(validate_scale_output_modes(&args).is_ok());
    }

    #[test]
    fn rejects_multiple_scale_output_modes() {
        let cli = Cli::try_parse_from([
            "magpie",
            "scale",
            "--capture-frame",
            "raw.ppm",
            "--capture-rendered-frame",
            "scaled.ppm",
        ])
        .expect("scale args should parse");

        let Command::Scale(args) = cli.command else {
            panic!("expected scale command");
        };
        let err = validate_scale_output_modes(&args).expect_err("output modes should conflict");

        assert!(err.to_string().contains("mutually exclusive"));
    }

    #[test]
    fn rejects_screenshot_dir_with_one_shot_output() {
        let cli = Cli::try_parse_from([
            "magpie",
            "scale",
            "--capture-rendered-frame",
            "scaled.ppm",
            "--screenshot-dir",
            "/tmp/shots",
        ])
        .expect("scale args should parse");

        let Command::Scale(args) = cli.command else {
            panic!("expected scale command");
        };
        let err =
            validate_scale_output_modes(&args).expect_err("screenshot dir should need presenter");

        assert!(err.to_string().contains("presenter"));
    }

    #[test]
    fn rejects_screenshot_on_start_without_screenshot_dir() {
        let cli = Cli::try_parse_from(["magpie", "scale", "--screenshot-on-start"])
            .expect("scale args should parse");

        let Command::Scale(args) = cli.command else {
            panic!("expected scale command");
        };
        let err = validate_scale_output_modes(&args).expect_err("screenshot-on-start needs a dir");

        assert!(err.to_string().contains("--screenshot-dir"));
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
    fn render_smoke_args_resolve_effect_overrides() {
        let config = Config::default();
        let args = RenderSmokeArgs {
            all_presets: false,
            preset: None,
            effects: vec!["Nearest".to_string()],
            params: Vec::new(),
            scaling_type: Some(ScalingType::Normal),
            scale: Some((2.0, 2.0)),
            input_size: EffectGraphSize::new(2, 2),
            target_size: EffectGraphSize::new(4, 4),
            effects_dir: None,
            dxc: PathBuf::from("dxc"),
            output: None,
            expect_size: None,
            expected_pixels: Vec::new(),
            expect_sha256: None,
        };

        let effects = resolve_effects(&args, &config).expect("effects should resolve");

        assert_eq!(effects.len(), 1);
        assert_eq!(effects[0].name, "Nearest");
        assert_eq!(effects[0].scaling_type, ScalingType::Normal);
        assert_eq!(effects[0].scale, (2.0, 2.0));
    }

    #[test]
    fn all_preset_render_smoke_rejects_single_graph_options() {
        let mut args = RenderSmokeArgs {
            all_presets: true,
            preset: None,
            effects: Vec::new(),
            params: Vec::new(),
            scaling_type: None,
            scale: None,
            input_size: EffectGraphSize::new(2, 2),
            target_size: EffectGraphSize::new(4, 4),
            effects_dir: None,
            dxc: PathBuf::from("dxc"),
            output: None,
            expect_size: None,
            expected_pixels: Vec::new(),
            expect_sha256: None,
        };

        assert!(validate_all_presets_render_args(&args).is_ok());
        args.effects.push("Nearest".to_string());
        assert!(validate_all_presets_render_args(&args).is_err());
        args.effects.clear();
        args.output = Some(PathBuf::from("out.ppm"));
        assert!(validate_all_presets_render_args(&args).is_err());
        args.output = None;
        args.expect_sha256 = Some("0".repeat(64));
        assert!(validate_all_presets_render_args(&args).is_err());
    }

    #[test]
    fn builds_deterministic_render_smoke_frame() {
        let frame = test_cpu_frame(EffectGraphSize::new(2, 2));

        assert_eq!(frame.width, 2);
        assert_eq!(frame.height, 2);
        assert_eq!(frame.stride, 8);
        assert_eq!(frame.format, CpuFrameFormat::Rgba8);
        assert_eq!(
            frame.data,
            vec![
                0, 0, 48, 255, 255, 0, 48, 255, 0, 255, 48, 255, 255, 255, 48, 255
            ]
        );
    }

    #[test]
    fn parses_render_smoke_expected_pixels() {
        assert_eq!(
            parse_expected_pixel("2,3=#0102ffaa").unwrap(),
            ExpectedPixel {
                x: 2,
                y: 3,
                rgba: [1, 2, 255, 170]
            }
        );
        assert_eq!(
            parse_expected_pixel("4x5=102030").unwrap(),
            ExpectedPixel {
                x: 4,
                y: 5,
                rgba: [16, 32, 48, 255]
            }
        );
        assert!(parse_expected_pixel("4,5=#12345").is_err());
        assert!(parse_expected_pixel("4=#123456").is_err());
    }

    #[test]
    fn verifies_render_smoke_expectations() {
        let image = OffscreenRgbaImage {
            width: 2,
            height: 1,
            stride: 8,
            data: vec![1, 2, 3, 255, 4, 5, 6, 128],
        };

        verify_render_smoke_expectations(
            &image,
            Some(EffectGraphSize::new(2, 1)),
            &[
                ExpectedPixel {
                    x: 0,
                    y: 0,
                    rgba: [1, 2, 3, 255],
                },
                ExpectedPixel {
                    x: 1,
                    y: 0,
                    rgba: [4, 5, 6, 128],
                },
            ],
            None,
        )
        .expect("expectations should match");
    }

    #[test]
    fn verifies_render_smoke_sha256_expectation() {
        let image = OffscreenRgbaImage {
            width: 1,
            height: 1,
            stride: 4,
            data: vec![1, 2, 3, 255],
        };
        let digest = sha256_hex(&image.data);

        verify_render_smoke_expectations(&image, None, &[], Some(&digest))
            .expect("sha256 expectation should match");
        verify_render_smoke_expectations(&image, None, &[], Some(&digest.to_ascii_uppercase()))
            .expect("sha256 expectation should be case-insensitive");
        verify_render_smoke_expectations(&image, None, &[], Some("sha256:abcd"))
            .expect_err("invalid sha256 should fail");
    }

    #[test]
    fn rejects_render_smoke_expectation_mismatches() {
        let image = OffscreenRgbaImage {
            width: 1,
            height: 1,
            stride: 4,
            data: vec![1, 2, 3, 255],
        };

        assert!(
            verify_render_smoke_expectations(&image, Some(EffectGraphSize::new(2, 1)), &[], None)
                .is_err()
        );
        assert!(
            verify_render_smoke_expectations(
                &image,
                None,
                &[ExpectedPixel {
                    x: 0,
                    y: 0,
                    rgba: [9, 2, 3, 255],
                }],
                None,
            )
            .is_err()
        );
        assert!(
            verify_render_smoke_expectations(
                &image,
                None,
                &[ExpectedPixel {
                    x: 1,
                    y: 0,
                    rgba: [1, 2, 3, 255],
                }],
                None,
            )
            .is_err()
        );
        assert!(
            verify_render_smoke_expectations(&image, None, &[], Some(&"0".repeat(64))).is_err()
        );
    }

    #[test]
    fn sha256_matches_standard_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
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
