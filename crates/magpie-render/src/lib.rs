use magpie_core::{
    EffectDesc, EffectError, EffectGraphSize, EffectLibrary, EffectOption, EffectParameterDesc,
    EffectParameterKind, EffectPassDesc, EffectPassStyle, EffectSamplerAddressType,
    EffectSamplerDesc, EffectSamplerFilterType, EffectTextureFormat, ScalingType, calc_output_size,
    calc_texture_sizes,
};
use std::{
    fs, io,
    path::{Path, PathBuf},
    process::Command,
    sync::Arc,
};

pub const HLSL_CBUFFER_BINDING_BASE: u32 = 0;
pub const HLSL_TEXTURE_BINDING_BASE: u32 = 64;
pub const HLSL_SAMPLER_BINDING_BASE: u32 = 128;
pub const HLSL_UAV_BINDING_BASE: u32 = 192;

pub fn effect_device_features() -> wgpu::Features {
    wgpu::Features::SPIRV_SHADER_PASSTHROUGH
        | wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES
}

#[derive(Debug, thiserror::Error)]
pub enum RenderError {
    #[error(transparent)]
    Effect(#[from] EffectError),
    #[error("failed to generate shader source: {0}")]
    Source(String),
    #[error("failed to run dxc: {0}")]
    Dxc(io::Error),
    #[error("dxc failed for {effect} pass {pass}: {stderr}")]
    DxcFailed {
        effect: String,
        pass: u32,
        stderr: String,
    },
    #[error("failed to read compiled SPIR-V: {0}")]
    ReadSpirv(io::Error),
    #[error("failed to create presenter window: {0}")]
    Window(String),
    #[error("failed to create wgpu surface: {0}")]
    Surface(String),
    #[error("failed to select a wgpu adapter: {0}")]
    Adapter(String),
    #[error("failed to create wgpu device: {0}")]
    Device(String),
    #[error("failed to create effect compute pipeline: {0}")]
    Pipeline(String),
    #[error("failed to parse DDS texture: {0}")]
    Dds(String),
    #[error("invalid effect parameter: {0}")]
    Parameter(String),
    #[error("presenter frame source failed: {0}")]
    FrameSource(String),
    #[error("presenter input sink failed: {0}")]
    InputSink(String),
    #[error("invalid CPU frame: {0}")]
    InvalidFrame(String),
    #[error("failed to read back rendered texture: {0}")]
    Readback(String),
    #[error("failed to write presenter screenshot: {0}")]
    Screenshot(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AppendBicubic {
    Disabled,
    WindowedFill,
    FullscreenFit,
}

#[derive(Debug, Clone)]
pub struct EffectNode {
    pub option: EffectOption,
    pub desc: EffectDesc,
    pub resource_dir: Option<PathBuf>,
    pub input_size: EffectGraphSize,
    pub output_size: EffectGraphSize,
    pub appended: bool,
}

#[derive(Debug, Clone)]
pub struct EffectGraph {
    pub nodes: Vec<EffectNode>,
    pub final_size: EffectGraphSize,
}

impl EffectGraph {
    pub fn build(
        library: &EffectLibrary,
        options: &[EffectOption],
        input_size: EffectGraphSize,
        target_size: EffectGraphSize,
        append_bicubic: AppendBicubic,
    ) -> Result<Self, RenderError> {
        let mut nodes = Vec::with_capacity(options.len() + 1);
        let mut current_size = input_size;

        for option in options {
            let desc = library.load(&option.name)?;
            let resource_dir = library
                .path_for(&option.name)
                .parent()
                .map(Path::to_path_buf);
            let output_size = calc_output_size(&desc, option, current_size, target_size)?;
            nodes.push(EffectNode {
                option: option.clone(),
                desc,
                resource_dir,
                input_size: current_size,
                output_size,
                appended: false,
            });
            current_size = output_size;
        }

        if append_bicubic != AppendBicubic::Disabled && current_size != target_size {
            let scaling_type = match append_bicubic {
                AppendBicubic::WindowedFill => ScalingType::Fill,
                AppendBicubic::FullscreenFit => ScalingType::Fit,
                AppendBicubic::Disabled => ScalingType::Normal,
            };
            let mut option = EffectOption::new("Bicubic");
            option.scaling_type = scaling_type;
            option.parameters.insert("paramB".to_string(), 0.0);
            option.parameters.insert("paramC".to_string(), 0.5);
            let desc = library.load("Bicubic")?;
            let resource_dir = library.path_for("Bicubic").parent().map(Path::to_path_buf);
            let output_size = calc_output_size(&desc, &option, current_size, target_size)?;
            nodes.push(EffectNode {
                option,
                desc,
                resource_dir,
                input_size: current_size,
                output_size,
                appended: true,
            });
            current_size = output_size;
        }

        Ok(Self {
            nodes,
            final_size: current_size,
        })
    }
}

#[derive(Debug, Clone)]
pub struct CompiledEffectPass {
    pub effect_name: String,
    pub pass_index: u32,
    pub inputs: Vec<usize>,
    pub outputs: Vec<usize>,
    pub num_threads: [u32; 3],
    pub block_size: [u32; 2],
    pub style: EffectPassStyle,
    pub spirv: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct CompiledEffectTexture {
    pub name: String,
    pub size: Option<EffectGraphSize>,
    pub format: EffectTextureFormat,
    pub source: Option<String>,
    pub source_path: Option<PathBuf>,
}

#[derive(Debug, Clone)]
pub struct CompiledEffectNode {
    pub option: EffectOption,
    pub input_size: EffectGraphSize,
    pub output_size: EffectGraphSize,
    pub appended: bool,
    pub textures: Vec<CompiledEffectTexture>,
    pub samplers: Vec<EffectSamplerDesc>,
    pub params: Vec<EffectParameterDesc>,
    pub uses_dynamic: bool,
    pub passes: Vec<CompiledEffectPass>,
}

#[derive(Debug, Clone)]
pub struct CompiledEffectGraph {
    pub nodes: Vec<CompiledEffectNode>,
    pub final_size: EffectGraphSize,
}

impl CompiledEffectGraph {
    pub fn pass_count(&self) -> usize {
        self.nodes.iter().map(|node| node.passes.len()).sum()
    }

    pub fn input_size(&self) -> Option<EffectGraphSize> {
        self.nodes.first().map(|node| node.input_size)
    }

    pub fn final_size(&self) -> EffectGraphSize {
        self.final_size
    }
}

#[derive(Debug, Clone)]
pub struct GeneratedPassSource {
    pub effect_name: String,
    pub pass_index: u32,
    pub source: String,
}

#[derive(Debug, Clone, Copy)]
pub struct ShaderGenerationOptions {
    pub fp16: bool,
    pub inline_params: bool,
}

pub fn generate_pass_sources(
    desc: &EffectDesc,
    options: ShaderGenerationOptions,
) -> Result<Vec<GeneratedPassSource>, RenderError> {
    let cbuffer = generate_cbuffer(desc, options.inline_params);
    desc.passes
        .iter()
        .map(|pass| {
            let source = generate_pass_source(desc, pass, &cbuffer, options)?;
            Ok(GeneratedPassSource {
                effect_name: desc.name.clone(),
                pass_index: pass.index,
                source,
            })
        })
        .collect()
}

pub fn preferred_texture_format() -> wgpu::TextureFormat {
    wgpu::TextureFormat::Bgra8UnormSrgb
}

pub fn wgpu_texture_format(format: EffectTextureFormat) -> wgpu::TextureFormat {
    match format {
        EffectTextureFormat::R32G32B32A32Float => wgpu::TextureFormat::Rgba32Float,
        EffectTextureFormat::R16G16B16A16Float => wgpu::TextureFormat::Rgba16Float,
        EffectTextureFormat::R16G16B16A16Unorm => wgpu::TextureFormat::Rgba16Unorm,
        EffectTextureFormat::R16G16B16A16Snorm => wgpu::TextureFormat::Rgba16Snorm,
        EffectTextureFormat::R32G32Float => wgpu::TextureFormat::Rg32Float,
        EffectTextureFormat::R10G10B10A2Unorm => wgpu::TextureFormat::Rgb10a2Unorm,
        EffectTextureFormat::R11G11B10Float => wgpu::TextureFormat::Rg11b10Ufloat,
        EffectTextureFormat::R8G8B8A8Unorm | EffectTextureFormat::Unknown => {
            wgpu::TextureFormat::Rgba8Unorm
        }
        EffectTextureFormat::R8G8B8A8Snorm => wgpu::TextureFormat::Rgba8Snorm,
        EffectTextureFormat::R16G16Float => wgpu::TextureFormat::Rg16Float,
        EffectTextureFormat::R16G16Unorm => wgpu::TextureFormat::Rg16Unorm,
        EffectTextureFormat::R16G16Snorm => wgpu::TextureFormat::Rg16Snorm,
        EffectTextureFormat::R32Float => wgpu::TextureFormat::R32Float,
        EffectTextureFormat::R8G8Unorm => wgpu::TextureFormat::Rg8Unorm,
        EffectTextureFormat::R8G8Snorm => wgpu::TextureFormat::Rg8Snorm,
        EffectTextureFormat::R16Float => wgpu::TextureFormat::R16Float,
        EffectTextureFormat::R16Unorm => wgpu::TextureFormat::R16Unorm,
        EffectTextureFormat::R16Snorm => wgpu::TextureFormat::R16Snorm,
        EffectTextureFormat::R8Unorm => wgpu::TextureFormat::R8Unorm,
        EffectTextureFormat::R8Snorm => wgpu::TextureFormat::R8Snorm,
    }
}

pub fn wgpu_storage_texture_format(format: EffectTextureFormat) -> wgpu::TextureFormat {
    match format {
        EffectTextureFormat::R32G32B32A32Float
        | EffectTextureFormat::R16G16B16A16Float
        | EffectTextureFormat::R16G16B16A16Unorm
        | EffectTextureFormat::R16G16B16A16Snorm
        | EffectTextureFormat::R10G10B10A2Unorm
        | EffectTextureFormat::R11G11B10Float
        | EffectTextureFormat::R8G8B8A8Unorm
        | EffectTextureFormat::R8G8B8A8Snorm
        | EffectTextureFormat::Unknown => wgpu::TextureFormat::Rgba32Float,
        EffectTextureFormat::R32G32Float
        | EffectTextureFormat::R16G16Float
        | EffectTextureFormat::R16G16Unorm
        | EffectTextureFormat::R16G16Snorm
        | EffectTextureFormat::R8G8Unorm
        | EffectTextureFormat::R8G8Snorm => wgpu::TextureFormat::Rg32Float,
        EffectTextureFormat::R32Float
        | EffectTextureFormat::R16Float
        | EffectTextureFormat::R16Unorm
        | EffectTextureFormat::R16Snorm
        | EffectTextureFormat::R8Unorm
        | EffectTextureFormat::R8Snorm => wgpu::TextureFormat::R32Float,
    }
}

pub fn shader_source_from_spirv(bytes: &[u8]) -> wgpu::ShaderSource<'_> {
    wgpu::util::make_spirv(bytes)
}

#[derive(Debug, Clone)]
pub struct DdsImage {
    pub width: u32,
    pub height: u32,
    pub format: wgpu::TextureFormat,
    pub bytes_per_row: u32,
    pub data: Vec<u8>,
}

pub fn load_dds(path: &Path) -> Result<DdsImage, RenderError> {
    let bytes = fs::read(path)
        .map_err(|err| RenderError::Dds(format!("failed to read {}: {err}", path.display())))?;
    parse_dds(&bytes)
}

pub fn parse_dds(bytes: &[u8]) -> Result<DdsImage, RenderError> {
    const DDS_HEADER_LEN: usize = 128;
    const DDPF_ALPHAPIXELS: u32 = 0x1;
    const DDPF_FOURCC: u32 = 0x4;
    const DDPF_RGB: u32 = 0x40;
    const DDPF_LUMINANCE: u32 = 0x2_0000;

    if bytes.len() < DDS_HEADER_LEN {
        return Err(RenderError::Dds(
            "file is smaller than a DDS header".to_string(),
        ));
    }
    if &bytes[0..4] != b"DDS " {
        return Err(RenderError::Dds("missing DDS magic".to_string()));
    }
    if read_le_u32(bytes, 4)? != 124 {
        return Err(RenderError::Dds("unsupported DDS header size".to_string()));
    }
    if read_le_u32(bytes, 76)? != 32 {
        return Err(RenderError::Dds(
            "unsupported DDS pixel format size".to_string(),
        ));
    }

    let height = read_le_u32(bytes, 12)?;
    let width = read_le_u32(bytes, 16)?;
    let pixel_flags = read_le_u32(bytes, 80)?;
    let fourcc = read_le_u32(bytes, 84)?;
    let rgb_bits = read_le_u32(bytes, 88)?;
    let r_mask = read_le_u32(bytes, 92)?;
    let g_mask = read_le_u32(bytes, 96)?;
    let b_mask = read_le_u32(bytes, 100)?;
    let a_mask = read_le_u32(bytes, 104)?;

    if width == 0 || height == 0 {
        return Err(RenderError::Dds(
            "DDS dimensions must be non-zero".to_string(),
        ));
    }

    let (format, bytes_per_texel) = if pixel_flags & DDPF_FOURCC != 0 {
        match fourcc {
            111 => (wgpu::TextureFormat::R16Float, 2),
            112 => (wgpu::TextureFormat::Rg16Float, 4),
            113 => (wgpu::TextureFormat::Rgba16Float, 8),
            114 => (wgpu::TextureFormat::R32Float, 4),
            115 => (wgpu::TextureFormat::Rg32Float, 8),
            116 => (wgpu::TextureFormat::Rgba32Float, 16),
            value => {
                return Err(RenderError::Dds(format!(
                    "unsupported DDS FourCC {}",
                    format_fourcc(value)
                )));
            }
        }
    } else if pixel_flags & DDPF_LUMINANCE != 0
        && rgb_bits == 8
        && r_mask == 0xff
        && g_mask == 0
        && b_mask == 0
        && a_mask == 0
    {
        (wgpu::TextureFormat::R8Unorm, 1)
    } else if pixel_flags & DDPF_RGB != 0
        && pixel_flags & DDPF_ALPHAPIXELS != 0
        && rgb_bits == 32
        && r_mask == 0x0000_00ff
        && g_mask == 0x0000_ff00
        && b_mask == 0x00ff_0000
        && a_mask == 0xff00_0000
    {
        (wgpu::TextureFormat::Rgba8Unorm, 4)
    } else if pixel_flags & DDPF_RGB != 0
        && pixel_flags & DDPF_ALPHAPIXELS != 0
        && rgb_bits == 32
        && r_mask == 0x00ff_0000
        && g_mask == 0x0000_ff00
        && b_mask == 0x0000_00ff
        && a_mask == 0xff00_0000
    {
        (wgpu::TextureFormat::Bgra8Unorm, 4)
    } else {
        return Err(RenderError::Dds(format!(
            "unsupported DDS pixel format flags={pixel_flags:#x} bits={rgb_bits} masks=({r_mask:#x},{g_mask:#x},{b_mask:#x},{a_mask:#x})"
        )));
    };

    let bytes_per_row = width
        .checked_mul(bytes_per_texel)
        .ok_or_else(|| RenderError::Dds("DDS row pitch overflow".to_string()))?;
    let data_len = bytes_per_row
        .checked_mul(height)
        .ok_or_else(|| RenderError::Dds("DDS data size overflow".to_string()))?
        as usize;
    let data = bytes
        .get(DDS_HEADER_LEN..DDS_HEADER_LEN + data_len)
        .ok_or_else(|| RenderError::Dds("DDS file is truncated".to_string()))?
        .to_vec();

    Ok(DdsImage {
        width,
        height,
        format,
        bytes_per_row,
        data,
    })
}

fn read_le_u32(bytes: &[u8], offset: usize) -> Result<u32, RenderError> {
    let word = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| RenderError::Dds(format!("missing u32 at DDS offset {offset}")))?;
    Ok(u32::from_le_bytes(
        word.try_into().expect("slice length is checked"),
    ))
}

fn format_fourcc(value: u32) -> String {
    let chars = value.to_le_bytes();
    if chars
        .iter()
        .all(|byte| byte.is_ascii_graphic() || *byte == b' ')
    {
        format!("'{}'", String::from_utf8_lossy(&chars))
    } else {
        value.to_string()
    }
}

pub fn pack_effect_constants(node: &CompiledEffectNode) -> Result<Vec<u8>, RenderError> {
    let mut constants = Vec::new();
    push_u32(&mut constants, node.input_size.width);
    push_u32(&mut constants, node.input_size.height);
    push_u32(&mut constants, node.output_size.width);
    push_u32(&mut constants, node.output_size.height);
    push_f32(&mut constants, reciprocal(node.input_size.width));
    push_f32(&mut constants, reciprocal(node.input_size.height));
    push_f32(&mut constants, reciprocal(node.output_size.width));
    push_f32(&mut constants, reciprocal(node.output_size.height));
    push_f32(
        &mut constants,
        node.output_size.width as f32 / node.input_size.width as f32,
    );
    push_f32(
        &mut constants,
        node.output_size.height as f32 / node.input_size.height as f32,
    );

    for pass in node.passes.iter().take(node.passes.len().saturating_sub(1)) {
        if pass.style != EffectPassStyle::Pixel {
            continue;
        }
        let texture_idx = *pass.outputs.first().ok_or_else(|| {
            RenderError::Source(format!(
                "{} pass {} has no output texture for PS-style constants",
                pass.effect_name, pass.pass_index
            ))
        })?;
        let size = node
            .textures
            .get(texture_idx)
            .and_then(|texture| texture.size)
            .ok_or_else(|| {
                RenderError::Source(format!(
                    "{} pass {} output texture {} has no graph size",
                    pass.effect_name, pass.pass_index, texture_idx
                ))
            })?;
        push_u32(&mut constants, size.width);
        push_u32(&mut constants, size.height);
        push_f32(&mut constants, reciprocal(size.width));
        push_f32(&mut constants, reciprocal(size.height));
    }

    for param in &node.params {
        match &param.kind {
            EffectParameterKind::Float {
                default, min, max, ..
            } => {
                let value = node
                    .option
                    .parameters
                    .get(&param.name)
                    .copied()
                    .unwrap_or(*default);
                if !value.is_finite() || value < *min || value > *max {
                    return Err(RenderError::Parameter(format!(
                        "{}.{}={} is outside [{}, {}]",
                        node.option.name, param.name, value, min, max
                    )));
                }
                push_f32(&mut constants, value);
            }
            EffectParameterKind::Int {
                default, min, max, ..
            } => {
                let value = node
                    .option
                    .parameters
                    .get(&param.name)
                    .map(|value| value.round() as i32)
                    .unwrap_or(*default);
                if value < *min || value > *max {
                    return Err(RenderError::Parameter(format!(
                        "{}.{}={} is outside [{}, {}]",
                        node.option.name, param.name, value, min, max
                    )));
                }
                push_i32(&mut constants, value);
            }
        }
    }

    while constants.len() % 16 != 0 {
        constants.push(0);
    }
    Ok(constants)
}

pub fn pack_dynamic_constants(frame_count: u32) -> [u8; 16] {
    let mut bytes = [0u8; 16];
    bytes[0..4].copy_from_slice(&frame_count.to_ne_bytes());
    bytes
}

pub struct EffectGraphExecutor {
    graph: CompiledEffectGraph,
    pipelines: CompiledEffectPipelines,
    nodes: Vec<EffectRuntimeNode>,
    dynamic_buffer: wgpu::Buffer,
    frame_count: u32,
}

pub struct EffectGraphOutput<'a> {
    pub texture: &'a wgpu::Texture,
    pub view: &'a wgpu::TextureView,
    pub size: EffectGraphSize,
}

impl EffectGraphExecutor {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        graph: CompiledEffectGraph,
    ) -> Result<Self, RenderError> {
        let pipelines = create_compute_pipelines(device, &graph)?;
        let nodes = graph
            .nodes
            .iter()
            .map(|node| EffectRuntimeNode::new(device, queue, node))
            .collect::<Result<Vec<_>, _>>()?;
        let dynamic_buffer = {
            use wgpu::util::DeviceExt;
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("magpie-effect-dynamic-constants"),
                contents: &pack_dynamic_constants(0),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        };

        Ok(Self {
            graph,
            pipelines,
            nodes,
            dynamic_buffer,
            frame_count: 0,
        })
    }

    pub fn input_size(&self) -> Option<EffectGraphSize> {
        self.graph.input_size()
    }

    pub fn graph_sizes(&self) -> (EffectGraphSize, EffectGraphSize) {
        (
            self.graph
                .input_size()
                .unwrap_or(EffectGraphSize::new(1, 1)),
            self.graph.final_size(),
        )
    }

    pub fn dispatch<'a>(
        &'a mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        input_view: &wgpu::TextureView,
        input_size: EffectGraphSize,
    ) -> Result<EffectGraphOutput<'a>, RenderError> {
        if self.nodes.is_empty() {
            return Err(RenderError::Pipeline(
                "cannot dispatch an empty effect graph".to_string(),
            ));
        }
        validate_effect_input_size(&self.graph, input_size)?;

        self.frame_count = self.frame_count.wrapping_add(1);
        queue.write_buffer(
            &self.dynamic_buffer,
            0,
            &pack_dynamic_constants(self.frame_count),
        );

        for node_idx in 0..self.nodes.len() {
            let input = if node_idx == 0 {
                input_view
            } else {
                self.nodes[node_idx - 1].texture_view(1)?
            };
            self.nodes[node_idx].dispatch(
                device,
                encoder,
                &self.graph.nodes[node_idx],
                &self.pipelines.nodes[node_idx],
                &self.dynamic_buffer,
                input,
            )?;
        }

        let last = self.nodes.last().expect("checked non-empty graph");
        Ok(EffectGraphOutput {
            texture: last.texture(1)?,
            view: last.texture_view(1)?,
            size: self.graph.final_size,
        })
    }
}

fn validate_effect_input_size(
    graph: &CompiledEffectGraph,
    input_size: EffectGraphSize,
) -> Result<(), RenderError> {
    let Some(first) = graph.nodes.first() else {
        return Ok(());
    };
    if first.input_size != input_size {
        return Err(RenderError::InvalidFrame(format!(
            "captured frame is {}x{}, but the compiled effect graph expects {}x{}; restart the scaling session to rebuild effects for the new source size",
            input_size.width, input_size.height, first.input_size.width, first.input_size.height
        )));
    }
    Ok(())
}

fn effect_executor_needs_rebuild(
    executor: Option<&EffectGraphExecutor>,
    input_size: EffectGraphSize,
    target_size: EffectGraphSize,
) -> bool {
    effect_graph_size_needs_rebuild(
        executor.map(EffectGraphExecutor::graph_sizes),
        input_size,
        target_size,
    )
}

fn effect_graph_size_needs_rebuild(
    current: Option<(EffectGraphSize, EffectGraphSize)>,
    input_size: EffectGraphSize,
    target_size: EffectGraphSize,
) -> bool {
    current
        .map(|(current_input, current_target)| {
            current_input != input_size || current_target != target_size
        })
        .unwrap_or(true)
}

struct EffectRuntimeNode {
    textures: Vec<Option<EffectRuntimeTexture>>,
    samplers: Vec<wgpu::Sampler>,
    constants: wgpu::Buffer,
}

struct EffectRuntimeTexture {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

fn create_source_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    node: &CompiledEffectNode,
    texture: &CompiledEffectTexture,
) -> Result<EffectRuntimeTexture, RenderError> {
    let source_path = texture.source_path.as_ref().ok_or_else(|| {
        RenderError::Source(format!(
            "{} source texture `{}` has no resolved path",
            node.option.name, texture.name
        ))
    })?;
    let image = load_dds(source_path)?;
    let declared_format = wgpu_texture_format(texture.format);
    if image.format != declared_format {
        return Err(RenderError::Dds(format!(
            "{} source texture `{}` declares {:?}, but {} is {:?}",
            node.option.name,
            texture.name,
            declared_format,
            source_path.display(),
            image.format
        )));
    }

    let gpu_texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(&format!(
            "magpie-effect-{}-source-{}",
            node.option.name, texture.name
        )),
        size: wgpu::Extent3d {
            width: image.width,
            height: image.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: image.format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &gpu_texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &image.data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(image.bytes_per_row),
            rows_per_image: Some(image.height),
        },
        wgpu::Extent3d {
            width: image.width,
            height: image.height,
            depth_or_array_layers: 1,
        },
    );
    let view = gpu_texture.create_view(&wgpu::TextureViewDescriptor::default());
    Ok(EffectRuntimeTexture {
        texture: gpu_texture,
        view,
    })
}

impl EffectRuntimeNode {
    fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        node: &CompiledEffectNode,
    ) -> Result<Self, RenderError> {
        let constants = pack_effect_constants(node)?;
        let constants = {
            use wgpu::util::DeviceExt;
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("magpie-effect-{}-constants", node.option.name)),
                contents: &constants,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        };

        let mut textures = Vec::with_capacity(node.textures.len());
        for (idx, texture) in node.textures.iter().enumerate() {
            if idx == 0 {
                textures.push(None);
                continue;
            }
            if texture.source.is_some() {
                textures.push(Some(create_source_texture(device, queue, node, texture)?));
                continue;
            }
            let size = texture.size.ok_or_else(|| {
                RenderError::Source(format!(
                    "{} texture `{}` has no graph size",
                    node.option.name, texture.name
                ))
            })?;
            let format = wgpu_storage_texture_format(texture.format);
            let gpu_texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(&format!(
                    "magpie-effect-{}-texture-{}",
                    node.option.name, texture.name
                )),
                size: wgpu::Extent3d {
                    width: size.width,
                    height: size.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let view = gpu_texture.create_view(&wgpu::TextureViewDescriptor::default());
            textures.push(Some(EffectRuntimeTexture {
                texture: gpu_texture,
                view,
            }));
        }

        let samplers = node
            .samplers
            .iter()
            .map(|sampler| {
                device.create_sampler(&wgpu::SamplerDescriptor {
                    label: Some(&format!(
                        "magpie-effect-{}-sampler-{}",
                        node.option.name, sampler.name
                    )),
                    address_mode_u: sampler_address_mode(sampler.address_type),
                    address_mode_v: sampler_address_mode(sampler.address_type),
                    address_mode_w: sampler_address_mode(sampler.address_type),
                    mag_filter: sampler_filter_mode(sampler.filter_type),
                    min_filter: sampler_filter_mode(sampler.filter_type),
                    mipmap_filter: wgpu::FilterMode::Nearest,
                    ..Default::default()
                })
            })
            .collect();

        Ok(Self {
            textures,
            samplers,
            constants,
        })
    }

    fn dispatch(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        node: &CompiledEffectNode,
        pipeline_node: &EffectPipelineNode,
        dynamic_buffer: &wgpu::Buffer,
        input_view: &wgpu::TextureView,
    ) -> Result<(), RenderError> {
        for (pass, pipeline) in node.passes.iter().zip(&pipeline_node.passes) {
            let bind_group =
                self.create_pass_bind_group(device, pass, pipeline, dynamic_buffer, input_view)?;
            let workgroups = dispatch_workgroups_for_pass(node, pass)?;
            let mut compute_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(&format!(
                    "magpie-effect-{}-pass-{}",
                    pass.effect_name, pass.pass_index
                )),
                timestamp_writes: None,
            });
            compute_pass.set_pipeline(&pipeline.pipeline);
            compute_pass.set_bind_group(0, &bind_group, &[]);
            compute_pass.dispatch_workgroups(workgroups[0], workgroups[1], workgroups[2]);
        }
        Ok(())
    }

    fn create_pass_bind_group(
        &self,
        device: &wgpu::Device,
        pass: &CompiledEffectPass,
        pipeline: &EffectComputePipeline,
        dynamic_buffer: &wgpu::Buffer,
        input_view: &wgpu::TextureView,
    ) -> Result<wgpu::BindGroup, RenderError> {
        let mut entries = vec![
            wgpu::BindGroupEntry {
                binding: HLSL_CBUFFER_BINDING_BASE,
                resource: self.constants.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: HLSL_CBUFFER_BINDING_BASE + 1,
                resource: dynamic_buffer.as_entire_binding(),
            },
        ];

        for (slot, texture_idx) in pass.inputs.iter().copied().enumerate() {
            entries.push(wgpu::BindGroupEntry {
                binding: HLSL_TEXTURE_BINDING_BASE + slot as u32,
                resource: wgpu::BindingResource::TextureView(
                    self.texture_view_or_input(texture_idx, input_view)?,
                ),
            });
        }

        for (slot, texture_idx) in pass.outputs.iter().copied().enumerate() {
            entries.push(wgpu::BindGroupEntry {
                binding: HLSL_UAV_BINDING_BASE + slot as u32,
                resource: wgpu::BindingResource::TextureView(self.texture_view(texture_idx)?),
            });
        }

        for (slot, sampler) in self.samplers.iter().enumerate() {
            entries.push(wgpu::BindGroupEntry {
                binding: HLSL_SAMPLER_BINDING_BASE + slot as u32,
                resource: wgpu::BindingResource::Sampler(sampler),
            });
        }

        entries.sort_by_key(|entry| entry.binding);
        Ok(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!(
                "magpie-effect-{}-pass-{}-bind-group",
                pass.effect_name, pass.pass_index
            )),
            layout: &pipeline.bind_group_layout,
            entries: &entries,
        }))
    }

    fn texture_view_or_input<'a>(
        &'a self,
        texture_idx: usize,
        input_view: &'a wgpu::TextureView,
    ) -> Result<&'a wgpu::TextureView, RenderError> {
        if texture_idx == 0 {
            return Ok(input_view);
        }
        self.texture_view(texture_idx)
    }

    fn texture_view(&self, texture_idx: usize) -> Result<&wgpu::TextureView, RenderError> {
        self.textures
            .get(texture_idx)
            .and_then(Option::as_ref)
            .map(|texture| &texture.view)
            .ok_or_else(|| RenderError::Source(format!("missing runtime texture {texture_idx}")))
    }

    fn texture(&self, texture_idx: usize) -> Result<&wgpu::Texture, RenderError> {
        self.textures
            .get(texture_idx)
            .and_then(Option::as_ref)
            .map(|texture| &texture.texture)
            .ok_or_else(|| RenderError::Source(format!("missing runtime texture {texture_idx}")))
    }
}

pub struct CompiledEffectPipelines {
    pub nodes: Vec<EffectPipelineNode>,
    pub final_size: EffectGraphSize,
}

impl CompiledEffectPipelines {
    pub fn pass_count(&self) -> usize {
        self.nodes.iter().map(|node| node.passes.len()).sum()
    }
}

pub struct EffectPipelineNode {
    pub option: EffectOption,
    pub passes: Vec<EffectComputePipeline>,
}

pub struct EffectComputePipeline {
    pub effect_name: String,
    pub pass_index: u32,
    pub bind_group_layout: wgpu::BindGroupLayout,
    pub pipeline: wgpu::ComputePipeline,
}

pub fn create_compute_pipelines(
    device: &wgpu::Device,
    graph: &CompiledEffectGraph,
) -> Result<CompiledEffectPipelines, RenderError> {
    let mut nodes = Vec::with_capacity(graph.nodes.len());
    for (idx, node) in graph.nodes.iter().enumerate() {
        let mut passes = Vec::with_capacity(node.passes.len());
        let input_format = if idx == 0 {
            wgpu::TextureFormat::Rgba8Unorm
        } else {
            let previous = graph.nodes[idx - 1].textures.get(1).ok_or_else(|| {
                RenderError::Source(format!(
                    "{} has no OUTPUT texture for next node input",
                    graph.nodes[idx - 1].option.name
                ))
            })?;
            wgpu_storage_texture_format(previous.format)
        };
        for pass in &node.passes {
            passes.push(create_compute_pipeline(device, node, pass, input_format)?);
        }
        nodes.push(EffectPipelineNode {
            option: node.option.clone(),
            passes,
        });
    }

    Ok(CompiledEffectPipelines {
        nodes,
        final_size: graph.final_size,
    })
}

pub fn request_headless_device() -> Result<(wgpu::Device, wgpu::Queue), RenderError> {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..Default::default()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
    }))
    .map_err(|err| {
        RenderError::Adapter(format!(
            "no Vulkan adapter available for SPIRV_SHADER_PASSTHROUGH validation: {err}"
        ))
    })?;
    if !adapter.features().contains(effect_device_features()) {
        return Err(RenderError::Adapter(
            "selected adapter does not support required MagpieFX Vulkan features".to_string(),
        ));
    }
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("magpie-headless-effect-device"),
        required_features: effect_device_features(),
        required_limits: wgpu::Limits::default(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
    }))
    .map_err(|err| RenderError::Device(err.to_string()))
}

fn create_compute_pipeline(
    device: &wgpu::Device,
    node: &CompiledEffectNode,
    pass: &CompiledEffectPass,
    input_format: wgpu::TextureFormat,
) -> Result<EffectComputePipeline, RenderError> {
    if !device
        .features()
        .contains(wgpu::Features::SPIRV_SHADER_PASSTHROUGH)
    {
        return Err(RenderError::Device(
            "SPIRV_SHADER_PASSTHROUGH is required for DXC-compiled MagpieFX pipelines".to_string(),
        ));
    }

    let label = format!(
        "magpie-effect-{}-pass-{}",
        pass.effect_name, pass.pass_index
    );
    let entries = pass_bind_group_layout_entries(node, pass, input_format)?;
    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(&format!("{label}-bind-group-layout")),
        entries: &entries,
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(&format!("{label}-pipeline-layout")),
        bind_group_layouts: &[&bind_group_layout],
        push_constant_ranges: &[],
    });

    device.push_error_scope(wgpu::ErrorFilter::Validation);
    let shader = unsafe {
        device.create_shader_module_passthrough(wgpu::ShaderModuleDescriptorPassthrough::SpirV(
            wgpu::ShaderModuleDescriptorSpirV {
                label: Some(&format!("{label}-shader")),
                source: wgpu::util::make_spirv_raw(&pass.spirv),
            },
        ))
    };
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(&label),
        layout: Some(&pipeline_layout),
        module: &shader,
        entry_point: Some("__M"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    if let Some(err) = pollster::block_on(device.pop_error_scope()) {
        return Err(RenderError::Pipeline(format!(
            "{} pass {}: {err}",
            pass.effect_name, pass.pass_index
        )));
    }

    Ok(EffectComputePipeline {
        effect_name: pass.effect_name.clone(),
        pass_index: pass.pass_index,
        bind_group_layout,
        pipeline,
    })
}

fn pass_bind_group_layout_entries(
    node: &CompiledEffectNode,
    pass: &CompiledEffectPass,
    input_format: wgpu::TextureFormat,
) -> Result<Vec<wgpu::BindGroupLayoutEntry>, RenderError> {
    let mut entries = vec![
        uniform_binding(HLSL_CBUFFER_BINDING_BASE),
        uniform_binding(HLSL_CBUFFER_BINDING_BASE + 1),
    ];

    for (slot, texture_idx) in pass.inputs.iter().copied().enumerate() {
        let texture = node.textures.get(texture_idx).ok_or_else(|| {
            RenderError::Source(format!(
                "{} pass {} references missing input texture index {}",
                pass.effect_name, pass.pass_index, texture_idx
            ))
        })?;
        let format = if texture_idx == 0 {
            input_format
        } else if texture.source.is_some() {
            wgpu_texture_format(texture.format)
        } else {
            wgpu_storage_texture_format(texture.format)
        };
        entries.push(texture_binding(
            HLSL_TEXTURE_BINDING_BASE + slot as u32,
            texture_sample_type(format),
        ));
    }

    for (slot, texture_idx) in pass.outputs.iter().copied().enumerate() {
        let texture = node.textures.get(texture_idx).ok_or_else(|| {
            RenderError::Source(format!(
                "{} pass {} references missing output texture index {}",
                pass.effect_name, pass.pass_index, texture_idx
            ))
        })?;
        entries.push(storage_texture_binding(
            HLSL_UAV_BINDING_BASE + slot as u32,
            wgpu_storage_texture_format(texture.format),
        ));
    }

    for (slot, sampler) in node.samplers.iter().enumerate() {
        entries.push(sampler_binding(
            HLSL_SAMPLER_BINDING_BASE + slot as u32,
            match sampler.filter_type {
                EffectSamplerFilterType::Linear => wgpu::SamplerBindingType::Filtering,
                EffectSamplerFilterType::Point => wgpu::SamplerBindingType::NonFiltering,
            },
        ));
    }

    entries.sort_by_key(|entry| entry.binding);
    Ok(entries)
}

fn uniform_binding(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn texture_binding(
    binding: u32,
    sample_type: wgpu::TextureSampleType,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn storage_texture_binding(
    binding: u32,
    format: wgpu::TextureFormat,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::ReadWrite,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

fn sampler_binding(
    binding: u32,
    sampler_type: wgpu::SamplerBindingType,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Sampler(sampler_type),
        count: None,
    }
}

pub fn dispatch_workgroups_for_pass(
    node: &CompiledEffectNode,
    pass: &CompiledEffectPass,
) -> Result<[u32; 3], RenderError> {
    let texture_idx = *pass.outputs.first().ok_or_else(|| {
        RenderError::Source(format!(
            "{} pass {} has no output texture",
            pass.effect_name, pass.pass_index
        ))
    })?;
    let size = node
        .textures
        .get(texture_idx)
        .and_then(|texture| texture.size)
        .ok_or_else(|| {
            RenderError::Source(format!(
                "{} pass {} output texture {} has no graph size",
                pass.effect_name, pass.pass_index, texture_idx
            ))
        })?;

    Ok([
        size.width.div_ceil(pass.block_size[0].max(1)),
        size.height.div_ceil(pass.block_size[1].max(1)),
        1,
    ])
}

fn texture_sample_type(format: wgpu::TextureFormat) -> wgpu::TextureSampleType {
    match format {
        wgpu::TextureFormat::Rgba32Float
        | wgpu::TextureFormat::Rg32Float
        | wgpu::TextureFormat::R32Float => wgpu::TextureSampleType::Float { filterable: false },
        _ => wgpu::TextureSampleType::Float { filterable: true },
    }
}

fn sampler_address_mode(address_type: EffectSamplerAddressType) -> wgpu::AddressMode {
    match address_type {
        EffectSamplerAddressType::Clamp => wgpu::AddressMode::ClampToEdge,
        EffectSamplerAddressType::Wrap => wgpu::AddressMode::Repeat,
    }
}

fn sampler_filter_mode(filter_type: EffectSamplerFilterType) -> wgpu::FilterMode {
    match filter_type {
        EffectSamplerFilterType::Linear => wgpu::FilterMode::Linear,
        EffectSamplerFilterType::Point => wgpu::FilterMode::Nearest,
    }
}

fn reciprocal(value: u32) -> f32 {
    1.0 / value.max(1) as f32
}

fn push_u32(bytes: &mut Vec<u8>, value: u32) {
    bytes.extend_from_slice(&value.to_ne_bytes());
}

fn push_i32(bytes: &mut Vec<u8>, value: i32) {
    bytes.extend_from_slice(&value.to_ne_bytes());
}

fn push_f32(bytes: &mut Vec<u8>, value: f32) {
    bytes.extend_from_slice(&value.to_ne_bytes());
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuFrameFormat {
    Rgba8,
    Bgra8,
}

impl CpuFrameFormat {
    fn texture_format(self) -> wgpu::TextureFormat {
        match self {
            Self::Rgba8 => wgpu::TextureFormat::Rgba8Unorm,
            Self::Bgra8 => wgpu::TextureFormat::Bgra8Unorm,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CpuFrame {
    pub width: u32,
    pub height: u32,
    pub stride: usize,
    pub format: CpuFrameFormat,
    pub data: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct OffscreenRenderOutput {
    pub size: EffectGraphSize,
    pub format: wgpu::TextureFormat,
    pub bytes_per_row: u32,
    pub unpadded_bytes_per_row: u32,
    pub data: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct OffscreenRgbaImage {
    pub width: u32,
    pub height: u32,
    pub stride: usize,
    pub data: Vec<u8>,
}

impl OffscreenRenderOutput {
    pub fn to_rgba8(&self) -> Result<OffscreenRgbaImage, RenderError> {
        let stride = self.size.width as usize * 4;
        let mut data = Vec::with_capacity(stride * self.size.height as usize);
        for row in 0..self.size.height as usize {
            let row_start = row * self.bytes_per_row as usize;
            let row_end = row_start + self.unpadded_bytes_per_row as usize;
            let row = self.data.get(row_start..row_end).ok_or_else(|| {
                RenderError::Readback(format!(
                    "readback row {row} exceeds buffer size {}",
                    self.data.len()
                ))
            })?;
            append_row_as_rgba8(self.format, row, self.size.width, &mut data)?;
        }
        Ok(OffscreenRgbaImage {
            width: self.size.width,
            height: self.size.height,
            stride,
            data,
        })
    }
}

impl OffscreenRgbaImage {
    pub fn to_ppm(&self) -> Vec<u8> {
        let mut out = format!("P6\n{} {}\n255\n", self.width, self.height).into_bytes();
        out.reserve(self.width as usize * self.height as usize * 3);
        for row in 0..self.height as usize {
            let row_start = row * self.stride;
            for col in 0..self.width as usize {
                let pixel = row_start + col * 4;
                out.extend_from_slice(&self.data[pixel..pixel + 3]);
            }
        }
        out
    }
}

fn append_row_as_rgba8(
    format: wgpu::TextureFormat,
    row: &[u8],
    width: u32,
    out: &mut Vec<u8>,
) -> Result<(), RenderError> {
    match format {
        wgpu::TextureFormat::Rgba32Float => {
            for pixel in row.chunks_exact(16).take(width as usize) {
                for channel in 0..4 {
                    let offset = channel * 4;
                    let value = f32::from_ne_bytes([
                        pixel[offset],
                        pixel[offset + 1],
                        pixel[offset + 2],
                        pixel[offset + 3],
                    ]);
                    out.push(float_to_unorm8(value));
                }
            }
        }
        wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Rgba8UnormSrgb => {
            out.extend_from_slice(row);
        }
        wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb => {
            for pixel in row.chunks_exact(4).take(width as usize) {
                out.extend_from_slice(&[pixel[2], pixel[1], pixel[0], pixel[3]]);
            }
        }
        other => {
            return Err(RenderError::Readback(format!(
                "texture format {other:?} cannot be converted to RGBA8"
            )));
        }
    }
    Ok(())
}

fn float_to_unorm8(value: f32) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

pub fn render_compiled_effect_graph_to_buffer(
    graph: CompiledEffectGraph,
    frame: &CpuFrame,
) -> Result<OffscreenRenderOutput, RenderError> {
    validate_cpu_frame(frame)?;
    let (device, queue) = request_headless_device()?;

    let input_texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("magpie-offscreen-input"),
        size: wgpu::Extent3d {
            width: frame.width,
            height: frame.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: frame.format.texture_format(),
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &input_texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &frame.data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(frame.stride as u32),
            rows_per_image: Some(frame.height),
        },
        wgpu::Extent3d {
            width: frame.width,
            height: frame.height,
            depth_or_array_layers: 1,
        },
    );

    let input_view = input_texture.create_view(&wgpu::TextureViewDescriptor::default());
    let mut executor = EffectGraphExecutor::new(&device, &queue, graph)?;
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("magpie-offscreen-encoder"),
    });
    let output = executor.dispatch(
        &device,
        &queue,
        &mut encoder,
        &input_view,
        EffectGraphSize::new(frame.width, frame.height),
    )?;
    let bytes_per_pixel =
        texture_format_bytes_per_pixel(output.texture.format()).ok_or_else(|| {
            RenderError::Readback(format!(
                "texture format {:?} is not supported for offscreen readback",
                output.texture.format()
            ))
        })?;
    let unpadded_bytes_per_row = output
        .size
        .width
        .checked_mul(bytes_per_pixel)
        .ok_or_else(|| RenderError::Readback("output row size overflowed".to_string()))?;
    let bytes_per_row = align_copy_bytes_per_row(unpadded_bytes_per_row);
    let output_size = (bytes_per_row as u64)
        .checked_mul(output.size.height as u64)
        .ok_or_else(|| RenderError::Readback("output buffer size overflowed".to_string()))?;
    let output_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("magpie-offscreen-readback"),
        size: output_size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: output.texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &output_buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(output.size.height),
            },
        },
        wgpu::Extent3d {
            width: output.size.width,
            height: output.size.height,
            depth_or_array_layers: 1,
        },
    );
    let output_size = output.size;
    let output_format = output.texture.format();
    queue.submit([encoder.finish()]);

    let slice = output_buffer.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = tx.send(result);
    });
    device
        .poll(wgpu::PollType::Wait)
        .map_err(|err| RenderError::Readback(err.to_string()))?;
    rx.recv()
        .map_err(|err| RenderError::Readback(err.to_string()))?
        .map_err(|err| RenderError::Readback(format!("{err:?}")))?;
    let mapped = slice.get_mapped_range();
    let data = mapped.to_vec();
    drop(mapped);
    output_buffer.unmap();

    Ok(OffscreenRenderOutput {
        size: output_size,
        format: output_format,
        bytes_per_row,
        unpadded_bytes_per_row,
        data,
    })
}

fn texture_format_bytes_per_pixel(format: wgpu::TextureFormat) -> Option<u32> {
    Some(match format {
        wgpu::TextureFormat::Rgba32Float => 16,
        wgpu::TextureFormat::Rgba16Float
        | wgpu::TextureFormat::Rgba16Unorm
        | wgpu::TextureFormat::Rgba16Snorm => 8,
        wgpu::TextureFormat::Rgba8Unorm
        | wgpu::TextureFormat::Rgba8UnormSrgb
        | wgpu::TextureFormat::Rgba8Snorm
        | wgpu::TextureFormat::Bgra8Unorm
        | wgpu::TextureFormat::Bgra8UnormSrgb
        | wgpu::TextureFormat::Rgb10a2Unorm
        | wgpu::TextureFormat::Rg11b10Ufloat
        | wgpu::TextureFormat::R32Float => 4,
        wgpu::TextureFormat::Rg32Float => 8,
        wgpu::TextureFormat::Rg16Float
        | wgpu::TextureFormat::Rg16Unorm
        | wgpu::TextureFormat::Rg16Snorm => 4,
        wgpu::TextureFormat::Rg8Unorm | wgpu::TextureFormat::Rg8Snorm => 2,
        wgpu::TextureFormat::R16Float
        | wgpu::TextureFormat::R16Unorm
        | wgpu::TextureFormat::R16Snorm => 2,
        wgpu::TextureFormat::R8Unorm | wgpu::TextureFormat::R8Snorm => 1,
        _ => return None,
    })
}

fn align_copy_bytes_per_row(bytes_per_row: u32) -> u32 {
    const COPY_BYTES_PER_ROW_ALIGNMENT: u32 = 256;
    bytes_per_row.div_ceil(COPY_BYTES_PER_ROW_ALIGNMENT) * COPY_BYTES_PER_ROW_ALIGNMENT
}

pub type EffectGraphBuilder = Arc<
    dyn Fn(EffectGraphSize, EffectGraphSize) -> Result<CompiledEffectGraph, RenderError>
        + Send
        + Sync,
>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PresenterWindowMode {
    Windowed,
    BorderlessFullscreen,
}

#[derive(Clone)]
pub struct PresenterOptions {
    pub title: String,
    pub width: u32,
    pub height: u32,
    pub filter: PresenterFilter,
    pub effect_graph: Option<CompiledEffectGraph>,
    pub effect_graph_builder: Option<EffectGraphBuilder>,
    pub software_cursor: bool,
    pub window_mode: PresenterWindowMode,
    pub screenshot_dir: Option<PathBuf>,
    pub screenshot_on_start: bool,
}

impl PresenterOptions {
    pub fn new(title: impl Into<String>, size: EffectGraphSize) -> Self {
        Self {
            title: title.into(),
            width: size.width.max(1),
            height: size.height.max(1),
            filter: PresenterFilter::Linear,
            effect_graph: None,
            effect_graph_builder: None,
            software_cursor: false,
            window_mode: PresenterWindowMode::Windowed,
            screenshot_dir: None,
            screenshot_on_start: false,
        }
    }

    pub fn with_filter(mut self, filter: PresenterFilter) -> Self {
        self.filter = filter;
        self
    }

    pub fn with_effect_graph(mut self, graph: CompiledEffectGraph) -> Self {
        self.effect_graph = Some(graph);
        self
    }

    pub fn with_effect_graph_builder(
        mut self,
        builder: impl Fn(EffectGraphSize, EffectGraphSize) -> Result<CompiledEffectGraph, RenderError>
        + Send
        + Sync
        + 'static,
    ) -> Self {
        self.effect_graph_builder = Some(Arc::new(builder));
        self
    }

    pub fn with_software_cursor(mut self, enabled: bool) -> Self {
        self.software_cursor = enabled;
        self
    }

    pub fn with_window_mode(mut self, window_mode: PresenterWindowMode) -> Self {
        self.window_mode = window_mode;
        self
    }

    pub fn with_screenshot_dir(mut self, screenshot_dir: impl Into<PathBuf>) -> Self {
        self.screenshot_dir = Some(screenshot_dir.into());
        self
    }

    pub fn with_screenshot_on_start(mut self, enabled: bool) -> Self {
        self.screenshot_on_start = enabled;
        self
    }
}

impl std::fmt::Debug for PresenterOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PresenterOptions")
            .field("title", &self.title)
            .field("width", &self.width)
            .field("height", &self.height)
            .field("filter", &self.filter)
            .field("software_cursor", &self.software_cursor)
            .field("window_mode", &self.window_mode)
            .field("screenshot_dir", &self.screenshot_dir)
            .field("screenshot_on_start", &self.screenshot_on_start)
            .field("effect_graph", &self.effect_graph)
            .field(
                "effect_graph_builder",
                &self.effect_graph_builder.as_ref().map(|_| "<builder>"),
            )
            .finish()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PresenterFilter {
    Nearest,
    Linear,
    Bicubic,
}

impl PresenterFilter {
    fn shader_mode(self) -> u32 {
        match self {
            Self::Nearest => 0,
            Self::Linear => 1,
            Self::Bicubic => 2,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PresenterButtonState {
    Pressed,
    Released,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PresenterMouseButton {
    Left,
    Right,
    Middle,
    Back,
    Forward,
    Other(u16),
}

#[derive(Debug, Clone, PartialEq)]
pub enum PresenterInputEvent {
    Resized {
        width: u32,
        height: u32,
    },
    PointerMoved {
        x: f64,
        y: f64,
    },
    PointerButton {
        button: PresenterMouseButton,
        state: PresenterButtonState,
    },
    MouseWheel {
        dx: f64,
        dy: f64,
    },
    Keyboard {
        physical_key: String,
        native_keycode: Option<u32>,
        state: PresenterButtonState,
    },
    Focused {
        focused: bool,
    },
}

pub fn run_cpu_frame_presenter<F>(
    options: PresenterOptions,
    frame_source: F,
) -> Result<(), RenderError>
where
    F: FnMut() -> Result<Option<CpuFrame>, String> + 'static,
{
    run_cpu_frame_presenter_with_input(options, frame_source, |_| Ok(()))
}

pub fn run_cpu_frame_presenter_with_input<F, I>(
    options: PresenterOptions,
    frame_source: F,
    input_sink: I,
) -> Result<(), RenderError>
where
    F: FnMut() -> Result<Option<CpuFrame>, String> + 'static,
    I: FnMut(PresenterInputEvent) -> Result<(), String> + 'static,
{
    let event_loop =
        winit::event_loop::EventLoop::new().map_err(|err| RenderError::Window(err.to_string()))?;
    let mut app = CpuPresenterApp {
        options,
        frame_source,
        input_sink,
        presenter: None,
        last_frame: None,
        fatal_error: None,
    };
    event_loop
        .run_app(&mut app)
        .map_err(|err| RenderError::Window(err.to_string()))?;
    if let Some(error) = app.fatal_error {
        return Err(error);
    }
    Ok(())
}

fn resolve_source_texture_path(node: &EffectNode, source: &str) -> Result<PathBuf, RenderError> {
    let source_path = PathBuf::from(source);
    if source_path.is_absolute() {
        return Ok(source_path);
    }
    let resource_dir = node.resource_dir.as_ref().ok_or_else(|| {
        RenderError::Source(format!(
            "{} source texture `{source}` has no effect resource directory",
            node.option.name
        ))
    })?;
    Ok(resource_dir.join(source_path))
}

#[derive(Debug, Clone)]
pub struct DxcCompiler {
    executable: PathBuf,
    include_dirs: Vec<PathBuf>,
}

impl Default for DxcCompiler {
    fn default() -> Self {
        Self {
            executable: PathBuf::from("dxc"),
            include_dirs: Vec::new(),
        }
    }
}

impl DxcCompiler {
    pub fn new(executable: impl Into<PathBuf>) -> Self {
        Self {
            executable: executable.into(),
            include_dirs: Vec::new(),
        }
    }

    pub fn with_include_dirs(mut self, include_dirs: impl IntoIterator<Item = PathBuf>) -> Self {
        self.include_dirs.extend(include_dirs);
        self
    }

    pub fn compile_effect(&self, desc: &EffectDesc) -> Result<Vec<Vec<u8>>, RenderError> {
        let sources = generate_pass_sources(
            desc,
            ShaderGenerationOptions {
                fp16: false,
                inline_params: false,
            },
        )?;
        sources
            .iter()
            .map(|source| self.compile_pass(source))
            .collect()
    }

    pub fn compile_graph(&self, graph: &EffectGraph) -> Result<CompiledEffectGraph, RenderError> {
        let mut nodes = Vec::with_capacity(graph.nodes.len());
        for node in &graph.nodes {
            let texture_sizes = calc_texture_sizes(&node.desc, node.input_size, node.output_size)?;
            let textures = node
                .desc
                .textures
                .iter()
                .zip(texture_sizes)
                .map(|(texture, size)| {
                    let source_path = texture
                        .source
                        .as_deref()
                        .map(|source| resolve_source_texture_path(node, source))
                        .transpose()?;
                    Ok(CompiledEffectTexture {
                        name: texture.name.clone(),
                        size,
                        format: texture.format,
                        source: texture.source.clone(),
                        source_path,
                    })
                })
                .collect::<Result<Vec<_>, RenderError>>()?;
            let sources = generate_pass_sources(
                &node.desc,
                ShaderGenerationOptions {
                    fp16: false,
                    inline_params: false,
                },
            )?;
            let mut passes = Vec::with_capacity(sources.len());
            for (pass_desc, source) in node.desc.passes.iter().zip(&sources) {
                passes.push(CompiledEffectPass {
                    effect_name: source.effect_name.clone(),
                    pass_index: source.pass_index,
                    inputs: pass_desc.inputs.clone(),
                    outputs: pass_desc.outputs.clone(),
                    num_threads: pass_desc.num_threads,
                    block_size: pass_desc.block_size,
                    style: pass_desc.style,
                    spirv: self.compile_pass(source)?,
                });
            }
            nodes.push(CompiledEffectNode {
                option: node.option.clone(),
                input_size: node.input_size,
                output_size: node.output_size,
                appended: node.appended,
                textures,
                samplers: node.desc.samplers.clone(),
                params: node.desc.params.clone(),
                uses_dynamic: node.desc.flags.use_dynamic,
                passes,
            });
        }

        Ok(CompiledEffectGraph {
            nodes,
            final_size: graph.final_size,
        })
    }

    pub fn compile_pass(&self, source: &GeneratedPassSource) -> Result<Vec<u8>, RenderError> {
        let dir = tempfile::tempdir().map_err(RenderError::Dxc)?;
        let source_path = dir.path().join(format!(
            "{}_pass_{}.hlsl",
            sanitize_file_name(&source.effect_name),
            source.pass_index
        ));
        let output_path = source_path.with_extension("spv");
        fs::write(&source_path, &source.source).map_err(RenderError::Dxc)?;

        let mut command = Command::new(&self.executable);
        command
            .arg("-T")
            .arg("cs_6_0")
            .arg("-E")
            .arg("__M")
            .arg("-spirv")
            .arg("-fspv-target-env=vulkan1.1")
            .arg("-fvk-b-shift")
            .arg(HLSL_CBUFFER_BINDING_BASE.to_string())
            .arg("0")
            .arg("-fvk-t-shift")
            .arg(HLSL_TEXTURE_BINDING_BASE.to_string())
            .arg("0")
            .arg("-fvk-s-shift")
            .arg(HLSL_SAMPLER_BINDING_BASE.to_string())
            .arg("0")
            .arg("-fvk-u-shift")
            .arg(HLSL_UAV_BINDING_BASE.to_string())
            .arg("0")
            .arg("-Fo")
            .arg(&output_path);
        for include_dir in &self.include_dirs {
            command.arg("-I").arg(include_dir);
        }
        let output = command
            .arg(&source_path)
            .output()
            .map_err(RenderError::Dxc)?;

        if !output.status.success() {
            return Err(RenderError::DxcFailed {
                effect: source.effect_name.clone(),
                pass: source.pass_index,
                stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
            });
        }

        fs::read(output_path).map_err(RenderError::ReadSpirv)
    }
}

fn generate_cbuffer(desc: &EffectDesc, inline_params: bool) -> String {
    let mut result = String::from(
        "cbuffer __CB1 : register(b0) {\n\
         \tuint2 __inputSize;\n\
         \tuint2 __outputSize;\n\
         \tfloat2 __inputPt;\n\
         \tfloat2 __outputPt;\n\
         \tfloat2 __scale;\n",
    );

    for pass in desc.passes.iter().take(desc.passes.len().saturating_sub(1)) {
        if pass.style == EffectPassStyle::Pixel {
            result.push_str(&format!(
                "\tuint2 __pass{}OutputSize;\n\tfloat2 __pass{}OutputPt;\n",
                pass.index, pass.index
            ));
        }
    }

    if !inline_params {
        for param in &desc.params {
            let ty = match param.kind {
                magpie_core::effect::EffectParameterKind::Float { .. } => "float",
                magpie_core::effect::EffectParameterKind::Int { .. } => "int",
            };
            result.push_str(&format!("\t{} {};\n", ty, param.name));
        }
    }
    result.push_str("};\n\n");
    result
}

fn generate_pass_source(
    desc: &EffectDesc,
    pass: &EffectPassDesc,
    cbuffer: &str,
    options: ShaderGenerationOptions,
) -> Result<String, RenderError> {
    let mut result = String::new();
    result.push_str(cbuffer);
    if desc.flags.use_dynamic {
        result.push_str("cbuffer __CB2 : register(b1) { uint __frameCount; };\n\n");
    }

    for (slot, texture_idx) in pass.inputs.iter().copied().enumerate() {
        let texture = desc.textures.get(texture_idx).ok_or_else(|| {
            RenderError::Source(format!("missing input texture index {texture_idx}"))
        })?;
        result.push_str(&format!(
            "Texture2D<{}> {} : register(t{});\n",
            texture.format.srv_texel_type(options.fp16),
            texture.name,
            slot
        ));
    }

    for (slot, texture_idx) in pass.outputs.iter().copied().enumerate() {
        let texture = desc.textures.get(texture_idx).ok_or_else(|| {
            RenderError::Source(format!("missing output texture index {texture_idx}"))
        })?;
        result.push_str(&format!(
            "RWTexture2D<{}> {} : register(u{});\n",
            texture.format.uav_texel_type(options.fp16),
            texture.name,
            slot
        ));
    }

    for (slot, sampler) in desc.samplers.iter().enumerate() {
        result.push_str(&format!(
            "SamplerState {} : register(s{});\n",
            sampler.name, slot
        ));
    }

    result.push('\n');
    result.push_str(&format!(
        "#define MP_BLOCK_WIDTH {}\n#define MP_BLOCK_HEIGHT {}\n#define MP_NUM_THREADS_X {}\n#define MP_NUM_THREADS_Y {}\n#define MP_NUM_THREADS_Z {}\n",
        pass.block_size[0], pass.block_size[1], pass.num_threads[0], pass.num_threads[1], pass.num_threads[2]
    ));
    if pass.style == EffectPassStyle::Pixel {
        result.push_str("#define MP_PS_STYLE\n");
    }
    if options.inline_params {
        result.push_str("#define MP_INLINE_PARAMS\n");
    }
    append_float_macros(&mut result, options.fp16);
    append_builtins(&mut result, desc.flags.use_mul_add);

    for common in &desc.common_blocks {
        result.push_str(common);
        result.push_str("\n\n");
    }
    result.push_str(&dxc_compat_source(&pass.source));
    result.push_str("\n\n");
    append_entrypoint(&mut result, desc, pass)?;
    Ok(result)
}

fn dxc_compat_source(source: &str) -> String {
    let mut source = source.replace(
        "return (x == float4(0.0, 0.0, 0.0, 0.0))\n\t\t? float4(wa * wb, wa * wb, wa * wb, wa * wb)\n\t\t: sin(x * wa) * sin(x * wb) * rcp(x * x);",
        "return select(x == float4(0.0, 0.0, 0.0, 0.0), float4(wa * wb, wa * wb, wa * wb, wa * wb), sin(x * wa) * sin(x * wb) * rcp(x * x));",
    );

    if source.contains("ceil(SPATIAL_SIGMA * 2.0)") {
        source = source
            .replace(
                "#define KERNELSIZE (max(uint(ceil(SPATIAL_SIGMA * 2.0)), 1) * 2 + 1)",
                "#define KERNELSIZE 5",
            )
            .replace(
                "#define KERNELHALFSIZE (uint(KERNELSIZE/2))",
                "#define KERNELHALFSIZE 2",
            )
            .replace(
                "#define KERNELLEN (KERNELSIZE * KERNELSIZE)",
                "#define KERNELLEN 25",
            );
    } else if source.contains("uint(max(uint(SPATIAL_SIGMA), 1) * 2 + 1)") {
        source = source
            .replace(
                "#define KERNELSIZE uint(max(uint(SPATIAL_SIGMA), 1) * 2 + 1)",
                "#define KERNELSIZE 3",
            )
            .replace(
                "#define KERNELHALFSIZE (int(KERNELSIZE/2))",
                "#define KERNELHALFSIZE 1",
            )
            .replace(
                "#define KERNELLEN (KERNELSIZE * KERNELSIZE)",
                "#define KERNELLEN 9",
            );
    }

    source
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        collections::HashMap,
        path::{Path, PathBuf},
    };

    #[test]
    fn rewrites_jinc_vector_ternary_for_dxc() {
        let source = "return (x == float4(0.0, 0.0, 0.0, 0.0))\n\t\t? float4(wa * wb, wa * wb, wa * wb, wa * wb)\n\t\t: sin(x * wa) * sin(x * wb) * rcp(x * x);";

        let rewritten = dxc_compat_source(source);

        assert!(rewritten.starts_with("return select("));
        assert!(!rewritten.contains("\n\t\t?"));
    }

    #[test]
    fn folds_anime4k_bilateral_kernel_macros_for_dxc() {
        let source = "#define KERNELSIZE uint(max(uint(SPATIAL_SIGMA), 1) * 2 + 1)\n#define KERNELHALFSIZE (int(KERNELSIZE/2))\n#define KERNELLEN (KERNELSIZE * KERNELSIZE)";

        let rewritten = dxc_compat_source(source);

        assert!(rewritten.contains("#define KERNELSIZE 3"));
        assert!(rewritten.contains("#define KERNELHALFSIZE 1"));
        assert!(rewritten.contains("#define KERNELLEN 9"));
    }

    #[test]
    fn ps_style_entrypoint_covers_the_full_16x16_block() {
        let desc = EffectLibrary::new(effects_dir())
            .load("Bilinear")
            .expect("Bilinear should parse");

        let sources = generate_pass_sources(
            &desc,
            ShaderGenerationOptions {
                fp16: false,
                inline_params: false,
            },
        )
        .expect("shader source should generate");

        let source = &sources[0].source;
        assert!(source.contains("uint2 gxy = (gid.xy << 4u) + Rmp8x8(tid.x);"));
        assert!(source.contains("float2 step = 8 * __outputPt;"));
        assert_eq!(source.matches("OUTPUT[gxy] = Pass1(pos);").count(), 4);
    }

    #[test]
    fn packs_effect_constants_like_magpie_cb1() {
        let node = test_compiled_node(HashMap::from([
            ("sharpness".to_string(), 0.75),
            ("taps".to_string(), 2.6),
        ]));

        let constants = pack_effect_constants(&node).expect("constants should pack");

        assert_eq!(constants.len(), 64);
        assert_eq!(read_u32(&constants, 0), 320);
        assert_eq!(read_u32(&constants, 1), 180);
        assert_eq!(read_u32(&constants, 2), 640);
        assert_eq!(read_u32(&constants, 3), 360);
        assert_eq!(read_f32(&constants, 4), 1.0 / 320.0);
        assert_eq!(read_f32(&constants, 5), 1.0 / 180.0);
        assert_eq!(read_f32(&constants, 6), 1.0 / 640.0);
        assert_eq!(read_f32(&constants, 7), 1.0 / 360.0);
        assert_eq!(read_f32(&constants, 8), 2.0);
        assert_eq!(read_f32(&constants, 9), 2.0);
        assert_eq!(read_u32(&constants, 10), 400);
        assert_eq!(read_u32(&constants, 11), 200);
        assert_eq!(read_f32(&constants, 12), 1.0 / 400.0);
        assert_eq!(read_f32(&constants, 13), 1.0 / 200.0);
        assert_eq!(read_f32(&constants, 14), 0.75);
        assert_eq!(read_i32(&constants, 15), 3);
    }

    #[test]
    fn rejects_out_of_range_effect_constants() {
        let node = test_compiled_node(HashMap::from([("sharpness".to_string(), 2.0)]));

        let err = pack_effect_constants(&node).expect_err("parameter should be rejected");

        assert!(matches!(err, RenderError::Parameter(_)));
    }

    #[test]
    fn packs_dynamic_constants_to_constant_buffer_size() {
        let constants = pack_dynamic_constants(42);

        assert_eq!(u32::from_ne_bytes(constants[0..4].try_into().unwrap()), 42);
        assert_eq!(&constants[4..], &[0; 12]);
    }

    #[test]
    fn calculates_dispatch_workgroups_from_output_texture() {
        let node = test_compiled_node(HashMap::new());

        assert_eq!(
            dispatch_workgroups_for_pass(&node, &node.passes[0]).unwrap(),
            [50, 25, 1]
        );
        assert_eq!(
            dispatch_workgroups_for_pass(&node, &node.passes[1]).unwrap(),
            [80, 45, 1]
        );
    }

    #[test]
    fn maps_effect_formats_to_storage_texture_formats() {
        assert_eq!(
            wgpu_storage_texture_format(EffectTextureFormat::R8G8B8A8Unorm),
            wgpu::TextureFormat::Rgba32Float
        );
        assert_eq!(
            wgpu_storage_texture_format(EffectTextureFormat::R16G16Float),
            wgpu::TextureFormat::Rg32Float
        );
        assert_eq!(
            wgpu_storage_texture_format(EffectTextureFormat::R8Unorm),
            wgpu::TextureFormat::R32Float
        );
    }

    #[test]
    fn effect_runtime_features_cover_passthrough_and_readwrite_storage() {
        let features = effect_device_features();

        assert!(features.contains(wgpu::Features::SPIRV_SHADER_PASSTHROUGH));
        assert!(features.contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES));
    }

    #[test]
    fn storage_texture_layout_matches_rwtexture2d_access() {
        let entry = storage_texture_binding(192, wgpu::TextureFormat::Rgba32Float);

        match entry.ty {
            wgpu::BindingType::StorageTexture { access, format, .. } => {
                assert_eq!(access, wgpu::StorageTextureAccess::ReadWrite);
                assert_eq!(format, wgpu::TextureFormat::Rgba32Float);
            }
            _ => panic!("storage binding should be a storage texture"),
        }
    }

    #[test]
    fn uses_previous_output_format_for_next_node_input_layout() {
        let node = test_compiled_node(HashMap::new());

        assert_eq!(
            input_texture_sample_type(&node, &node.passes[0], wgpu::TextureFormat::Rgba8Unorm),
            wgpu::TextureSampleType::Float { filterable: true }
        );
        assert_eq!(
            input_texture_sample_type(&node, &node.passes[0], wgpu::TextureFormat::Rgba32Float),
            wgpu::TextureSampleType::Float { filterable: false }
        );
    }

    #[test]
    fn rejects_effect_dispatch_when_input_size_changes() {
        let graph = test_compiled_graph();

        validate_effect_input_size(&graph, EffectGraphSize::new(320, 180))
            .expect("matching size should pass");
        let err = validate_effect_input_size(&graph, EffectGraphSize::new(321, 180))
            .expect_err("changed size should fail");

        assert!(matches!(err, RenderError::InvalidFrame(_)));
    }

    #[test]
    fn compiled_graph_reports_input_size() {
        let graph = test_compiled_graph();

        assert_eq!(graph.input_size(), Some(EffectGraphSize::new(320, 180)));
    }

    #[test]
    fn detects_when_effect_graph_size_needs_rebuild() {
        assert!(effect_graph_size_needs_rebuild(
            None,
            EffectGraphSize::new(320, 180),
            EffectGraphSize::new(640, 360),
        ));
        assert!(!effect_graph_size_needs_rebuild(
            Some((
                EffectGraphSize::new(320, 180),
                EffectGraphSize::new(640, 360)
            )),
            EffectGraphSize::new(320, 180),
            EffectGraphSize::new(640, 360),
        ));
        assert!(effect_graph_size_needs_rebuild(
            Some((
                EffectGraphSize::new(320, 180),
                EffectGraphSize::new(640, 360)
            )),
            EffectGraphSize::new(640, 360),
            EffectGraphSize::new(640, 360),
        ));
        assert!(effect_graph_size_needs_rebuild(
            Some((
                EffectGraphSize::new(320, 180),
                EffectGraphSize::new(640, 360)
            )),
            EffectGraphSize::new(320, 180),
            EffectGraphSize::new(1920, 1080),
        ));
    }

    #[test]
    fn presenter_options_accept_effect_graph_builder() {
        let options = PresenterOptions::new("Test", EffectGraphSize::new(640, 360))
            .with_effect_graph_builder(|_, _| Ok(test_compiled_graph()));

        assert!(options.effect_graph_builder.is_some());
    }

    #[test]
    fn presenter_options_can_enable_fullscreen_window_mode() {
        let options = PresenterOptions::new("Test", EffectGraphSize::new(640, 360))
            .with_window_mode(PresenterWindowMode::BorderlessFullscreen);

        assert_eq!(
            options.window_mode,
            PresenterWindowMode::BorderlessFullscreen
        );
    }

    #[test]
    fn presenter_options_can_enable_screenshot_dir() {
        let options = PresenterOptions::new("Test", EffectGraphSize::new(640, 360))
            .with_screenshot_dir("/tmp/magpie-shots")
            .with_screenshot_on_start(true);

        assert_eq!(
            options.screenshot_dir.as_deref(),
            Some(Path::new("/tmp/magpie-shots"))
        );
        assert!(options.screenshot_on_start);
    }

    #[test]
    fn screenshot_file_names_are_stable() {
        assert_eq!(
            screenshot_file_path(Path::new("/tmp/magpie-shots"), 7),
            PathBuf::from("/tmp/magpie-shots/magpie-screenshot-000007.ppm")
        );
    }

    #[test]
    fn presenter_options_can_enable_software_cursor() {
        let options = PresenterOptions::new("Test", EffectGraphSize::new(640, 360))
            .with_software_cursor(true);

        assert!(options.software_cursor);
    }

    #[test]
    fn presenter_uniform_packs_cursor_state() {
        let bytes = presenter_uniform_bytes(PresenterFilter::Bicubic, Some((12.5, 24.25)), true);

        assert_eq!(u32::from_ne_bytes(bytes[0..4].try_into().unwrap()), 2);
        assert_eq!(u32::from_ne_bytes(bytes[4..8].try_into().unwrap()), 1);
        assert_eq!(f32::from_ne_bytes(bytes[8..12].try_into().unwrap()), 12.5);
        assert_eq!(f32::from_ne_bytes(bytes[12..16].try_into().unwrap()), 24.25);

        let hidden = presenter_uniform_bytes(PresenterFilter::Linear, None, true);
        assert_eq!(u32::from_ne_bytes(hidden[4..8].try_into().unwrap()), 0);
    }

    #[test]
    fn calculates_offscreen_readback_row_layout() {
        assert_eq!(
            texture_format_bytes_per_pixel(wgpu::TextureFormat::Rgba32Float),
            Some(16)
        );
        assert_eq!(
            texture_format_bytes_per_pixel(wgpu::TextureFormat::Rgba8Unorm),
            Some(4)
        );
        assert_eq!(align_copy_bytes_per_row(16), 256);
        assert_eq!(align_copy_bytes_per_row(256), 256);
        assert_eq!(align_copy_bytes_per_row(257), 512);
    }

    #[test]
    fn converts_rgba32float_readback_to_rgba8_image() {
        let mut row = Vec::new();
        for value in [0.0f32, 0.5, 1.0, 2.0, -1.0, 0.25, 0.75, 1.0] {
            row.extend_from_slice(&value.to_ne_bytes());
        }
        row.resize(256, 0);
        let output = OffscreenRenderOutput {
            size: EffectGraphSize::new(2, 1),
            format: wgpu::TextureFormat::Rgba32Float,
            bytes_per_row: 256,
            unpadded_bytes_per_row: 32,
            data: row,
        };

        let image = output.to_rgba8().expect("rgba32float should convert");

        assert_eq!(image.width, 2);
        assert_eq!(image.height, 1);
        assert_eq!(image.stride, 8);
        assert_eq!(image.data, vec![0, 128, 255, 255, 0, 64, 191, 255]);
        assert_eq!(image.to_ppm(), b"P6\n2 1\n255\n\x00\x80\xff\x00@\xbf");
    }

    #[test]
    fn converts_bgra8_readback_to_rgba8_image() {
        let output = OffscreenRenderOutput {
            size: EffectGraphSize::new(1, 1),
            format: wgpu::TextureFormat::Bgra8Unorm,
            bytes_per_row: 256,
            unpadded_bytes_per_row: 4,
            data: {
                let mut data = vec![3, 2, 1, 255];
                data.resize(256, 0);
                data
            },
        };

        let image = output.to_rgba8().expect("bgra8 should convert");

        assert_eq!(image.data, vec![1, 2, 3, 255]);
    }

    #[test]
    fn loads_source_dds_textures_used_by_effects() {
        let effects_dir = effects_dir();

        assert_dds(
            effects_dir.join("SMAA/AreaTex.dds"),
            160,
            560,
            wgpu::TextureFormat::Rgba8Unorm,
            640,
            358_400,
        );
        assert_dds(
            effects_dir.join("SMAA/SearchTex.dds"),
            64,
            16,
            wgpu::TextureFormat::R8Unorm,
            64,
            1_024,
        );
        assert_dds(
            effects_dir.join("NIS/Coef_Scale.dds"),
            2,
            64,
            wgpu::TextureFormat::Rgba16Float,
            16,
            1_024,
        );
        assert_dds(
            effects_dir.join("RAVU/ravu_lut2_f16.dds"),
            2,
            648,
            wgpu::TextureFormat::Rgba16Float,
            16,
            10_368,
        );
    }

    #[test]
    fn rejects_invalid_dds_sources() {
        let err = parse_dds(b"too short").expect_err("short DDS should be rejected");
        assert!(matches!(err, RenderError::Dds(_)));

        let err = parse_dds(&[0; 128]).expect_err("bad DDS magic should be rejected");
        assert!(matches!(err, RenderError::Dds(_)));
    }

    #[test]
    fn graph_nodes_record_effect_resource_dirs() {
        let library = EffectLibrary::new(effects_dir());
        let graph = EffectGraph::build(
            &library,
            &[EffectOption::new("SMAA/SMAA_Low")],
            EffectGraphSize::new(320, 180),
            EffectGraphSize::new(320, 180),
            AppendBicubic::Disabled,
        )
        .expect("graph should build");
        let expected = effects_dir().join("SMAA");

        assert_eq!(
            graph.nodes[0].resource_dir.as_deref(),
            Some(expected.as_path())
        );
    }

    #[test]
    fn source_texture_inputs_use_declared_sampled_format() {
        let mut node = test_compiled_node(HashMap::new());
        node.textures.push(CompiledEffectTexture {
            name: "SOURCE".to_string(),
            size: None,
            format: EffectTextureFormat::R8Unorm,
            source: Some("SearchTex.dds".to_string()),
            source_path: Some(effects_dir().join("SMAA/SearchTex.dds")),
        });
        let pass = CompiledEffectPass {
            effect_name: "Test".to_string(),
            pass_index: 3,
            inputs: vec![3],
            outputs: vec![1],
            num_threads: [8, 8, 1],
            block_size: [8, 8],
            style: EffectPassStyle::Compute,
            spirv: Vec::new(),
        };

        assert_eq!(
            input_texture_sample_type(&node, &pass, wgpu::TextureFormat::Rgba8Unorm),
            wgpu::TextureSampleType::Float { filterable: true }
        );
    }

    fn test_compiled_node(parameters: HashMap<String, f32>) -> CompiledEffectNode {
        let mut option = EffectOption::new("Test");
        option.parameters = parameters;
        CompiledEffectNode {
            option,
            input_size: EffectGraphSize::new(320, 180),
            output_size: EffectGraphSize::new(640, 360),
            appended: false,
            textures: vec![
                CompiledEffectTexture {
                    name: "INPUT".to_string(),
                    size: Some(EffectGraphSize::new(320, 180)),
                    format: EffectTextureFormat::R8G8B8A8Unorm,
                    source: None,
                    source_path: None,
                },
                CompiledEffectTexture {
                    name: "OUTPUT".to_string(),
                    size: Some(EffectGraphSize::new(640, 360)),
                    format: EffectTextureFormat::R8G8B8A8Unorm,
                    source: None,
                    source_path: None,
                },
                CompiledEffectTexture {
                    name: "WORK".to_string(),
                    size: Some(EffectGraphSize::new(400, 200)),
                    format: EffectTextureFormat::R16G16B16A16Float,
                    source: None,
                    source_path: None,
                },
            ],
            samplers: Vec::new(),
            params: vec![
                EffectParameterDesc {
                    name: "sharpness".to_string(),
                    label: None,
                    kind: EffectParameterKind::Float {
                        default: 0.5,
                        min: 0.0,
                        max: 1.0,
                        step: 0.1,
                    },
                },
                EffectParameterDesc {
                    name: "taps".to_string(),
                    label: None,
                    kind: EffectParameterKind::Int {
                        default: 2,
                        min: 1,
                        max: 4,
                        step: 1,
                    },
                },
            ],
            uses_dynamic: false,
            passes: vec![
                CompiledEffectPass {
                    effect_name: "Test".to_string(),
                    pass_index: 1,
                    inputs: vec![0],
                    outputs: vec![2],
                    num_threads: [8, 8, 1],
                    block_size: [8, 8],
                    style: EffectPassStyle::Pixel,
                    spirv: Vec::new(),
                },
                CompiledEffectPass {
                    effect_name: "Test".to_string(),
                    pass_index: 2,
                    inputs: vec![2],
                    outputs: vec![1],
                    num_threads: [8, 8, 1],
                    block_size: [8, 8],
                    style: EffectPassStyle::Compute,
                    spirv: Vec::new(),
                },
            ],
        }
    }

    fn test_compiled_graph() -> CompiledEffectGraph {
        CompiledEffectGraph {
            nodes: vec![test_compiled_node(HashMap::new())],
            final_size: EffectGraphSize::new(640, 360),
        }
    }

    fn effects_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../Magpie/src/Effects")
    }

    fn assert_dds(
        path: PathBuf,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        bytes_per_row: u32,
        data_len: usize,
    ) {
        let image = load_dds(&path).unwrap_or_else(|err| panic!("failed to load {path:?}: {err}"));
        assert_eq!(image.width, width);
        assert_eq!(image.height, height);
        assert_eq!(image.format, format);
        assert_eq!(image.bytes_per_row, bytes_per_row);
        assert_eq!(image.data.len(), data_len);
    }

    fn read_u32(bytes: &[u8], word: usize) -> u32 {
        u32::from_ne_bytes(bytes[word * 4..word * 4 + 4].try_into().unwrap())
    }

    fn read_i32(bytes: &[u8], word: usize) -> i32 {
        i32::from_ne_bytes(bytes[word * 4..word * 4 + 4].try_into().unwrap())
    }

    fn read_f32(bytes: &[u8], word: usize) -> f32 {
        f32::from_ne_bytes(bytes[word * 4..word * 4 + 4].try_into().unwrap())
    }

    fn input_texture_sample_type(
        node: &CompiledEffectNode,
        pass: &CompiledEffectPass,
        input_format: wgpu::TextureFormat,
    ) -> wgpu::TextureSampleType {
        let entries = pass_bind_group_layout_entries(node, pass, input_format).unwrap();
        let entry = entries
            .iter()
            .find(|entry| entry.binding == HLSL_TEXTURE_BINDING_BASE)
            .expect("input texture binding should exist");
        match entry.ty {
            wgpu::BindingType::Texture { sample_type, .. } => sample_type,
            _ => panic!("input binding should be a texture"),
        }
    }
}

fn append_float_macros(result: &mut String, fp16: bool) {
    if fp16 {
        result.push_str("#define MP_FP16\n#define MF min16float\n");
        for n in 1..=4 {
            result.push_str(&format!("#define MF{} min16float{}\n", n, n));
            for m in 1..=4 {
                result.push_str(&format!("#define MF{}x{} min16float{}x{}\n", n, m, n, m));
            }
        }
    } else {
        result.push_str("#define MF float\n");
        for n in 1..=4 {
            result.push_str(&format!("#define MF{} float{}\n", n, n));
            for m in 1..=4 {
                result.push_str(&format!("#define MF{}x{} float{}x{}\n", n, m, n, m));
            }
        }
    }
}

fn append_builtins(result: &mut String, use_mul_add: bool) {
    result.push_str(
        "\nuint __Bfe(uint src, uint off, uint bits) { uint mask = (1u << bits) - 1; return (src >> off) & mask; }\n\
         uint __BfiM(uint src, uint ins, uint bits) { uint mask = (1u << bits) - 1; return (ins & mask) | (src & (~mask)); }\n\
         uint2 Rmp8x8(uint a) { return uint2(__Bfe(a, 1u, 3u), __BfiM(__Bfe(a, 3u, 3u), a, 1u)); }\n\
         uint2 GetInputSize() { return __inputSize; }\n\
         float2 GetInputPt() { return __inputPt; }\n\
         uint2 GetOutputSize() { return __outputSize; }\n\
         float2 GetOutputPt() { return __outputPt; }\n\
         float2 GetScale() { return __scale; }\n\n",
    );
    if use_mul_add {
        result.push_str(
            "#define MulAdd2(x, y, a) mad((x), (y), (a))\n\
             MF2 MulAdd(MF2 x, MF2x2 y, MF2 a) { return mul(x, y) + a; }\n\
             MF3 MulAdd(MF2 x, MF2x3 y, MF3 a) { return mul(x, y) + a; }\n\
             MF4 MulAdd(MF2 x, MF2x4 y, MF4 a) { return mul(x, y) + a; }\n\
             MF2 MulAdd(MF3 x, MF3x2 y, MF2 a) { return mul(x, y) + a; }\n\
             MF3 MulAdd(MF3 x, MF3x3 y, MF3 a) { return mul(x, y) + a; }\n\
             MF4 MulAdd(MF3 x, MF3x4 y, MF4 a) { return mul(x, y) + a; }\n\
             MF2 MulAdd(MF4 x, MF4x2 y, MF2 a) { return mul(x, y) + a; }\n\
             MF3 MulAdd(MF4 x, MF4x3 y, MF3 a) { return mul(x, y) + a; }\n\
             MF4 MulAdd(MF4 x, MF4x4 y, MF4 a) { return mul(x, y) + a; }\n\n",
        );
    }
}

fn append_entrypoint(
    result: &mut String,
    desc: &EffectDesc,
    pass: &EffectPassDesc,
) -> Result<(), RenderError> {
    match pass.style {
        EffectPassStyle::Compute => {
            let block_expr = if pass.block_size[0] == pass.block_size[1]
                && pass.block_size[0].is_power_of_two()
            {
                format!("(gid.xy << {})", pass.block_size[0].ilog2())
            } else {
                format!(
                    "gid.xy * uint2({}, {})",
                    pass.block_size[0], pass.block_size[1]
                )
            };
            result.push_str(&format!(
                "[numthreads({}, {}, {})]\nvoid __M(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID) {{\n\tPass{}({}, tid);\n}}\n",
                pass.num_threads[0], pass.num_threads[1], pass.num_threads[2], pass.index, block_expr
            ));
        }
        EffectPassStyle::Pixel => {
            let output = pass
                .outputs
                .first()
                .and_then(|idx| desc.textures.get(*idx))
                .ok_or_else(|| RenderError::Source(format!("PASS {} has no output", pass.index)))?;
            let (size_expr, pt_expr) = if pass.index as usize == desc.passes.len() {
                ("__outputSize".to_string(), "__outputPt".to_string())
            } else {
                (
                    format!("__pass{}OutputSize", pass.index),
                    format!("__pass{}OutputPt", pass.index),
                )
            };
            result.push_str(&format!(
                "[numthreads(64, 1, 1)]\nvoid __M(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID) {{\n\tuint2 gxy = (gid.xy << 4u) + Rmp8x8(tid.x);\n\tif (gxy.x >= {size}.x || gxy.y >= {size}.y) {{ return; }}\n\tfloat2 pos = (gxy + 0.5f) * {pt};\n\tfloat2 step = 8 * {pt};\n\n\t{output}[gxy] = Pass{pass}(pos);\n\n\tgxy.x += 8u;\n\tpos.x += step.x;\n\tif (gxy.x < {size}.x && gxy.y < {size}.y) {{\n\t\t{output}[gxy] = Pass{pass}(pos);\n\t}}\n\n\tgxy.y += 8u;\n\tpos.y += step.y;\n\tif (gxy.x < {size}.x && gxy.y < {size}.y) {{\n\t\t{output}[gxy] = Pass{pass}(pos);\n\t}}\n\n\tgxy.x -= 8u;\n\tpos.x -= step.x;\n\tif (gxy.x < {size}.x && gxy.y < {size}.y) {{\n\t\t{output}[gxy] = Pass{pass}(pos);\n\t}}\n}}\n",
                size = size_expr,
                pt = pt_expr,
                output = output.name,
                pass = pass.index
            ));
        }
    }
    Ok(())
}

fn sanitize_file_name(name: &str) -> String {
    name.chars()
        .map(|ch| if ch.is_ascii_alphanumeric() { ch } else { '_' })
        .collect()
}

struct CpuPresenterApp<F, I>
where
    F: FnMut() -> Result<Option<CpuFrame>, String> + 'static,
    I: FnMut(PresenterInputEvent) -> Result<(), String> + 'static,
{
    options: PresenterOptions,
    frame_source: F,
    input_sink: I,
    presenter: Option<WgpuCpuPresenter>,
    last_frame: Option<CpuFrame>,
    fatal_error: Option<RenderError>,
}

impl<F, I> winit::application::ApplicationHandler for CpuPresenterApp<F, I>
where
    F: FnMut() -> Result<Option<CpuFrame>, String> + 'static,
    I: FnMut(PresenterInputEvent) -> Result<(), String> + 'static,
{
    fn resumed(&mut self, event_loop: &winit::event_loop::ActiveEventLoop) {
        if self.presenter.is_some() {
            return;
        }

        match WgpuCpuPresenter::new(event_loop, &self.options) {
            Ok(presenter) => self.presenter = Some(presenter),
            Err(err) => {
                self.fatal_error = Some(err);
                event_loop.exit();
            }
        }
    }

    fn window_event(
        &mut self,
        event_loop: &winit::event_loop::ActiveEventLoop,
        window_id: winit::window::WindowId,
        event: winit::event::WindowEvent,
    ) {
        let Some(presenter) = &mut self.presenter else {
            return;
        };
        if presenter.window.id() != window_id {
            return;
        }

        match event {
            winit::event::WindowEvent::CloseRequested => {
                self.emit_input(event_loop, PresenterInputEvent::Focused { focused: false });
                event_loop.exit();
            }
            winit::event::WindowEvent::Resized(size) => {
                presenter.resize(size);
                self.emit_input(
                    event_loop,
                    PresenterInputEvent::Resized {
                        width: size.width,
                        height: size.height,
                    },
                );
            }
            winit::event::WindowEvent::CursorMoved { position, .. } => {
                presenter.set_cursor_position(Some((position.x as f32, position.y as f32)));
                self.emit_input(
                    event_loop,
                    PresenterInputEvent::PointerMoved {
                        x: position.x,
                        y: position.y,
                    },
                );
            }
            winit::event::WindowEvent::CursorLeft { .. } => {
                presenter.set_cursor_position(None);
            }
            winit::event::WindowEvent::MouseInput { state, button, .. } => {
                self.emit_input(
                    event_loop,
                    PresenterInputEvent::PointerButton {
                        button: convert_mouse_button(button),
                        state: convert_button_state(state),
                    },
                );
            }
            winit::event::WindowEvent::MouseWheel { delta, .. } => {
                let (dx, dy) = convert_mouse_wheel(delta);
                self.emit_input(event_loop, PresenterInputEvent::MouseWheel { dx, dy });
            }
            winit::event::WindowEvent::KeyboardInput { event, .. } => {
                if self.handle_local_keyboard(event_loop, &event) {
                    return;
                }
                if !event.repeat {
                    self.emit_input(
                        event_loop,
                        PresenterInputEvent::Keyboard {
                            physical_key: format!("{:?}", event.physical_key),
                            native_keycode: native_keycode(&event.physical_key),
                            state: convert_button_state(event.state),
                        },
                    );
                }
            }
            winit::event::WindowEvent::Focused(focused) => {
                self.emit_input(event_loop, PresenterInputEvent::Focused { focused });
            }
            winit::event::WindowEvent::RedrawRequested => {
                match (self.frame_source)() {
                    Ok(Some(frame)) => self.last_frame = Some(frame),
                    Ok(None) => {}
                    Err(err) => {
                        self.fatal_error = Some(RenderError::FrameSource(err));
                        event_loop.exit();
                        return;
                    }
                }

                if let Err(err) = presenter.render(self.last_frame.as_ref()) {
                    self.fatal_error = Some(err);
                    event_loop.exit();
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &winit::event_loop::ActiveEventLoop) {
        if let Some(presenter) = &self.presenter {
            presenter.window.request_redraw();
        }
    }
}

impl<F, I> CpuPresenterApp<F, I>
where
    F: FnMut() -> Result<Option<CpuFrame>, String> + 'static,
    I: FnMut(PresenterInputEvent) -> Result<(), String> + 'static,
{
    fn emit_input(
        &mut self,
        event_loop: &winit::event_loop::ActiveEventLoop,
        event: PresenterInputEvent,
    ) {
        if let Err(err) = (self.input_sink)(event) {
            self.fatal_error = Some(RenderError::InputSink(err));
            event_loop.exit();
        }
    }

    fn handle_local_keyboard(
        &mut self,
        _event_loop: &winit::event_loop::ActiveEventLoop,
        event: &winit::event::KeyEvent,
    ) -> bool {
        if event.repeat || event.state != winit::event::ElementState::Pressed {
            return false;
        }
        let Some(presenter) = &mut self.presenter else {
            return false;
        };
        if matches!(
            event.physical_key,
            winit::keyboard::PhysicalKey::Code(winit::keyboard::KeyCode::F12)
        ) && presenter.screenshots_enabled()
        {
            presenter.request_screenshot();
            return true;
        }
        false
    }
}

fn convert_button_state(state: winit::event::ElementState) -> PresenterButtonState {
    match state {
        winit::event::ElementState::Pressed => PresenterButtonState::Pressed,
        winit::event::ElementState::Released => PresenterButtonState::Released,
    }
}

fn convert_mouse_button(button: winit::event::MouseButton) -> PresenterMouseButton {
    match button {
        winit::event::MouseButton::Left => PresenterMouseButton::Left,
        winit::event::MouseButton::Right => PresenterMouseButton::Right,
        winit::event::MouseButton::Middle => PresenterMouseButton::Middle,
        winit::event::MouseButton::Back => PresenterMouseButton::Back,
        winit::event::MouseButton::Forward => PresenterMouseButton::Forward,
        winit::event::MouseButton::Other(code) => PresenterMouseButton::Other(code),
    }
}

fn convert_mouse_wheel(delta: winit::event::MouseScrollDelta) -> (f64, f64) {
    match delta {
        winit::event::MouseScrollDelta::LineDelta(dx, dy) => (dx as f64, dy as f64),
        winit::event::MouseScrollDelta::PixelDelta(position) => (position.x, position.y),
    }
}

fn native_keycode(physical_key: &winit::keyboard::PhysicalKey) -> Option<u32> {
    match physical_key {
        winit::keyboard::PhysicalKey::Unidentified(winit::keyboard::NativeKeyCode::Xkb(code)) => {
            Some(*code)
        }
        _ => None,
    }
}

struct WgpuCpuPresenter {
    window: Arc<winit::window::Window>,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    blit_filter: PresenterFilter,
    filter_buffer: wgpu::Buffer,
    effect_executor: Option<EffectGraphExecutor>,
    effect_graph_builder: Option<EffectGraphBuilder>,
    uploaded: Option<UploadedFrame>,
    software_cursor: bool,
    cursor_position: Option<(f32, f32)>,
    screenshot_dir: Option<PathBuf>,
    screenshot_counter: u64,
    screenshot_requested: bool,
}

impl WgpuCpuPresenter {
    fn new(
        event_loop: &winit::event_loop::ActiveEventLoop,
        options: &PresenterOptions,
    ) -> Result<Self, RenderError> {
        let size = winit::dpi::PhysicalSize::new(options.width, options.height);
        let mut attributes = winit::window::Window::default_attributes()
            .with_title(options.title.clone())
            .with_inner_size(size);
        if matches!(
            options.window_mode,
            PresenterWindowMode::BorderlessFullscreen
        ) {
            attributes =
                attributes.with_fullscreen(Some(winit::window::Fullscreen::Borderless(None)));
        }
        let window = Arc::new(
            event_loop
                .create_window(attributes)
                .map_err(|err| RenderError::Window(err.to_string()))?,
        );
        window.set_cursor_visible(!options.software_cursor);

        let use_effect_graph =
            options.effect_graph.is_some() || options.effect_graph_builder.is_some();
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: if use_effect_graph {
                wgpu::Backends::VULKAN
            } else {
                wgpu::Backends::all()
            },
            ..Default::default()
        });
        let surface = instance
            .create_surface(window.clone())
            .map_err(|err| RenderError::Surface(err.to_string()))?;
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: Some(&surface),
        }))
        .map_err(|err| RenderError::Adapter(err.to_string()))?;
        if use_effect_graph && !adapter.features().contains(effect_device_features()) {
            return Err(RenderError::Adapter(
                "selected presenter adapter does not support required MagpieFX Vulkan features"
                    .to_string(),
            ));
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("magpie-presenter-device"),
            required_features: if use_effect_graph {
                effect_device_features()
            } else {
                wgpu::Features::empty()
            },
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .map_err(|err| RenderError::Device(err.to_string()))?;

        let window_size = window.inner_size();
        let mut config = surface
            .get_default_config(
                &adapter,
                window_size.width.max(1),
                window_size.height.max(1),
            )
            .ok_or_else(|| {
                RenderError::Surface("surface is not supported by adapter".to_string())
            })?;
        config.present_mode = wgpu::PresentMode::AutoVsync;
        surface.configure(&device, &config);

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("magpie-blit-bind-group-layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float {
                            filterable: !use_effect_graph,
                        },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(if use_effect_graph {
                        wgpu::SamplerBindingType::NonFiltering
                    } else {
                        wgpu::SamplerBindingType::Filtering
                    }),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("magpie-blit-pipeline-layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("magpie-blit-shader"),
            source: wgpu::ShaderSource::Wgsl(BLIT_SHADER.into()),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("magpie-blit-pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview: None,
            cache: None,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("magpie-blit-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: if use_effect_graph {
                wgpu::FilterMode::Nearest
            } else {
                wgpu::FilterMode::Linear
            },
            min_filter: if use_effect_graph {
                wgpu::FilterMode::Nearest
            } else {
                wgpu::FilterMode::Linear
            },
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        let filter = if use_effect_graph {
            PresenterFilter::Nearest
        } else {
            options.filter
        };
        let filter_uniform = presenter_uniform_bytes(filter, None, false);
        let filter_buffer = {
            use wgpu::util::DeviceExt;
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("magpie-presenter-filter"),
                contents: &filter_uniform,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        };
        let effect_executor = options
            .effect_graph
            .clone()
            .map(|graph| EffectGraphExecutor::new(&device, &queue, graph))
            .transpose()?;

        Ok(Self {
            window,
            surface,
            device,
            queue,
            config,
            pipeline,
            bind_group_layout,
            sampler,
            blit_filter: filter,
            filter_buffer,
            effect_executor,
            effect_graph_builder: options.effect_graph_builder.clone(),
            uploaded: None,
            software_cursor: options.software_cursor,
            cursor_position: None,
            screenshot_dir: options.screenshot_dir.clone(),
            screenshot_counter: 0,
            screenshot_requested: options.screenshot_on_start && options.screenshot_dir.is_some(),
        })
    }

    fn screenshots_enabled(&self) -> bool {
        self.screenshot_dir.is_some()
    }

    fn request_screenshot(&mut self) {
        self.screenshot_requested = true;
    }

    fn set_cursor_position(&mut self, position: Option<(f32, f32)>) {
        self.cursor_position = position;
    }

    fn resize(&mut self, size: winit::dpi::PhysicalSize<u32>) {
        if size.width == 0 || size.height == 0 {
            return;
        }
        self.config.width = size.width;
        self.config.height = size.height;
        self.surface.configure(&self.device, &self.config);
    }

    fn render(&mut self, frame: Option<&CpuFrame>) -> Result<(), RenderError> {
        if let Some(frame) = frame {
            self.upload_frame(frame)?;
        }
        if let Some(uploaded) = &self.uploaded {
            let input_size = EffectGraphSize::new(uploaded.width, uploaded.height);
            let target_size = self.render_target_size();
            self.ensure_effect_executor(input_size, target_size)?;
        }

        let surface_texture = match self.surface.get_current_texture() {
            Ok(texture) => texture,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                self.surface.configure(&self.device, &self.config);
                return Ok(());
            }
            Err(wgpu::SurfaceError::Timeout) => return Ok(()),
            Err(err) => return Err(RenderError::Surface(err.to_string())),
        };
        let view = surface_texture
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("magpie-presenter-encoder"),
            });
        self.queue.write_buffer(
            &self.filter_buffer,
            0,
            &presenter_uniform_bytes(self.blit_filter, self.cursor_position, self.software_cursor),
        );
        let screenshot_path = self.take_pending_screenshot_path();
        let mut screenshot = None;
        let source_bind_group = if let Some(uploaded) = &self.uploaded {
            let source = if let Some(effect_executor) = &mut self.effect_executor {
                let input_size = EffectGraphSize::new(uploaded.width, uploaded.height);
                let output = effect_executor.dispatch(
                    &self.device,
                    &self.queue,
                    &mut encoder,
                    &uploaded.view,
                    input_size,
                )?;
                PresentedTexture {
                    texture: output.texture,
                    view: output.view,
                    size: output.size,
                }
            } else {
                PresentedTexture {
                    texture: &uploaded.texture,
                    view: &uploaded.view,
                    size: EffectGraphSize::new(uploaded.width, uploaded.height),
                }
            };
            if let Some(path) = screenshot_path {
                screenshot = Some(prepare_presenter_screenshot(
                    &self.device,
                    &mut encoder,
                    source.texture,
                    source.size,
                    path,
                )?);
            }
            Some(create_blit_bind_group(
                &self.device,
                &self.bind_group_layout,
                &self.sampler,
                &self.filter_buffer,
                source.view,
            ))
        } else {
            None
        };

        {
            let color_attachments = [Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })];
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("magpie-presenter-pass"),
                color_attachments: &color_attachments,
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            if let Some(bind_group) = &source_bind_group {
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, bind_group, &[]);
                pass.draw(0..3, 0..1);
            }
        }

        self.queue.submit([encoder.finish()]);
        surface_texture.present();
        if let Some(screenshot) = screenshot {
            write_presenter_screenshot(&self.device, screenshot)?;
        }
        Ok(())
    }

    fn ensure_effect_executor(
        &mut self,
        input_size: EffectGraphSize,
        target_size: EffectGraphSize,
    ) -> Result<(), RenderError> {
        if !effect_executor_needs_rebuild(self.effect_executor.as_ref(), input_size, target_size) {
            return Ok(());
        }
        let Some(builder) = &self.effect_graph_builder else {
            return Ok(());
        };
        let graph = builder(input_size, target_size)?;
        self.effect_executor = Some(EffectGraphExecutor::new(&self.device, &self.queue, graph)?);
        Ok(())
    }

    fn render_target_size(&self) -> EffectGraphSize {
        EffectGraphSize::new(self.config.width.max(1), self.config.height.max(1))
    }

    fn take_pending_screenshot_path(&mut self) -> Option<PathBuf> {
        if !self.screenshot_requested {
            return None;
        }
        self.screenshot_requested = false;
        let dir = self.screenshot_dir.as_ref()?;
        self.screenshot_counter += 1;
        Some(screenshot_file_path(dir, self.screenshot_counter))
    }

    fn upload_frame(&mut self, frame: &CpuFrame) -> Result<(), RenderError> {
        validate_cpu_frame(frame)?;
        let format = frame.format.texture_format();
        let recreate = self
            .uploaded
            .as_ref()
            .map(|uploaded| {
                uploaded.width != frame.width
                    || uploaded.height != frame.height
                    || uploaded.format != format
            })
            .unwrap_or(true);

        if recreate {
            let texture = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("magpie-cpu-frame-texture"),
                size: wgpu::Extent3d {
                    width: frame.width,
                    height: frame.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            self.uploaded = Some(UploadedFrame {
                width: frame.width,
                height: frame.height,
                format,
                texture,
                view,
            });
        }

        let uploaded = self.uploaded.as_ref().expect("uploaded texture exists");
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &uploaded.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &frame.data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(frame.stride as u32),
                rows_per_image: Some(frame.height),
            },
            wgpu::Extent3d {
                width: frame.width,
                height: frame.height,
                depth_or_array_layers: 1,
            },
        );
        Ok(())
    }
}

struct UploadedFrame {
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

struct PresentedTexture<'a> {
    texture: &'a wgpu::Texture,
    view: &'a wgpu::TextureView,
    size: EffectGraphSize,
}

struct PendingScreenshot {
    path: PathBuf,
    buffer: wgpu::Buffer,
    size: EffectGraphSize,
    format: wgpu::TextureFormat,
    bytes_per_row: u32,
    unpadded_bytes_per_row: u32,
}

fn prepare_presenter_screenshot(
    device: &wgpu::Device,
    encoder: &mut wgpu::CommandEncoder,
    texture: &wgpu::Texture,
    size: EffectGraphSize,
    path: PathBuf,
) -> Result<PendingScreenshot, RenderError> {
    let bytes_per_pixel = texture_format_bytes_per_pixel(texture.format()).ok_or_else(|| {
        RenderError::Screenshot(format!(
            "texture format {:?} is not supported for presenter screenshots",
            texture.format()
        ))
    })?;
    let unpadded_bytes_per_row = size
        .width
        .checked_mul(bytes_per_pixel)
        .ok_or_else(|| RenderError::Screenshot("screenshot row size overflowed".to_string()))?;
    let bytes_per_row = align_copy_bytes_per_row(unpadded_bytes_per_row);
    let output_size = (bytes_per_row as u64)
        .checked_mul(size.height as u64)
        .ok_or_else(|| RenderError::Screenshot("screenshot buffer size overflowed".to_string()))?;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("magpie-presenter-screenshot-readback"),
        size: output_size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(size.height),
            },
        },
        wgpu::Extent3d {
            width: size.width,
            height: size.height,
            depth_or_array_layers: 1,
        },
    );
    Ok(PendingScreenshot {
        path,
        buffer,
        size,
        format: texture.format(),
        bytes_per_row,
        unpadded_bytes_per_row,
    })
}

fn write_presenter_screenshot(
    device: &wgpu::Device,
    screenshot: PendingScreenshot,
) -> Result<(), RenderError> {
    let slice = screenshot.buffer.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = tx.send(result);
    });
    device
        .poll(wgpu::PollType::Wait)
        .map_err(|err| RenderError::Screenshot(err.to_string()))?;
    rx.recv()
        .map_err(|err| RenderError::Screenshot(err.to_string()))?
        .map_err(|err| RenderError::Screenshot(format!("{err:?}")))?;
    let mapped = slice.get_mapped_range();
    let data = mapped.to_vec();
    drop(mapped);
    screenshot.buffer.unmap();

    let output = OffscreenRenderOutput {
        size: screenshot.size,
        format: screenshot.format,
        bytes_per_row: screenshot.bytes_per_row,
        unpadded_bytes_per_row: screenshot.unpadded_bytes_per_row,
        data,
    };
    let ppm = output.to_rgba8()?.to_ppm();
    if let Some(parent) = screenshot.path.parent() {
        fs::create_dir_all(parent).map_err(|err| RenderError::Screenshot(err.to_string()))?;
    }
    fs::write(&screenshot.path, ppm).map_err(|err| RenderError::Screenshot(err.to_string()))?;
    eprintln!("screenshot written to {}", screenshot.path.display());
    Ok(())
}

fn screenshot_file_path(dir: &Path, index: u64) -> PathBuf {
    dir.join(format!("magpie-screenshot-{index:06}.ppm"))
}

fn create_blit_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    filter_buffer: &wgpu::Buffer,
    source_view: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("magpie-blit-bind-group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(source_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: filter_buffer.as_entire_binding(),
            },
        ],
    })
}

fn validate_cpu_frame(frame: &CpuFrame) -> Result<(), RenderError> {
    if frame.width == 0 || frame.height == 0 {
        return Err(RenderError::InvalidFrame(
            "width and height must be non-zero".to_string(),
        ));
    }
    let min_stride = frame.width as usize * 4;
    if frame.stride < min_stride {
        return Err(RenderError::InvalidFrame(format!(
            "stride {} is smaller than row size {min_stride}",
            frame.stride
        )));
    }
    let required = frame
        .stride
        .saturating_mul(frame.height.saturating_sub(1) as usize)
        .saturating_add(min_stride);
    if frame.data.len() < required {
        return Err(RenderError::InvalidFrame(format!(
            "buffer has {} bytes but {required} are required",
            frame.data.len()
        )));
    }
    Ok(())
}

fn presenter_uniform_bytes(
    filter: PresenterFilter,
    cursor_position: Option<(f32, f32)>,
    software_cursor: bool,
) -> [u8; 16] {
    let mut bytes = [0u8; 16];
    bytes[0..4].copy_from_slice(&filter.shader_mode().to_ne_bytes());
    let cursor_visible = u32::from(software_cursor && cursor_position.is_some());
    bytes[4..8].copy_from_slice(&cursor_visible.to_ne_bytes());
    let (cursor_x, cursor_y) = cursor_position.unwrap_or((0.0, 0.0));
    bytes[8..12].copy_from_slice(&cursor_x.to_ne_bytes());
    bytes[12..16].copy_from_slice(&cursor_y.to_ne_bytes());
    bytes
}

const BLIT_SHADER: &str = r#"
struct FilterUniform {
    mode: u32,
    cursor_visible: u32,
    cursor_x: f32,
    cursor_y: f32,
};

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0)
    );
    var uvs = array<vec2<f32>, 3>(
        vec2<f32>(0.0, 1.0),
        vec2<f32>(2.0, 1.0),
        vec2<f32>(0.0, -1.0)
    );

    var output: VertexOutput;
    output.position = vec4<f32>(positions[vertex_index], 0.0, 1.0);
    output.uv = uvs[vertex_index];
    return output;
}

@group(0) @binding(0) var source_texture: texture_2d<f32>;
@group(0) @binding(1) var source_sampler: sampler;
@group(0) @binding(2) var<uniform> filter_uniform: FilterUniform;

fn clamp_coord(coord: vec2<i32>, dims: vec2<i32>) -> vec2<i32> {
    return clamp(coord, vec2<i32>(0, 0), dims - vec2<i32>(1, 1));
}

fn sample_nearest(uv: vec2<f32>) -> vec4<f32> {
    let dims_u = textureDimensions(source_texture);
    let dims = vec2<i32>(dims_u);
    let coord = clamp_coord(vec2<i32>(floor(uv * vec2<f32>(dims_u))), dims);
    return textureLoad(source_texture, coord, 0);
}

fn cubic_weight(x_in: f32) -> f32 {
    let x = abs(x_in);
    let x2 = x * x;
    let x3 = x2 * x;
    if (x < 1.0) {
        return 1.5 * x3 - 2.5 * x2 + 1.0;
    }
    if (x < 2.0) {
        return -0.5 * x3 + 2.5 * x2 - 4.0 * x + 2.0;
    }
    return 0.0;
}

fn sample_bicubic(uv: vec2<f32>) -> vec4<f32> {
    let dims_u = textureDimensions(source_texture);
    let dims = vec2<i32>(dims_u);
    let pos = uv * vec2<f32>(dims_u) - vec2<f32>(0.5, 0.5);
    let base = vec2<i32>(floor(pos));
    let frac = fract(pos);

    var color = vec4<f32>(0.0);
    var total = 0.0;
    for (var y = -1; y <= 2; y = y + 1) {
        let wy = cubic_weight(f32(y) - frac.y);
        for (var x = -1; x <= 2; x = x + 1) {
            let wx = cubic_weight(f32(x) - frac.x);
            let weight = wx * wy;
            let coord = clamp_coord(base + vec2<i32>(x, y), dims);
            color = color + textureLoad(source_texture, coord, 0) * weight;
            total = total + weight;
        }
    }
    return color / max(total, 0.00001);
}

fn cursor_mask(p: vec2<f32>, expand: f32) -> bool {
    let blade = p.y >= -expand &&
        p.y <= 19.0 + expand &&
        p.x >= -expand &&
        p.x <= p.y * 0.55 + 3.0 + expand;
    let shaft = p.y >= 12.0 - expand &&
        p.y <= 23.0 + expand &&
        p.x >= 4.0 - expand &&
        p.x <= 9.0 + expand;
    return blade || shaft;
}

fn apply_cursor(color: vec4<f32>, pixel: vec2<f32>) -> vec4<f32> {
    if (filter_uniform.cursor_visible == 0u) {
        return color;
    }

    let p = pixel - vec2<f32>(filter_uniform.cursor_x, filter_uniform.cursor_y);
    if (cursor_mask(p, 1.5)) {
        if (cursor_mask(p, 0.0)) {
            return vec4<f32>(1.0, 1.0, 1.0, 1.0);
        }
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    return color;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    var color: vec4<f32>;
    if (filter_uniform.mode == 0u) {
        color = sample_nearest(input.uv);
    } else if (filter_uniform.mode == 2u) {
        color = sample_bicubic(input.uv);
    } else {
        color = textureSample(source_texture, source_sampler, input.uv);
    }
    return apply_cursor(color, input.position.xy);
}
"#;

#[allow(dead_code)]
fn _format_name(format: EffectTextureFormat) -> &'static str {
    format.magpie_name()
}

#[allow(dead_code)]
fn _path_exists(path: &Path) -> bool {
    path.exists()
}
