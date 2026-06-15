use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, HashSet},
    fmt, fs,
    path::{Path, PathBuf},
    str::FromStr,
};
use walkdir::WalkDir;

const META: &str = "//!";
const MAGPIE_FX_VERSION: u32 = 4;

#[derive(Debug, thiserror::Error)]
pub enum EffectError {
    #[error("failed to read effect `{name}` from {path}: {source}")]
    Read {
        name: String,
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("invalid MagpieFX source for `{name}`: {message}")]
    Parse { name: String, message: String },
    #[error("failed to evaluate `{expr}`: {message}")]
    Expr { expr: String, message: String },
    #[error("effect `{0}` is not available")]
    Missing(String),
    #[error("effect directory does not exist: {0}")]
    MissingEffectsDir(PathBuf),
    #[error("effect `{name}` has no texture index {index}")]
    TextureIndex { name: String, index: usize },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ScalingType {
    Normal,
    Fit,
    Absolute,
    Fill,
}

impl Default for ScalingType {
    fn default() -> Self {
        Self::Normal
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EffectOption {
    pub name: String,
    #[serde(default)]
    pub parameters: HashMap<String, f32>,
    #[serde(default)]
    pub scaling_type: ScalingType,
    #[serde(default = "default_scale")]
    pub scale: (f32, f32),
}

impl EffectOption {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            parameters: HashMap::new(),
            scaling_type: ScalingType::Normal,
            scale: default_scale(),
        }
    }

    pub fn has_scale(&self) -> bool {
        self.scaling_type != ScalingType::Normal
            || (self.scale.0 - 1.0).abs() > f32::EPSILON
            || (self.scale.1 - 1.0).abs() > f32::EPSILON
    }
}

fn default_scale() -> (f32, f32) {
    (1.0, 1.0)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScalingMode {
    pub name: String,
    pub effects: Vec<EffectOption>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EffectTextureFormat {
    R32G32B32A32Float,
    R16G16B16A16Float,
    R16G16B16A16Unorm,
    R16G16B16A16Snorm,
    R32G32Float,
    R10G10B10A2Unorm,
    R11G11B10Float,
    R8G8B8A8Unorm,
    R8G8B8A8Snorm,
    R16G16Float,
    R16G16Unorm,
    R16G16Snorm,
    R32Float,
    R8G8Unorm,
    R8G8Snorm,
    R16Float,
    R16Unorm,
    R16Snorm,
    R8Unorm,
    R8Snorm,
    Unknown,
}

impl EffectTextureFormat {
    pub fn magpie_name(self) -> &'static str {
        match self {
            Self::R32G32B32A32Float => "R32G32B32A32_FLOAT",
            Self::R16G16B16A16Float => "R16G16B16A16_FLOAT",
            Self::R16G16B16A16Unorm => "R16G16B16A16_UNORM",
            Self::R16G16B16A16Snorm => "R16G16B16A16_SNORM",
            Self::R32G32Float => "R32G32_FLOAT",
            Self::R10G10B10A2Unorm => "R10G10B10A2_UNORM",
            Self::R11G11B10Float => "R11G11B10_FLOAT",
            Self::R8G8B8A8Unorm => "R8G8B8A8_UNORM",
            Self::R8G8B8A8Snorm => "R8G8B8A8_SNORM",
            Self::R16G16Float => "R16G16_FLOAT",
            Self::R16G16Unorm => "R16G16_UNORM",
            Self::R16G16Snorm => "R16G16_SNORM",
            Self::R32Float => "R32_FLOAT",
            Self::R8G8Unorm => "R8G8_UNORM",
            Self::R8G8Snorm => "R8G8_SNORM",
            Self::R16Float => "R16_FLOAT",
            Self::R16Unorm => "R16_UNORM",
            Self::R16Snorm => "R16_SNORM",
            Self::R8Unorm => "R8_UNORM",
            Self::R8Snorm => "R8_SNORM",
            Self::Unknown => "UNKNOWN",
        }
    }

    pub fn srv_texel_type(self, fp16: bool) -> &'static str {
        match self {
            Self::R32G32B32A32Float => "float4",
            Self::R32G32Float => "float2",
            Self::R32Float => "float",
            Self::R11G11B10Float => {
                if fp16 {
                    "MF3"
                } else {
                    "float3"
                }
            }
            Self::R16G16B16A16Float
            | Self::R16G16B16A16Unorm
            | Self::R16G16B16A16Snorm
            | Self::R10G10B10A2Unorm
            | Self::R8G8B8A8Unorm
            | Self::R8G8B8A8Snorm
            | Self::Unknown => {
                if fp16 {
                    "MF4"
                } else {
                    "float4"
                }
            }
            Self::R16G16Float
            | Self::R16G16Unorm
            | Self::R16G16Snorm
            | Self::R8G8Unorm
            | Self::R8G8Snorm => {
                if fp16 {
                    "MF2"
                } else {
                    "float2"
                }
            }
            Self::R16Float | Self::R16Unorm | Self::R16Snorm | Self::R8Unorm | Self::R8Snorm => {
                if fp16 {
                    "MF"
                } else {
                    "float"
                }
            }
        }
    }

    pub fn uav_texel_type(self, fp16: bool) -> &'static str {
        match self {
            Self::R16G16B16A16Unorm | Self::R10G10B10A2Unorm | Self::R8G8B8A8Unorm => {
                if fp16 {
                    "unorm MF4"
                } else {
                    "unorm float4"
                }
            }
            Self::R16G16B16A16Snorm | Self::R8G8B8A8Snorm => {
                if fp16 {
                    "snorm MF4"
                } else {
                    "snorm float4"
                }
            }
            Self::R16G16Unorm | Self::R8G8Unorm => {
                if fp16 {
                    "unorm MF2"
                } else {
                    "unorm float2"
                }
            }
            Self::R16G16Snorm | Self::R8G8Snorm => {
                if fp16 {
                    "snorm MF2"
                } else {
                    "snorm float2"
                }
            }
            Self::R16Unorm | Self::R8Unorm => {
                if fp16 {
                    "unorm MF"
                } else {
                    "unorm float"
                }
            }
            Self::R16Snorm | Self::R8Snorm => {
                if fp16 {
                    "snorm MF"
                } else {
                    "snorm float"
                }
            }
            _ => self.srv_texel_type(fp16),
        }
    }
}

impl FromStr for EffectTextureFormat {
    type Err = ();

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let normalized = value.trim().to_ascii_uppercase();
        let result = match normalized.as_str() {
            "R32G32B32A32_FLOAT" => Self::R32G32B32A32Float,
            "R16G16B16A16_FLOAT" => Self::R16G16B16A16Float,
            "R16G16B16A16_UNORM" => Self::R16G16B16A16Unorm,
            "R16G16B16A16_SNORM" => Self::R16G16B16A16Snorm,
            "R32G32_FLOAT" => Self::R32G32Float,
            "R10G10B10A2_UNORM" => Self::R10G10B10A2Unorm,
            "R11G11B10_FLOAT" => Self::R11G11B10Float,
            "R8G8B8A8_UNORM" => Self::R8G8B8A8Unorm,
            "R8G8B8A8_SNORM" => Self::R8G8B8A8Snorm,
            "R16G16_FLOAT" => Self::R16G16Float,
            "R16G16_UNORM" => Self::R16G16Unorm,
            "R16G16_SNORM" => Self::R16G16Snorm,
            "R32_FLOAT" => Self::R32Float,
            "R8G8_UNORM" => Self::R8G8Unorm,
            "R8G8_SNORM" => Self::R8G8Snorm,
            "R16_FLOAT" => Self::R16Float,
            "R16_UNORM" => Self::R16Unorm,
            "R16_SNORM" => Self::R16Snorm,
            "R8_UNORM" => Self::R8Unorm,
            "R8_SNORM" => Self::R8Snorm,
            _ => return Err(()),
        };
        Ok(result)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EffectSamplerFilterType {
    Linear,
    Point,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EffectSamplerAddressType {
    Clamp,
    Wrap,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EffectSamplerDesc {
    pub name: String,
    pub filter_type: EffectSamplerFilterType,
    pub address_type: EffectSamplerAddressType,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum EffectParameterKind {
    Float {
        default: f32,
        min: f32,
        max: f32,
        step: f32,
    },
    Int {
        default: i32,
        min: i32,
        max: i32,
        step: i32,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EffectParameterDesc {
    pub name: String,
    pub label: Option<String>,
    pub kind: EffectParameterKind,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EffectTextureDesc {
    pub name: String,
    pub size_expr: Option<(String, String)>,
    pub format: EffectTextureFormat,
    pub source: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EffectPassStyle {
    Compute,
    Pixel,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EffectPassDesc {
    pub index: u32,
    pub inputs: Vec<usize>,
    pub outputs: Vec<usize>,
    pub num_threads: [u32; 3],
    pub block_size: [u32; 2],
    pub style: EffectPassStyle,
    pub desc: String,
    pub source: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EffectFlags {
    pub use_dynamic: bool,
    pub use_mul_add: bool,
    pub support_fp16: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EffectDesc {
    pub name: String,
    pub sort_name: Option<String>,
    pub flags: EffectFlags,
    pub params: Vec<EffectParameterDesc>,
    pub textures: Vec<EffectTextureDesc>,
    pub samplers: Vec<EffectSamplerDesc>,
    pub common_blocks: Vec<String>,
    pub passes: Vec<EffectPassDesc>,
}

impl EffectDesc {
    pub fn output_size_expr(&self) -> Option<&(String, String)> {
        self.textures.get(1).and_then(|tex| tex.size_expr.as_ref())
    }

    pub fn output_format(&self) -> EffectTextureFormat {
        self.textures
            .get(1)
            .map(|tex| tex.format)
            .unwrap_or(EffectTextureFormat::R8G8B8A8Unorm)
    }

    pub fn texture_index(&self, name: &str) -> Option<usize> {
        self.textures.iter().position(|tex| tex.name == name)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EffectGraphSize {
    pub width: u32,
    pub height: u32,
}

impl EffectGraphSize {
    pub fn new(width: u32, height: u32) -> Self {
        Self { width, height }
    }
}

#[derive(Debug, Clone)]
pub struct EffectLibrary {
    effects_dir: PathBuf,
}

impl EffectLibrary {
    pub fn new(effects_dir: impl Into<PathBuf>) -> Self {
        Self {
            effects_dir: effects_dir.into(),
        }
    }

    pub fn default_from_workspace() -> Self {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        let workspace_effects = cwd.join("Magpie/src/Effects");
        if workspace_effects.exists() {
            Self::new(workspace_effects)
        } else {
            Self::new("/usr/share/magpie-linux/effects")
        }
    }

    pub fn effects_dir(&self) -> &Path {
        &self.effects_dir
    }

    pub fn load(&self, name: &str) -> Result<EffectDesc, EffectError> {
        let path = self.path_for(name);
        let source = fs::read_to_string(&path).map_err(|source| EffectError::Read {
            name: name.to_string(),
            path: path.clone(),
            source,
        })?;
        parse_effect_source(name, &source)
    }

    pub fn path_for(&self, name: &str) -> PathBuf {
        let mut path = self.effects_dir.clone();
        for component in name.split(['/', '\\']).filter(|part| !part.is_empty()) {
            path.push(component);
        }
        path.set_extension("hlsl");
        path
    }

    pub fn list_effect_names(&self) -> Result<Vec<String>, EffectError> {
        if !self.effects_dir.exists() {
            return Err(EffectError::MissingEffectsDir(self.effects_dir.clone()));
        }

        let mut result = Vec::new();
        for entry in WalkDir::new(&self.effects_dir)
            .into_iter()
            .filter_map(Result::ok)
        {
            if !entry.file_type().is_file()
                || entry.path().extension().and_then(|v| v.to_str()) != Some("hlsl")
            {
                continue;
            }

            let Ok(relative) = entry.path().strip_prefix(&self.effects_dir) else {
                continue;
            };
            let mut name = relative
                .with_extension("")
                .to_string_lossy()
                .replace('\\', "/");
            if let Some(stripped) = name.strip_prefix("./") {
                name = stripped.to_string();
            }
            result.push(name);
        }
        result.sort();
        Ok(result)
    }
}

pub fn parse_effect_source(
    name: impl Into<String>,
    source: &str,
) -> Result<EffectDesc, EffectError> {
    let name = name.into().replace('\\', "/");
    parse_effect_source_impl(&name, source).map_err(|message| EffectError::Parse { name, message })
}

fn parse_effect_source_impl(name: &str, source: &str) -> Result<EffectDesc, String> {
    let source = remove_comments(source)?;
    let blocks = split_blocks(&source);
    let header = blocks
        .iter()
        .find(|block| block.kind == BlockKind::Header)
        .ok_or_else(|| "missing header block".to_string())?;

    let mut desc = EffectDesc {
        name: name.to_string(),
        sort_name: None,
        flags: EffectFlags::default(),
        params: Vec::new(),
        textures: vec![
            EffectTextureDesc {
                name: "INPUT".to_string(),
                size_expr: Some(("INPUT_WIDTH".to_string(), "INPUT_HEIGHT".to_string())),
                format: EffectTextureFormat::R8G8B8A8Unorm,
                source: None,
            },
            EffectTextureDesc {
                name: "OUTPUT".to_string(),
                size_expr: None,
                format: EffectTextureFormat::R8G8B8A8Unorm,
                source: None,
            },
        ],
        samplers: Vec::new(),
        common_blocks: Vec::new(),
        passes: Vec::new(),
    };

    resolve_header(header, &mut desc)?;

    for block in blocks
        .iter()
        .filter(|block| block.kind == BlockKind::Parameter)
    {
        desc.params.push(resolve_parameter(block)?);
    }

    for block in blocks
        .iter()
        .filter(|block| block.kind == BlockKind::Texture)
    {
        resolve_texture(block, &mut desc)?;
    }

    for block in blocks
        .iter()
        .filter(|block| block.kind == BlockKind::Sampler)
    {
        desc.samplers.push(resolve_sampler(block)?);
    }

    for block in blocks
        .iter()
        .filter(|block| block.kind == BlockKind::Common)
    {
        desc.common_blocks.push(non_directive_source(&block.text));
    }

    let pass_blocks = blocks
        .iter()
        .filter(|block| block.kind == BlockKind::Pass)
        .collect::<Vec<_>>();
    if pass_blocks.is_empty() {
        return Err("missing PASS block".to_string());
    }
    desc.passes = resolve_passes(&pass_blocks, &desc)?;

    ensure_unique_names(&desc)?;
    Ok(desc)
}

pub fn calc_output_size(
    desc: &EffectDesc,
    option: &EffectOption,
    input: EffectGraphSize,
    target: EffectGraphSize,
) -> Result<EffectGraphSize, EffectError> {
    if let Some((width_expr, height_expr)) = desc.output_size_expr() {
        let vars = [
            ("INPUT_WIDTH", input.width as f64),
            ("INPUT_HEIGHT", input.height as f64),
            ("OUTPUT_WIDTH", target.width as f64),
            ("OUTPUT_HEIGHT", target.height as f64),
        ];
        let width = eval_size_expr(width_expr, vars)?;
        let height = eval_size_expr(height_expr, vars)?;
        return Ok(EffectGraphSize::new(width, height));
    }

    let (width, height) = match option.scaling_type {
        ScalingType::Normal => (
            (input.width as f32 * option.scale.0).round() as u32,
            (input.height as f32 * option.scale.1).round() as u32,
        ),
        ScalingType::Absolute => (option.scale.0.round() as u32, option.scale.1.round() as u32),
        ScalingType::Fit => {
            let fill_scale = (target.width as f32 / input.width as f32)
                .min(target.height as f32 / input.height as f32);
            (
                (input.width as f32 * fill_scale * option.scale.0).round() as u32,
                (input.height as f32 * fill_scale * option.scale.1).round() as u32,
            )
        }
        ScalingType::Fill => (target.width, target.height),
    };

    Ok(EffectGraphSize::new(width.max(1), height.max(1)))
}

pub fn calc_texture_size(
    desc: &EffectDesc,
    texture_index: usize,
    input: EffectGraphSize,
    output: EffectGraphSize,
) -> Result<Option<EffectGraphSize>, EffectError> {
    let texture = desc
        .textures
        .get(texture_index)
        .ok_or_else(|| EffectError::TextureIndex {
            name: desc.name.clone(),
            index: texture_index,
        })?;

    let vars = [
        ("INPUT_WIDTH", input.width as f64),
        ("INPUT_HEIGHT", input.height as f64),
        ("OUTPUT_WIDTH", output.width as f64),
        ("OUTPUT_HEIGHT", output.height as f64),
    ];
    if let Some((width_expr, height_expr)) = &texture.size_expr {
        return Ok(Some(EffectGraphSize::new(
            eval_size_expr(width_expr, vars)?,
            eval_size_expr(height_expr, vars)?,
        )));
    }
    if texture.source.is_some() {
        return Ok(None);
    }
    Ok(Some(output))
}

pub fn calc_texture_sizes(
    desc: &EffectDesc,
    input: EffectGraphSize,
    output: EffectGraphSize,
) -> Result<Vec<Option<EffectGraphSize>>, EffectError> {
    (0..desc.textures.len())
        .map(|idx| calc_texture_size(desc, idx, input, output))
        .collect()
}

fn eval_size_expr(expr: &str, vars: [(&str, f64); 4]) -> Result<u32, EffectError> {
    let parsed: meval::Expr = expr
        .parse()
        .map_err(|err: meval::Error| EffectError::Expr {
            expr: expr.to_string(),
            message: err.to_string(),
        })?;
    let value = parsed
        .eval_with_context(vars)
        .map_err(|err| EffectError::Expr {
            expr: expr.to_string(),
            message: err.to_string(),
        })?;
    Ok(value.round().max(1.0) as u32)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlockKind {
    Header,
    Parameter,
    Texture,
    Sampler,
    Common,
    Pass,
}

#[derive(Debug, Clone)]
struct Block {
    kind: BlockKind,
    text: String,
}

fn split_blocks(source: &str) -> Vec<Block> {
    let mut blocks = Vec::new();
    let mut current_kind = BlockKind::Header;
    let mut current = String::new();

    for line in source.lines() {
        if let Some(kind) = line_to_block_kind(line) {
            if !current.is_empty() || current_kind == BlockKind::Header {
                blocks.push(Block {
                    kind: current_kind,
                    text: std::mem::take(&mut current),
                });
            }
            current_kind = kind;
        }
        current.push_str(line);
        current.push('\n');
    }

    if !current.is_empty() {
        blocks.push(Block {
            kind: current_kind,
            text: current,
        });
    }

    blocks
}

fn line_to_block_kind(line: &str) -> Option<BlockKind> {
    let directive = line.trim_start().strip_prefix(META)?.trim_start();
    let head = directive.split_whitespace().next()?.to_ascii_uppercase();
    match head.as_str() {
        "PARAMETER" => Some(BlockKind::Parameter),
        "TEXTURE" => Some(BlockKind::Texture),
        "SAMPLER" => Some(BlockKind::Sampler),
        "COMMON" => Some(BlockKind::Common),
        "PASS" => Some(BlockKind::Pass),
        _ => None,
    }
}

fn directives(block: &str) -> Vec<(String, String)> {
    block
        .lines()
        .filter_map(|line| {
            let value = line.trim_start().strip_prefix(META)?.trim_start();
            let mut parts = value.splitn(2, char::is_whitespace);
            let key = parts.next()?.trim().to_ascii_uppercase();
            let rest = parts.next().unwrap_or("").trim().to_string();
            Some((key, rest))
        })
        .collect()
}

fn non_directive_source(block: &str) -> String {
    block
        .lines()
        .filter(|line| !line.trim_start().starts_with(META))
        .collect::<Vec<_>>()
        .join("\n")
        .trim()
        .to_string()
}

fn resolve_header(block: &Block, desc: &mut EffectDesc) -> Result<(), String> {
    let mut has_magic = false;
    let mut has_version = false;

    for (key, rest) in directives(&block.text) {
        match key.as_str() {
            "MAGPIE" if rest.eq_ignore_ascii_case("EFFECT") => has_magic = true,
            "VERSION" => {
                let version = rest
                    .parse::<u32>()
                    .map_err(|_| format!("invalid VERSION `{rest}`"))?;
                if version != MAGPIE_FX_VERSION {
                    return Err(format!(
                        "unsupported MagpieFX VERSION {version}; expected {MAGPIE_FX_VERSION}"
                    ));
                }
                has_version = true;
            }
            "SORT_NAME" => desc.sort_name = Some(rest),
            "USE" => {
                for flag in split_csv(&rest) {
                    match flag.to_ascii_uppercase().as_str() {
                        "MULADD" => desc.flags.use_mul_add = true,
                        "_DYNAMIC" => desc.flags.use_dynamic = true,
                        _ => {}
                    }
                }
            }
            "CAPABILITY" => {
                for flag in split_csv(&rest) {
                    if flag.eq_ignore_ascii_case("FP16") {
                        desc.flags.support_fp16 = true;
                    }
                }
            }
            _ => {}
        }
    }

    if !has_magic {
        return Err("missing `//!MAGPIE EFFECT`".to_string());
    }
    if !has_version {
        return Err("missing `//!VERSION`".to_string());
    }
    Ok(())
}

fn resolve_parameter(block: &Block) -> Result<EffectParameterDesc, String> {
    let mut label = None;
    let mut default = None;
    let mut min = None;
    let mut max = None;
    let mut step = None;

    for (key, rest) in directives(&block.text) {
        match key.as_str() {
            "LABEL" => label = Some(rest),
            "DEFAULT" => default = Some(rest),
            "MIN" => min = Some(rest),
            "MAX" => max = Some(rest),
            "STEP" => step = Some(rest),
            _ => {}
        }
    }

    let declaration =
        first_code_line(&block.text).ok_or_else(|| "parameter missing declaration".to_string())?;
    let declaration = declaration.trim_end_matches(';').trim();
    let mut parts = declaration.split_whitespace();
    let ty = parts
        .next()
        .ok_or_else(|| "parameter missing type".to_string())?;
    let name = parts
        .next()
        .ok_or_else(|| "parameter missing name".to_string())?;
    if parts.next().is_some() {
        return Err(format!("unsupported parameter declaration `{declaration}`"));
    }

    let default = default.ok_or_else(|| format!("parameter `{name}` missing DEFAULT"))?;
    let min = min.ok_or_else(|| format!("parameter `{name}` missing MIN"))?;
    let max = max.ok_or_else(|| format!("parameter `{name}` missing MAX"))?;
    let step = step.ok_or_else(|| format!("parameter `{name}` missing STEP"))?;

    let kind = match ty {
        "float" => EffectParameterKind::Float {
            default: parse_num(&default, "DEFAULT")?,
            min: parse_num(&min, "MIN")?,
            max: parse_num(&max, "MAX")?,
            step: parse_num(&step, "STEP")?,
        },
        "int" => EffectParameterKind::Int {
            default: parse_num(&default, "DEFAULT")?,
            min: parse_num(&min, "MIN")?,
            max: parse_num(&max, "MAX")?,
            step: parse_num(&step, "STEP")?,
        },
        _ => return Err(format!("unsupported parameter type `{ty}`")),
    };

    Ok(EffectParameterDesc {
        name: name.to_string(),
        label,
        kind,
    })
}

fn resolve_texture(block: &Block, desc: &mut EffectDesc) -> Result<(), String> {
    let mut source = None;
    let mut format = None;
    let mut width = None;
    let mut height = None;

    for (key, rest) in directives(&block.text) {
        match key.as_str() {
            "SOURCE" => source = Some(rest),
            "FORMAT" => {
                format = Some(
                    rest.parse::<EffectTextureFormat>()
                        .map_err(|_| format!("unknown texture format `{rest}`"))?,
                )
            }
            "WIDTH" => width = Some(compact_expr(&rest)),
            "HEIGHT" => height = Some(compact_expr(&rest)),
            _ => {}
        }
    }

    if width.is_some() != height.is_some() {
        return Err("texture WIDTH and HEIGHT must be specified together".to_string());
    }

    let declaration =
        first_code_line(&block.text).ok_or_else(|| "texture missing declaration".to_string())?;
    let name = parse_named_declaration(declaration, "Texture2D")?;

    if name == "INPUT" {
        if source.is_some() || format.is_some() || width.is_some() {
            return Err("INPUT texture cannot have options".to_string());
        }
        return Ok(());
    }

    let size_expr = width.zip(height);
    if name == "OUTPUT" {
        if source.is_some() || format.is_some() {
            return Err("OUTPUT texture cannot have SOURCE or FORMAT".to_string());
        }
        desc.textures[1].size_expr = size_expr;
        return Ok(());
    }

    let format = format
        .or_else(|| source.as_ref().map(|_| EffectTextureFormat::Unknown))
        .ok_or_else(|| format!("texture `{name}` missing FORMAT"))?;

    desc.textures.push(EffectTextureDesc {
        name,
        size_expr,
        format,
        source,
    });
    Ok(())
}

fn resolve_sampler(block: &Block) -> Result<EffectSamplerDesc, String> {
    let mut filter_type = None;
    let mut address_type = EffectSamplerAddressType::Clamp;

    for (key, rest) in directives(&block.text) {
        match key.as_str() {
            "FILTER" => {
                filter_type = Some(match rest.to_ascii_uppercase().as_str() {
                    "LINEAR" => EffectSamplerFilterType::Linear,
                    "POINT" => EffectSamplerFilterType::Point,
                    _ => return Err(format!("unknown sampler filter `{rest}`")),
                })
            }
            "ADDRESS" => {
                address_type = match rest.to_ascii_uppercase().as_str() {
                    "CLAMP" => EffectSamplerAddressType::Clamp,
                    "WRAP" => EffectSamplerAddressType::Wrap,
                    _ => return Err(format!("unknown sampler address `{rest}`")),
                }
            }
            _ => {}
        }
    }

    let declaration =
        first_code_line(&block.text).ok_or_else(|| "sampler missing declaration".to_string())?;
    let name = parse_named_declaration(declaration, "SamplerState")?;

    Ok(EffectSamplerDesc {
        name,
        filter_type: filter_type.ok_or_else(|| "sampler missing FILTER".to_string())?,
        address_type,
    })
}

fn resolve_passes(blocks: &[&Block], desc: &EffectDesc) -> Result<Vec<EffectPassDesc>, String> {
    let mut pass_blocks = blocks
        .iter()
        .map(|block| {
            let pass = directives(&block.text)
                .into_iter()
                .find(|(key, _)| key == "PASS")
                .ok_or_else(|| "PASS block missing PASS directive".to_string())?;
            let index = pass
                .1
                .parse::<u32>()
                .map_err(|_| format!("invalid PASS index `{}`", pass.1))?;
            Ok((index, *block))
        })
        .collect::<Result<Vec<_>, String>>()?;
    pass_blocks.sort_by_key(|(index, _)| *index);

    for (offset, (index, _)) in pass_blocks.iter().enumerate() {
        if *index != offset as u32 + 1 {
            return Err("PASS indices must be contiguous and start at 1".to_string());
        }
    }

    let mut result = Vec::with_capacity(pass_blocks.len());
    let texture_indices = desc
        .textures
        .iter()
        .enumerate()
        .map(|(idx, tex)| (tex.name.as_str(), idx))
        .collect::<HashMap<_, _>>();

    for (position, (index, block)) in pass_blocks.into_iter().enumerate() {
        let mut inputs = None;
        let mut outputs = None;
        let mut block_size = None;
        let mut num_threads = None;
        let mut style = EffectPassStyle::Compute;
        let mut pass_desc = None;

        for (key, rest) in directives(&block.text) {
            match key.as_str() {
                "IN" => inputs = Some(resolve_texture_refs(&rest, &texture_indices)?),
                "OUT" => outputs = Some(resolve_texture_refs(&rest, &texture_indices)?),
                "BLOCK_SIZE" => block_size = Some(parse_u32_pair(&rest, "BLOCK_SIZE")?),
                "NUM_THREADS" => num_threads = Some(parse_u32_triple(&rest, "NUM_THREADS")?),
                "STYLE" => {
                    style = match rest.to_ascii_uppercase().as_str() {
                        "PS" => EffectPassStyle::Pixel,
                        "CS" => EffectPassStyle::Compute,
                        _ => return Err(format!("unknown PASS STYLE `{rest}`")),
                    };
                }
                "DESC" => pass_desc = Some(rest),
                _ => {}
            }
        }

        let inputs = inputs.ok_or_else(|| format!("PASS {index} missing IN"))?;
        let outputs = outputs.ok_or_else(|| format!("PASS {index} missing OUT"))?;
        if outputs.is_empty() || inputs.is_empty() {
            return Err(format!(
                "PASS {index} must have at least one input and output"
            ));
        }

        if position + 1 == blocks.len() && outputs != [1] {
            return Err(format!("last PASS {index} must output OUTPUT"));
        }

        let (block_size, num_threads) = match style {
            EffectPassStyle::Pixel => ([16, 16], [64, 1, 1]),
            EffectPassStyle::Compute => (
                block_size.ok_or_else(|| format!("PASS {index} missing BLOCK_SIZE"))?,
                num_threads.ok_or_else(|| format!("PASS {index} missing NUM_THREADS"))?,
            ),
        };

        result.push(EffectPassDesc {
            index,
            inputs,
            outputs,
            num_threads,
            block_size,
            style,
            desc: pass_desc.unwrap_or_else(|| format!("Pass {index}")),
            source: non_directive_source(&block.text),
        });
    }

    Ok(result)
}

fn resolve_texture_refs(
    value: &str,
    texture_indices: &HashMap<&str, usize>,
) -> Result<Vec<usize>, String> {
    split_csv(value)
        .into_iter()
        .map(|name| {
            texture_indices
                .get(name.as_str())
                .copied()
                .ok_or_else(|| format!("unknown texture `{name}`"))
        })
        .collect()
}

fn ensure_unique_names(desc: &EffectDesc) -> Result<(), String> {
    let mut names = HashSet::new();
    for name in desc
        .params
        .iter()
        .map(|p| p.name.as_str())
        .chain(desc.textures.iter().map(|t| t.name.as_str()))
        .chain(desc.samplers.iter().map(|s| s.name.as_str()))
    {
        if !names.insert(name) {
            return Err(format!("duplicate identifier `{name}`"));
        }
    }
    Ok(())
}

fn first_code_line(block: &str) -> Option<&str> {
    block
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty() && !line.starts_with(META) && !line.starts_with("#include"))
}

fn parse_named_declaration(line: &str, ty: &str) -> Result<String, String> {
    let line = line.trim_end_matches(';').trim();
    let mut parts = line.split_whitespace();
    let actual_ty = parts
        .next()
        .ok_or_else(|| format!("expected `{ty}` declaration"))?;
    if actual_ty != ty {
        return Err(format!("expected `{ty}` declaration, found `{actual_ty}`"));
    }
    let name = parts
        .next()
        .ok_or_else(|| format!("`{ty}` declaration missing name"))?;
    if parts.next().is_some() {
        return Err(format!("unsupported declaration `{line}`"));
    }
    Ok(name.to_string())
}

fn parse_num<T>(value: &str, label: &str) -> Result<T, String>
where
    T: FromStr,
    T::Err: fmt::Display,
{
    value
        .trim()
        .parse::<T>()
        .map_err(|err| format!("invalid {label} `{value}`: {err}"))
}

fn parse_u32_pair(value: &str, label: &str) -> Result<[u32; 2], String> {
    let values = split_csv(value);
    if values.is_empty() || values.len() > 2 {
        return Err(format!("{label} expects one or two integers"));
    }
    let first = parse_num::<u32>(&values[0], label)?;
    let second = if values.len() == 2 {
        parse_num::<u32>(&values[1], label)?
    } else {
        first
    };
    if first == 0 || second == 0 {
        return Err(format!("{label} values must be greater than zero"));
    }
    Ok([first, second])
}

fn parse_u32_triple(value: &str, label: &str) -> Result<[u32; 3], String> {
    let values = split_csv(value);
    if values.is_empty() || values.len() > 3 {
        return Err(format!("{label} expects one to three integers"));
    }
    let mut result = [1, 1, 1];
    for (idx, value) in values.iter().enumerate() {
        result[idx] = parse_num::<u32>(value, label)?;
    }
    Ok(result)
}

fn split_csv(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .map(ToOwned::to_owned)
        .collect()
}

fn compact_expr(value: &str) -> String {
    value.chars().filter(|ch| !ch.is_whitespace()).collect()
}

fn remove_comments(source: &str) -> Result<String, String> {
    let mut result = String::with_capacity(source.len());
    let mut chars = source.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch != '/' {
            result.push(ch);
            continue;
        }

        match chars.peek().copied() {
            Some('/') => {
                chars.next();
                if chars.peek() == Some(&'!') {
                    result.push('/');
                    result.push('/');
                    continue;
                }
                for next in chars.by_ref() {
                    if next == '\n' {
                        result.push('\n');
                        break;
                    }
                }
            }
            Some('*') => {
                chars.next();
                let mut prev = '\0';
                let mut closed = false;
                for next in chars.by_ref() {
                    if prev == '*' && next == '/' {
                        closed = true;
                        break;
                    }
                    if next == '\n' {
                        result.push('\n');
                    }
                    prev = next;
                }
                if !closed {
                    return Err("unclosed block comment".to_string());
                }
            }
            _ => result.push(ch),
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn effects_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../Magpie/src/Effects")
    }

    #[test]
    fn parses_bicubic_parameters_and_ps_pass() {
        let library = EffectLibrary::new(effects_dir());
        let desc = library.load("Bicubic").expect("Bicubic should parse");
        assert_eq!(desc.params.len(), 2);
        assert_eq!(desc.samplers.len(), 1);
        assert_eq!(desc.passes.len(), 1);
        assert_eq!(desc.passes[0].style, EffectPassStyle::Pixel);
        assert_eq!(desc.passes[0].block_size, [16, 16]);
        assert_eq!(desc.passes[0].num_threads, [64, 1, 1]);
        assert_eq!(desc.passes[0].outputs, vec![1]);
    }

    #[test]
    fn parses_multi_output_compute_passes() {
        let library = EffectLibrary::new(effects_dir());
        let desc = library
            .load("CuNNy2/CuNNy-3x12-NVL")
            .expect("CuNNy should parse");
        assert!(desc.flags.use_mul_add);
        assert!(desc.flags.support_fp16);
        assert!(desc.passes.iter().any(|pass| pass.outputs.len() > 1));
    }

    #[test]
    fn calculates_explicit_output_size() {
        let library = EffectLibrary::new(effects_dir());
        let desc = library.load("xBRZ/xBRZ_3x").expect("xBRZ should parse");
        let size = calc_output_size(
            &desc,
            &EffectOption::new("xBRZ/xBRZ_3x"),
            EffectGraphSize::new(320, 200),
            EffectGraphSize::new(1920, 1080),
        )
        .expect("size expression should evaluate");
        assert_eq!(size, EffectGraphSize::new(960, 600));
    }

    #[test]
    fn calculates_texture_sizes() {
        let desc = parse_effect_source(
            "TextureSizes",
            r#"
//!MAGPIE EFFECT
//!VERSION 4
//!TEXTURE
Texture2D WORK;
//!WIDTH INPUT_WIDTH / 2
//!HEIGHT OUTPUT_HEIGHT + 1
//!FORMAT R16_FLOAT
//!PASS 1
//!IN INPUT
//!OUT WORK
//!BLOCK_SIZE 8
//!NUM_THREADS 8
void Pass1(uint2 pos, uint2 tid) {}
//!PASS 2
//!IN WORK
//!OUT OUTPUT
//!BLOCK_SIZE 8
//!NUM_THREADS 8
void Pass2(uint2 pos, uint2 tid) {}
"#,
        )
        .expect("effect should parse");

        let sizes = calc_texture_sizes(
            &desc,
            EffectGraphSize::new(320, 180),
            EffectGraphSize::new(640, 360),
        )
        .expect("texture sizes should calculate");

        assert_eq!(sizes[0], Some(EffectGraphSize::new(320, 180)));
        assert_eq!(sizes[1], Some(EffectGraphSize::new(640, 360)));
        assert_eq!(sizes[2], Some(EffectGraphSize::new(160, 361)));
    }

    #[test]
    fn source_textures_do_not_report_graph_size() {
        let desc = parse_effect_source(
            "SourceTexture",
            r#"
//!MAGPIE EFFECT
//!VERSION 4
//!TEXTURE
Texture2D LUT;
//!SOURCE lut.png
//!PASS 1
//!IN INPUT, LUT
//!OUT OUTPUT
//!BLOCK_SIZE 8
//!NUM_THREADS 8
void Pass1(uint2 pos, uint2 tid) {}
"#,
        )
        .expect("effect should parse");

        let sizes = calc_texture_sizes(
            &desc,
            EffectGraphSize::new(320, 180),
            EffectGraphSize::new(640, 360),
        )
        .expect("texture sizes should calculate");

        assert_eq!(sizes[0], Some(EffectGraphSize::new(320, 180)));
        assert_eq!(sizes[1], Some(EffectGraphSize::new(640, 360)));
        assert_eq!(sizes[2], None);
    }
}
