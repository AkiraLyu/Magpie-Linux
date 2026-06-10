use magpie_core::{
    EffectDesc, EffectError, EffectGraphSize, EffectLibrary, EffectOption, EffectPassDesc,
    EffectPassStyle, EffectTextureFormat, ScalingType, calc_output_size,
};
use std::{
    fs, io,
    path::{Path, PathBuf},
    process::Command,
};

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
            let output_size = calc_output_size(&desc, option, current_size, target_size)?;
            nodes.push(EffectNode {
                option: option.clone(),
                desc,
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
            let output_size = calc_output_size(&desc, &option, current_size, target_size)?;
            nodes.push(EffectNode {
                option,
                desc,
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

pub fn shader_source_from_spirv(bytes: &[u8]) -> wgpu::ShaderSource<'_> {
    wgpu::util::make_spirv(bytes)
}

#[derive(Debug, Clone)]
pub struct DxcCompiler {
    executable: PathBuf,
}

impl Default for DxcCompiler {
    fn default() -> Self {
        Self {
            executable: PathBuf::from("dxc"),
        }
    }
}

impl DxcCompiler {
    pub fn new(executable: impl Into<PathBuf>) -> Self {
        Self {
            executable: executable.into(),
        }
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

    pub fn compile_pass(&self, source: &GeneratedPassSource) -> Result<Vec<u8>, RenderError> {
        let dir = tempfile::tempdir().map_err(RenderError::Dxc)?;
        let source_path = dir.path().join(format!(
            "{}_pass_{}.hlsl",
            sanitize_file_name(&source.effect_name),
            source.pass_index
        ));
        let output_path = source_path.with_extension("spv");
        fs::write(&source_path, &source.source).map_err(RenderError::Dxc)?;

        let output = Command::new(&self.executable)
            .arg("-T")
            .arg("cs_6_0")
            .arg("-E")
            .arg("__M")
            .arg("-spirv")
            .arg("-fspv-target-env=vulkan1.1")
            .arg("-Fo")
            .arg(&output_path)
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
    result.push_str(&pass.source);
    result.push_str("\n\n");
    append_entrypoint(&mut result, desc, pass)?;
    Ok(result)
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
                "[numthreads(64, 1, 1)]\nvoid __M(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID) {{\n\tuint2 gxy = (gid.xy << 4u) + Rmp8x8(tid.x);\n\tif (gxy.x >= {size}.x || gxy.y >= {size}.y) {{ return; }}\n\tfloat2 pos = (gxy + 0.5f) * {pt};\n\t{output}[gxy] = Pass{pass}(pos);\n}}\n",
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

#[allow(dead_code)]
fn _format_name(format: EffectTextureFormat) -> &'static str {
    format.magpie_name()
}

#[allow(dead_code)]
fn _path_exists(path: &Path) -> bool {
    path.exists()
}
