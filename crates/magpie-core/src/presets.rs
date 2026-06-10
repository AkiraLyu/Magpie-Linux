use crate::{EffectOption, ScalingMode, ScalingType};

pub fn default_scaling_modes() -> Vec<ScalingMode> {
    vec![
        ScalingMode {
            name: "Lanczos".to_string(),
            effects: vec![EffectOption {
                name: "Lanczos".to_string(),
                scaling_type: ScalingType::Fit,
                ..EffectOption::new("Lanczos")
            }],
        },
        ScalingMode {
            name: "FSR".to_string(),
            effects: vec![
                EffectOption {
                    name: "FSR/FSR_EASU".to_string(),
                    scaling_type: ScalingType::Fit,
                    ..EffectOption::new("FSR/FSR_EASU")
                },
                EffectOption {
                    name: "FSR/FSR_RCAS".to_string(),
                    parameters: [("sharpness".to_string(), 0.87)].into_iter().collect(),
                    ..EffectOption::new("FSR/FSR_RCAS")
                },
            ],
        },
        ScalingMode {
            name: "FSRCNNX".to_string(),
            effects: vec![EffectOption::new("FSRCNNX/FSRCNNX")],
        },
        ScalingMode {
            name: "CuNNy".to_string(),
            effects: vec![EffectOption::new("CuNNy2/CuNNy-4x12-NVL")],
        },
        ScalingMode {
            name: "Anime4K".to_string(),
            effects: vec![EffectOption::new("Anime4K/Anime4K_Upscale_Denoise_L")],
        },
        ScalingMode {
            name: "CRT-Geom".to_string(),
            effects: vec![EffectOption {
                name: "CRT/CRT_Geom".to_string(),
                scaling_type: ScalingType::Fit,
                parameters: [
                    ("curvature".to_string(), 0.0),
                    ("cornerSize".to_string(), 0.001),
                    ("CRTGamma".to_string(), 1.5),
                    ("monitorGamma".to_string(), 2.2),
                    ("interlace".to_string(), 0.0),
                ]
                .into_iter()
                .collect(),
                ..EffectOption::new("CRT/CRT_Geom")
            }],
        },
        ScalingMode {
            name: "Integer Scale 2x".to_string(),
            effects: vec![EffectOption {
                name: "Nearest".to_string(),
                scaling_type: ScalingType::Normal,
                scale: (2.0, 2.0),
                ..EffectOption::new("Nearest")
            }],
        },
    ]
}
