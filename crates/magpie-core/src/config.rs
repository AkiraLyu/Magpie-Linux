use crate::{effect::ScalingMode, presets::default_scaling_modes};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum InputMode {
    PortalRemoteDesktop,
    Disabled,
}

impl Default for InputMode {
    fn default() -> Self {
        Self::PortalRemoteDesktop
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CursorMode {
    Hidden,
    Embedded,
    Metadata,
}

impl Default for CursorMode {
    fn default() -> Self {
        Self::Hidden
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CaptureSourcePolicy {
    WindowPreferred,
    WindowRequired,
}

impl Default for CaptureSourcePolicy {
    fn default() -> Self {
        Self::WindowPreferred
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CaptureOptions {
    #[serde(default)]
    pub cursor_mode: CursorMode,
    #[serde(default)]
    pub restore_token: Option<String>,
    #[serde(default)]
    pub fps_limit: Option<f32>,
    #[serde(default)]
    pub crop: Option<[u32; 4]>,
    #[serde(default = "default_prefer_dmabuf")]
    pub prefer_dmabuf: bool,
    #[serde(default)]
    pub source_policy: CaptureSourcePolicy,
}

impl Default for CaptureOptions {
    fn default() -> Self {
        Self {
            cursor_mode: CursorMode::Hidden,
            restore_token: None,
            fps_limit: None,
            crop: None,
            prefer_dmabuf: default_prefer_dmabuf(),
            source_policy: CaptureSourcePolicy::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    pub effects_dir: PathBuf,
    #[serde(default = "default_preset_name")]
    pub default_preset: String,
    #[serde(default = "default_scaling_modes")]
    pub scaling_modes: Vec<ScalingMode>,
    #[serde(default)]
    pub capture: CaptureOptions,
    #[serde(default)]
    pub input: InputMode,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            effects_dir: default_effects_dir(),
            default_preset: default_preset_name(),
            scaling_modes: default_scaling_modes(),
            capture: CaptureOptions::default(),
            input: InputMode::PortalRemoteDesktop,
        }
    }
}

impl Config {
    pub fn path() -> PathBuf {
        dirs_next::config_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("magpie-linux")
            .join("config.toml")
    }

    pub fn load_or_default(path: impl AsRef<Path>) -> Result<Self, ConfigError> {
        let path = path.as_ref();
        if !path.exists() {
            return Ok(Self::default());
        }
        let text = fs::read_to_string(path).map_err(ConfigError::Read)?;
        toml::from_str(&text).map_err(ConfigError::Parse)
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), ConfigError> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(ConfigError::Write)?;
        }
        let text = toml::to_string_pretty(self).map_err(ConfigError::Serialize)?;
        fs::write(path, text).map_err(ConfigError::Write)
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("failed to read config: {0}")]
    Read(std::io::Error),
    #[error("failed to parse config: {0}")]
    Parse(toml::de::Error),
    #[error("failed to serialize config: {0}")]
    Serialize(toml::ser::Error),
    #[error("failed to write config: {0}")]
    Write(std::io::Error),
}

fn default_preset_name() -> String {
    default_scaling_modes()
        .first()
        .map(|mode| mode.name.clone())
        .unwrap_or_else(|| "Lanczos".to_string())
}

fn default_effects_dir() -> PathBuf {
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let workspace_effects = cwd.join("Magpie/src/Effects");
    if workspace_effects.exists() {
        workspace_effects
    } else {
        PathBuf::from("/usr/share/magpie-linux/effects")
    }
}

fn default_prefer_dmabuf() -> bool {
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ScalingType;

    #[test]
    fn capture_options_prefer_dmabuf_by_default() {
        assert!(CaptureOptions::default().prefer_dmabuf);
    }

    #[test]
    fn capture_options_prefer_window_sources_by_default() {
        assert_eq!(
            CaptureOptions::default().source_policy,
            CaptureSourcePolicy::WindowPreferred
        );
    }

    #[test]
    fn config_includes_default_scaling_modes() {
        let config = Config::default();

        assert!(config.scaling_modes.iter().any(|mode| mode.name == "FSR"));
        assert!(
            config
                .scaling_modes
                .iter()
                .any(|mode| mode.name == config.default_preset)
        );
    }

    #[test]
    fn default_scaling_modes_match_windows_defaults() {
        let modes = default_scaling_modes();

        assert_eq!(
            modes
                .iter()
                .map(|mode| mode.name.as_str())
                .collect::<Vec<_>>(),
            vec![
                "Lanczos",
                "FSR",
                "FSRCNNX",
                "CuNNy",
                "Anime4K",
                "CRT-Geom",
                "Integer Scale 2x"
            ]
        );
        assert_eq!(modes[0].effects[0].name, "Lanczos");
        assert_eq!(modes[0].effects[0].scaling_type, ScalingType::Fit);
        assert_eq!(modes[1].effects[0].name, "FSR/FSR_EASU");
        assert_eq!(modes[1].effects[0].scaling_type, ScalingType::Fit);
        assert_eq!(modes[1].effects[1].name, "FSR/FSR_RCAS");
        assert_eq!(modes[1].effects[1].parameters.get("sharpness"), Some(&0.87));
        assert_eq!(modes[5].effects[0].name, "CRT/CRT_Geom");
        assert_eq!(
            modes[5].effects[0].parameters.get("cornerSize"),
            Some(&0.001)
        );
        assert_eq!(modes[6].effects[0].name, "Nearest");
        assert_eq!(modes[6].effects[0].scaling_type, ScalingType::Normal);
        assert_eq!(modes[6].effects[0].scale, (2.0, 2.0));
    }

    #[test]
    fn config_deserialization_defaults_scaling_modes() {
        let config: Config =
            toml::from_str("effects_dir = \"/tmp/effects\"\n").expect("config should parse");

        assert!(!config.scaling_modes.is_empty());
        assert!(
            config
                .scaling_modes
                .iter()
                .any(|mode| mode.name == "Lanczos")
        );
    }
}
