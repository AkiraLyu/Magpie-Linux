**Linux Magpie 重写方案**

**Summary**
- 首版做纯 Wayland/portal 实现：捕获-only 路径使用 XDG ScreenCast portal 让用户选择窗口；需要输入转发时使用 XDG RemoteDesktop session 并附加 ScreenCast source。GStreamer/PipeWire 拉取帧，wgpu 渲染和执行超分 effect 链。
- 保留 Windows 版的核心模型：`FrameSource -> EffectGraph -> Presenter -> InputMapper`。原版依据见 [Magpie.Core](/home/akira/Projects/magpie-linux/Magpie/src/Magpie.Core/Renderer.cpp) 和 [EffectDesc](/home/akira/Projects/magpie-linux/Magpie/src/Magpie.Core/include/EffectDesc.h)。
- GUI 暂缓，先实现 CLI：选择窗口、选择预设/自定义 effect 链、打开缩放窗口、在缩放窗口中转发输入。

**Key Changes**
- Rust workspace：
  - `magpie-core`：配置、profile、effect 元数据、尺寸表达式、帧时钟、错误类型。
  - `magpie-portal`：ScreenCast-only 捕获会话、RemoteDesktop+ScreenCast 输入会话、restore token、PipeWire stream 解析。
  - `magpie-capture`：GStreamer `pipewiresrc` 接 portal 返回的 PipeWire fd/stream，优先 DMABuf，失败回退 CPU upload。
  - `magpie-render`：wgpu device/surface、texture import/upload、effect graph、presenter、截图/性能统计。
  - `magpie-cli`：`magpie scale --preset Lanczos|FSR|...`、`--effect`、`--scale`、`--crop`、`--fps-limit`。
- Capture/input：
  - 捕获-only 或 `--no-input` 模式使用 `ScreenCast.CreateSession -> SelectSources -> Start`；这是 KDE/GNOME 下正式的窗口选择路径，必须能弹出窗口/屏幕选择 UI 并返回 `WINDOW` source。
  - 需要输入转发时使用 RemoteDesktop session 请求 `KEYBOARD|POINTER`，再通过 `ScreenCast.SelectSources` 为该 session 附加窗口源；RemoteDesktop session 只用于授权输入与坐标回写。
  - ScreenCast 支持 `WINDOW` source，cursor 默认 `Hidden` 或 `Metadata`，由程序自己绘制光标。
  - Portal 返回 PipeWire stream 后，用 `pipewire-serial` 优先定位流；GStreamer 使用 `pipewiresrc fd=... target-object=... ! video/x-raw` 接入。
  - 输入转发只走 RemoteDesktop portal/libei：把缩放窗口坐标反算到捕获流逻辑坐标，再发送 pointer motion/button/keyboard。Wayland 下不实现任意窗口移动、置顶、全局隐藏光标或强制聚焦。
- Rendering/effects：
  - 移植 Windows 版 MagpieFX 解析器：读取 `//!MAGPIE EFFECT`、`PARAMETER`、`TEXTURE`、`SAMPLER`、`PASS`，生成统一 effect graph。
  - 首选 HLSL -> SPIR-V 路线：复用 [Effects](/home/akira/Projects/magpie-linux/Magpie/src/Effects) 下 HLSL，使用 DXC 编译到 SPIR-V，wgpu 启用 `spirv` shader source；无法通过的 effect 单独登记为 WGSL/manual port backlog。
  - 支持原版默认预设：Lanczos、FSR(EASU+RCAS)、FSRCNNX、CuNNy、Anime4K、CRT-Geom、Integer 2x，定义来自 [AppSettings.cpp](/home/akira/Projects/magpie-linux/Magpie/src/Magpie/AppSettings.cpp:1182)。
  - 保留原版自动追加 Bicubic 行为：effect 输出尺寸和 presenter 目标不一致时追加 Bicubic 适配。
- Public config/API：
  - `ScalingMode { name, effects: Vec<EffectOption> }`
  - `EffectOption { name, parameters, scaling_type: Normal|Fit|Absolute|Fill, scale }`
  - `CaptureOptions { cursor_mode, restore_token, fps_limit, crop }`
  - `InputMode { PortalRemoteDesktop, Disabled }`
  - CLI 配置保存到 `$XDG_CONFIG_HOME/magpie-linux/config.toml`，effect 资源默认从仓库/安装目录 `effects/` 读取。

**Test Plan**
- Unit：MagpieFX parser 覆盖参数、纹理格式、source texture、PS-style pass、多输出 pass、非法元数据。
- Shader：批量编译所有 `src/Effects/**/*.hlsl` 到 SPIR-V，生成兼容性清单；至少验证默认 7 个预设可运行。
- Capture：GNOME/KDE 下选择窗口，确认 PipeWire stream 尺寸、帧率、cursor metadata/hidden 模式。
- Render：固定测试图跑 Nearest/Lanczos/FSR/Bicubic，对比 golden image；验证 resize 后 effect graph 重建和自动 Bicubic。
- Input：缩放窗口内点击、拖动、滚轮、键盘输入映射到授权 session；确认无输入权限时只显示画面并给出清晰错误。
- Performance：1080p->1440p 和 720p->4K 场景测 CPU copy vs DMABuf 路径、帧延迟、丢帧。

**Assumptions**
- 目标限定为纯 Wayland/portal；不做 X11 特权回退。
- portal 能力边界按官方文档处理：ScreenCast 可选窗口源和 cursor mode，并返回 PipeWire stream；RemoteDesktop 提供键鼠控制；InputCapture 不能立即主动捕获输入，所以不作为首版主路径。捕获-only 不应走 RemoteDesktop session，以避免后端绕过 ScreenCast 的用户选择 UI。
- wgpu 当前 Rust API 可接收 WGSL/SPIR-V/GLSL shader source，SPIR-V 需启用 `spirv` feature；Vulkan HLSL 路线以 DXC 输出 SPIR-V 为基础。
- DMABuf 是性能目标，不是功能硬依赖；GStreamer 官方说明 DMABuf 适合跨设备共享但 CPU map 可能昂贵，因此必须有 CPU upload fallback。
- 参考来源：[XDG ScreenCast](https://flatpak.github.io/xdg-desktop-portal/docs/doc-org.freedesktop.portal.ScreenCast.html)、[XDG RemoteDesktop](https://flatpak.github.io/xdg-desktop-portal/docs/doc-org.freedesktop.portal.RemoteDesktop.html)、[XDG InputCapture](https://flatpak.github.io/xdg-desktop-portal/docs/doc-org.freedesktop.portal.InputCapture.html)、[GStreamer DMABuf](https://gstreamer.freedesktop.org/documentation/additional/design/dmabuf.html)、[wgpu ShaderSource](https://docs.rs/wgpu/latest/wgpu/enum.ShaderSource.html)、[Vulkan HLSL](https://docs.vulkan.org/guide/latest/hlsl.html)。
