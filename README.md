# 杀鲸霸拳

没有人觉得bilibili的鱼灾过于烦人吗？我训练了三个模型分别可以识别评论内容和昵称和头像。这个项目提供了离线推理的 Rust 库和命令行工具，支持文本、用户名和头像识别。

## 下载与使用

[下载对应平台的 Release](https://github.com/wenxig/anti-deepseek/releases/latest)。
Windows x64、macOS 和 Linux（x64、arm64）包包含 CLI 和共享库。Android 提供 API 24+ 的 arm64-v8a、x86_64 共享库。iOS 提供真机 arm64 和模拟器 arm64、x86_64 的静态 XCFramework。
Release 同时提供浏览器 WASM 包 `anti-deepseek-wasm-web.tar.gz`，通过 `init()` 初始化后调用 `predict_text(text)` 和 `predict_username(name)`。两个函数返回 JSON 字符串，推理在浏览器本地执行。
还有模型权重。

桌面构建还包含 [B 站评论采集器 collect-bili](training/text/bili/README.md)，可独立运行，支持按分区筛选 UP 主、断点续抓和离线导出。

## 文档

- [默认文本模型与短评低误杀评测](docs/text-architectures.md#混合模型蒸馏与短评低误杀方案) · [独立 ONNX 输入变更](docs/project.md#文本阈值与独立导出)

- [批量采集视频角色评论](docs/video-collection.md)
- 命令行用法、输出字段、模型文件、集成和训练入口。[项目文档](docs/project.md)
- 各平台的原生库安装和 Dart FFI 示例。[Flutter 集成指南](docs/flutter-integration.md)
