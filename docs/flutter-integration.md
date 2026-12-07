# Flutter 集成指南

本指南以 Anti-DeepSeek `v0.1.0` 为例，适用于 Android、iOS、Windows、macOS 和 Linux。Dart 通过 FFI 调用原生库，推理在设备上离线执行。下载与应用架构对应的压缩包。仅使用文本或用户名分类时，原生库内已包含全部权重。使用图片分类时，还需准备约 85 MiB 的 `encoder.onnx`，图片分类器已内嵌。[Release](https://github.com/wenxig/anti-deepseek/releases/tag/v0.1.0) · [校验清单](https://github.com/wenxig/anti-deepseek/releases/download/v0.1.0/SHA256SUMS)

在 Flutter 项目根目录添加依赖。`path_provider` 用于下文的图片模型文件准备步骤。

```sh
flutter pub add ffi path_provider
```

## 安装原生库

### Android

将两个 Android 包里的同名库分别放入对应 ABI 目录。应用的 `minSdk` 至少为 24，发布构建的 ABI 过滤应与这里的目录匹配。

```text
android/app/src/main/jniLibs/arm64-v8a/libanti_deepseek.so
android/app/src/main/jniLibs/x86_64/libanti_deepseek.so
```

### iOS

将 `AntiDeepSeek.xcframework` 加入 `ios/Runner.xcworkspace` 中的 Runner target，确认它出现在 **Link Binary With Libraries**，嵌入方式选择 **Do Not Embed**。XCFramework 会按真机和模拟器选择静态库。Dart 通过 `DynamicLibrary.process()` 查找符号，纯 Dart 调用不需要 bridging header。[Dart DynamicLibrary.process](https://api.dart.dev/dart-ffi/DynamicLibrary/DynamicLibrary.process.html)

在 Runner 的 **Other Linker Flags**（`OTHER_LDFLAGS`）中保留 `$(inherited)`，并为各构建配置添加以下参数。`-u` 让链接器从静态归档拉入 Dart 运行时查找的符号，`-export_dynamic` 保留动态查找所需的全局符号。

```text
-Wl,-u,_ad_text -Wl,-u,_ad_username -Wl,-u,_ad_string_free
-Wl,-u,_ad_image_open -Wl,-u,_ad_image_predict -Wl,-u,_ad_image_close
-Wl,-export_dynamic
```

### Windows 和 Linux

Windows 将 `anti_deepseek.dll` 放在应用 `.exe` 同目录。Linux 将 `libanti_deepseek.so` 放在 Flutter bundle 的 `lib/` 下。可把文件放到 `windows/native/` 或 `linux/native/`，再在对应平台根目录的 `CMakeLists.txt` 安装规则末尾加入一条。Linux 在 arm64 构建时使用 arm64 库，在 x64 构建时使用 x64 库。

```cmake
# windows/CMakeLists.txt
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/native/anti_deepseek.dll"
  DESTINATION "${INSTALL_BUNDLE_LIB_DIR}" COMPONENT Runtime)
```

```cmake
# linux/CMakeLists.txt
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/native/libanti_deepseek.so"
  DESTINATION "${INSTALL_BUNDLE_LIB_DIR}" COMPONENT Runtime)
```

### macOS

将 `libanti_deepseek.dylib` 加入 Runner 的 **Copy Files** 构建阶段，目标选择 **Frameworks**，并启用 **Code Sign On Copy**。下面的加载代码从 `.app/Contents/Frameworks` 读取库。若应用同时发布 arm64 与 x86_64，可先用 `lipo` 合并两个 Release 库，再复制进 bundle。

```sh
lipo -create arm64/libanti_deepseek.dylib x86_64/libanti_deepseek.dylib \
  -output libanti_deepseek.dylib
```

## Dart FFI 封装

将以下示例放入 `lib/anti_deepseek.dart`。接口使用 UTF-8，Rust 返回的 JSON 字符串由 `ad_string_free` 释放。图片句柄由 `ad_image_close` 释放。[C 接口](../inference/shared/include/anti_deepseek.h)

```dart
import 'dart:convert';
import 'dart:ffi';
import 'dart:io';

import 'package:ffi/ffi.dart';

typedef _Predict = Pointer<Utf8> Function(Pointer<Utf8>);
typedef _ImageOpen = Pointer<Utf8> Function(
  Pointer<Utf8>, Pointer<Pointer<Void>>,
);
typedef _ImagePredict = Pointer<Utf8> Function(Pointer<Void>, Pointer<Utf8>);

class AntiDeepSeek {
  AntiDeepSeek() : _library = _open();

  final DynamicLibrary _library;

  late final _text = _library.lookupFunction<_Predict, _Predict>('ad_text');
  late final _name = _library.lookupFunction<_Predict, _Predict>('ad_username');
  late final _free = _library.lookupFunction<
    Void Function(Pointer<Utf8>), void Function(Pointer<Utf8>)
  >('ad_string_free');
  late final _openImage = _library.lookupFunction<_ImageOpen, _ImageOpen>(
    'ad_image_open',
  );
  late final _predictImage = _library.lookupFunction<_ImagePredict, _ImagePredict>(
    'ad_image_predict',
  );
  late final _closeImage = _library.lookupFunction<
    Void Function(Pointer<Void>), void Function(Pointer<Void>)
  >('ad_image_close');

  static DynamicLibrary _open() {
    if (Platform.isIOS) return DynamicLibrary.process();
    if (Platform.isAndroid) return DynamicLibrary.open('libanti_deepseek.so');

    final executable = File(Platform.resolvedExecutable).parent;
    if (Platform.isMacOS) {
      return DynamicLibrary.open(
        '${executable.parent.path}/Frameworks/libanti_deepseek.dylib',
      );
    }
    if (Platform.isWindows) {
      return DynamicLibrary.open('${executable.path}\\anti_deepseek.dll');
    }
    if (Platform.isLinux) {
      return DynamicLibrary.open('${executable.path}/lib/libanti_deepseek.so');
    }
    throw UnsupportedError('Unsupported platform: ${Platform.operatingSystem}');
  }

  Map<String, dynamic> text(String value) => _withString(value, _text);

  Map<String, dynamic> username(String value) => _withString(value, _name);

  List<Map<String, dynamic>> images(String encoderPath, List<String> paths) {
    final slot = calloc<Pointer<Void>>();
    try {
      _withString(encoderPath, (path) => _openImage(path, slot));
      final handle = slot.value;
      return [
        for (final path in paths)
          _withString(path, (value) => _predictImage(handle, value)),
      ];
    } finally {
      if (slot.value != nullptr) _closeImage(slot.value);
      calloc.free(slot);
    }
  }

  Map<String, dynamic> _withString(String value, _Predict call) {
    if (value.contains('\u0000')) throw ArgumentError('Unexpected NUL');
    final input = value.toNativeUtf8(allocator: calloc);
    try {
      final result = call(input);
      try {
        final json = jsonDecode(result.toDartString()) as Map<String, dynamic>;
        if (json['error'] case final String error) throw StateError(error);
        return json;
      } finally {
        _free(result);
      }
    } finally {
      calloc.free(input);
    }
  }
}
```

```dart
final detector = AntiDeepSeek();
final text = detector.text('首先，我建议你试试！');
final username = detector.username('旅途中的大肥鱼');
```

| 方法 | 主要字段 |
| --- | --- |
| `text` | `likeDeepSeek`、`score`、`threshold`。`score >= threshold` 表示符合目标风格。 |
| `username` | `username`、`label`。`label` 为 `avatar_match` 或 `control`。 |
| `images` | 每张图片返回 `containsCharacter`、`present`、`absent`。`present >= 0.5` 时判为包含目标角色。 |

## 准备图片模型并执行推理

将下载的编码器存为 `assets/models/encoder.onnx`，并声明 Flutter asset。v0.1.0 的附件名为 `encoder.onnx`，新版 Release 的附件名为 `image-clip-encoder.onnx`。[v0.1.0 编码器](https://github.com/wenxig/anti-deepseek/releases/download/v0.1.0/encoder.onnx) · [Flutter 资源文档](https://docs.flutter.dev/ui/assets/assets-and-images)

```yaml
flutter:
  assets:
    - assets/models/encoder.onnx
```

在主 isolate 准备本地路径，再把模型和图片的路径交给后台 isolate。应用内对准备步骤复用同一个 Future，避免同时写入。升级编码器时更新文件名里的版本。已有经过校验的本地 `encoder.onnx` 时，可以直接使用其路径。

```dart
import 'dart:io';
import 'dart:isolate';

import 'package:flutter/services.dart';
import 'package:path_provider/path_provider.dart';

import 'anti_deepseek.dart';

Future<String>? _encoderReady;

Future<String> prepareEncoder() => _encoderReady ??= _copyEncoder();

Future<String> _copyEncoder() async {
  try {
    final support = await getApplicationSupportDirectory();
    await support.create(recursive: true);
    final file = File('${support.path}/anti-deepseek-v0.1.0-encoder.onnx');
    if (!await file.exists() || await file.length() != 89117001) {
      final data = await rootBundle.load('assets/models/encoder.onnx');
      final temporary = File('${file.path}.partial');
      await temporary.writeAsBytes(
        data.buffer.asUint8List(data.offsetInBytes, data.lengthInBytes),
        flush: true,
      );
      await temporary.rename(file.path);
    }
    return file.path;
  } catch (_) {
    _encoderReady = null;
    rethrow;
  }
}

Future<List<Map<String, dynamic>>> predictImages(List<String> paths) async {
  final encoder = await prepareEncoder();
  return Isolate.run(() => AntiDeepSeek().images(encoder, paths));
}
```

`paths` 应为本地文件路径。Android 的 `content://` URI 可先通过选择器或内容提供方读出字节，再写入应用缓存目录。`images` 在一次批处理中复用同一个编码器句柄。需要持续处理图片时，可让长驻 worker isolate 持有句柄，退出时在同一 isolate 释放。[Dart Isolate.run](https://api.dart.dev/dart-isolate/Isolate/run.html)

## 验收与排错

- 在目标平台验证 Release 构建。文本示例应返回 `likeDeepSeek: true`，用户名示例应返回 `label: avatar_match`。
- `Failed to load dynamic library` 时检查目标架构、实际安装路径和 macOS 签名。Android 可解压 APK 检查 `lib/<ABI>/libanti_deepseek.so`。
- iOS 查找 `ad_text` 失败时检查 Runner 的静态库链接和各构建配置的 `OTHER_LDFLAGS`。
- 图片初始化失败时检查模型版本、本地文件权限和 SHA-256。图片识别前可先用发布包中的桌面 CLI 执行 `anti-deepseek image --encoder encoder.onnx example.jpg`。
