# Live Tracker

一个原生 Android 实时视觉工程：CameraX 后置主摄 1× 预览、Material Design 3 界面、OpenCV 单目标跟踪、Gemma 3n 本地识别，以及由用户主动触发的可配置云端视觉问答。

当前版本：**2.3.0（versionCode 27）**。

## 设计结论

- **1× 是光学/变焦语义，不是像素尺寸。** 工程选择 `CameraSelector.DEFAULT_BACK_CAMERA`，绑定后调用 `cameraControl.setZoomRatio(1f)`。
- `PreviewView.ScaleType.FILL_CENTER` 按相机流宽高比等比缩放并中心裁切填满预览区域；没有把预览写死为某个像素宽高。
- 预览与 `ImageAnalysis` 放在同一个 `UseCaseGroup`/`ViewPort`，框选坐标和分析帧保持 WYSIWYG。
- 跟踪、首次 Gemma 识别和 Sherpa-ONNX 流式语音转文字均在设备本地执行；只有用户正常松手后，最终文字和框选时保存的图片才会发送到用户填写的 API 地址。原始音频不保存、不上传。
- 用户框选后，应用立即冻结当时的完整预览帧，在目标外绘制青色定位框，并把该帧送入本地 `gemma-3n-E2B-it-int4.task`；选区裁图只用于稳定计算主体颜色。
- 用户刚完成框选时，应用会记录当时视觉上右侧边对应的角点索引。后续即使手机旋转 90°，信息卡仍追随这一条“初始右边”，而不会重新选择当前屏幕最右侧的其他边。
- 信息卡左边中点始终与初始右边中点重合；通过选择背离四边形中心的外法线确定卡片展开方向，因此旋转后仍位于目标框外侧。
- 识别引擎在独立进程中复用，模型上下文上限为 384 tokens，视觉输入最长边为 512 px、软件 `ARGB_8888`，与已验证项目的 Gemma 3n 图像链路一致，修复过小上下文导致的 `Failed to add image`。
- 本地 Gemma 3n 识别仅保留 **GPU 模式**；CPU 模式及 GPU 失败后的 CPU 回退路径已删除。
- MediaPipe/JNI 推理已迁移到独立的 `:recognition` 应用进程；即使模型或原生驱动终止识别进程，CameraX 主界面与跟踪进程仍保持运行，并显示本地颜色回退结果。
- 已移除实时截图和 blur；信息条改为 Material Design 3 半透明 Surface、轻量渐变、描边和 elevation，不再产生持续位图分配。
- 信息卡内容层现在强制填满卡片宽度，修复识别结果右侧出现未覆盖底色条带的问题。
- 信息卡位于相机画面之上、跟踪框 Canvas 之下；布局可以越过预览边缘，但最外层圆角裁切保证圆角矩形外不会显示任何信息卡像素。
- 独立识别进程会先实际创建 GPU MediaPipe/Gemma 引擎；只有收到加载完成结果后“启动预览”按钮才可点击。
- 顶部“设置”进入独立设置页；信息卡不透明度通过 Slider 在 30%–100% 之间以 5% 步进调整，实时预览并立即持久化。
- 设置页的实时预览紧跟在信息卡透明度控件下方；信息卡改为单一离屏 Box 图层统一合成半透明底色，避免透明 Surface 与内容层叠加产生中央异色色块。
- 目标信息卡采用从跟踪框连接边展开的非线性淡入缩放；本地名称、语音输入预览和 AI 回答分别使用短时状态过渡，不改变原有触摸和跟踪层级。
- 主界面与设置页之间使用淡入淡出和水平滑动过渡，返回时采用反向动画。
- 设置页支持填写 OpenAI Chat Completions 兼容的服务器地址、API 基础地址或完整请求地址；请求时自动补全 `chat/completions`。模型名称和 API 密钥由用户填写，密钥使用 Android Keystore 的 AES-GCM 密钥加密保存。
- 本地识别完成后，信息卡显示“长按询问 AI”：长按后以 16 kHz 单声道 PCM 实时送入本地 Sherpa-ONNX，中英混合文字会边说边显示；正常松手只发送最终文字和框选图片，上滑 80 dp 后松手会丢弃整次识别且不发送请求。
- 信息卡交互层位于框选手势层之上，跟踪轮廓使用独立的无触摸绘制层，修复全屏 Canvas 抢占事件导致“长按询问 AI”无响应。
- 每次长按都会直接读取系统当前的麦克风授权状态，并使用 Activity 上下文创建语音识别器，修复从系统设置返回后权限状态未刷新而反复提示无权限。
- 语音链路不依赖厂商 `SpeechRecognizer` 或在线转写服务，采用 `AudioRecord` + Sherpa-ONNX `OnlineRecognizer` + 流式 Zipformer；端点重置前会提交当前句子，连续多句话不会只留下最后一句。
- 语音模型由 `LiveTrackerViewModel` 持有并在后台只加载一次；录音和解码在协程后台线程执行，信息卡以 125 ms 节流刷新。页面进入后台、触摸取消或 ViewModel 销毁都会停止录音并释放对应 native stream。
- 信息卡已移除固定的 `Gemma 3n · 本地识别` 说明行，为 AI 回答和语音按钮保留空间。
- 云端 AI 系统提示词要求回答不超过 27 个字；客户端还会按 Unicode code point 截断最终结果，确保兼容服务忽略提示词时也不会超长。
- 设置页可开启“仅使用云端模型”。此模式会跳过 Gemma 3n 的 GPU 加载，启动预览只要求云端 API 配置完整；框选后将裁切图片直接交给云端视觉模型识别，主体颜色仍由轻量本地像素统计生成，不调用本地大模型。
- 每次开始长按语音键时都会按照当前跟踪框重新截取当时的预览帧；松手完成转写后上传的是这张按键时快照，而不是最初框选时的旧图片。
- 设置页底部显示署名 `made by liu21`。
- 停止预览时会丢弃正在收尾的旧 `ImageAnalysis` 帧，避免旧跟踪状态覆盖 `STOPPED` 而需要点击两次。
- 如果 Gemma 无法确定名称，名称显示“未知”；主体颜色仍由本地 HSV 颜色统计提供可靠回退。
- 输出是四边形而不是永远水平的矩形，因此能直接表达旋转。手机顺时针滚转时，画面内特征通常逆时针运动，估计出的框也会自然逆向补偿。
- 运动目标采用双跟踪器：LK/RANSAC 保留旋转角，OpenCV TrackerMIL 在线学习目标外观并修正位移；狗行走、转身或改变姿态时不再只依赖最初的一组角点。

## 架构

```mermaid
flowchart LR
    UI["Compose Material 3 UI"] --> PV["CameraX PreviewView\nFILL_CENTER"]
    UI -->|"拖框 RectF"| CS["CameraSession"]
    UI -->|"框选时完整帧 + 青色定位框"| G["独立进程 Gemma 3n 多模态识别"]
    G --> INFO["名称 + 主体颜色信息卡"]
    INFO -->|"长按"| ASR["AudioRecord + Sherpa-ONNX\n本地流式中英转写"]
    ASR -->|"正常松手：最终文字 + 图片"| CLOUD["用户配置的多模态 API"]
    CLOUD -->|"一句中文回答"| INFO
    CS --> IA["ImageAnalysis\nKEEP_ONLY_LATEST"]
    IA --> Y["Y 平面灰度 Mat"]
    Y --> LK["Pyramidal LK 光流"]
    Y --> MIL["TrackerMIL 在线外观跟踪\n最长边 640 px"]
    LK --> FB["Forward/backward 误差过滤"]
    FB --> R["RANSAC estimateAffinePartial2D"]
    R --> F["旋转估计 + MIL 位移/尺度融合"]
    MIL --> F
    F --> Q["旋转/缩放四边形"]
    Q -->|"CameraX crop + rotation Matrix"| UI
```

### 关键文件

| 文件 | 作用 |
|---|---|
| `app/src/main/java/com/example/mousetracker/MainActivity.kt` | Material 3 主页面/设置页、偏好持久化、PreviewView、触摸框选和四边形绘制 |
| `app/src/main/java/com/example/mousetracker/camera/CameraSession.kt` | CameraX 生命周期、1×、共享 ViewPort、Y 平面转换和坐标映射 |
| `app/src/main/java/com/example/mousetracker/tracking/HybridSingleObjectTracker.kt` | LK/RANSAC 旋转跟踪、TrackerMIL 运动跟踪、周期特征重采样和短时恢复 |
| `app/src/main/java/com/example/mousetracker/recognition/LocalObjectRecognizer.kt` | 主进程 GPU 识别代理、跨进程结果接收、名称清洗与主体颜色回退 |
| `app/src/main/java/com/example/mousetracker/recognition/LocalRecognitionService.kt` | 独立 `:recognition` 进程中的持久 MediaPipe/Gemma 引擎及原生崩溃隔离 |
| `app/src/main/java/com/example/mousetracker/ai/AiVisionClient.kt` | OpenAI Chat Completions 兼容的图文请求、JPEG 缩放编码和响应解析 |
| `app/src/main/java/com/example/mousetracker/ai/ApiCredentialStore.kt` | Android Keystore AES-GCM API 密钥加密存储 |
| `app/src/main/java/com/example/mousetracker/LiveTrackerViewModel.kt` | 语音手势状态、互斥释放、上滑取消和最终文字回调 |
| `app/src/main/java/com/example/mousetracker/speech/AudioRecorder.kt` | 16 kHz/单声道/PCM16 `AudioRecord` 与可复用采样缓冲区 |
| `app/src/main/java/com/example/mousetracker/speech/SherpaStreamingRecognizer.kt` | `OnlineRecognizer` 流式解码、端点提交、节流 StateFlow 和资源释放 |
| `app/src/main/java/com/example/mousetracker/speech/SpeechModelManager.kt` | 中英 Zipformer 模型路径校验和 Sherpa 配置 |
| `app/src/main/java/com/example/mousetracker/ui/Theme.kt` | Material 3 动态色主题 |

## 跟踪流程

1. 用户在 `PreviewView` 上拖出矩形。
2. 下一帧用 CameraX 的 `cropRect + rotationDegrees` 矩阵，把 View 坐标逆变换到 `ImageProxy` 原始缓冲区坐标。
3. `goodFeaturesToTrack` 在目标区域提取最多 180 个角点。
4. 后续帧通过金字塔 Lucas–Kanade 光流跟踪角点。
5. 再从当前帧反向跟踪到上一帧；前后误差大于 1.8 px 的匹配会被剔除。
6. 对剩余点使用 RANSAC `estimateAffinePartial2D`，同时估计平移、旋转和统一缩放。
7. 同时在最长边 640 px 的灰度帧上运行 TrackerMIL，在线更新目标外观和轴对齐运动框。
8. 将 MIL 中心位移和小幅尺度变化保守融合进 LK 四边形，保留光流估计出的旋转角。
9. 每 8 帧在当前四边形内重新提取角点，以适应动物毛发、四肢和身体姿态变化。
10. LK 暂时少于 8 个可靠点时，用 MIL 运动框桥接并立即重采样；两条链路都失效才判定丢失。

该方案同时覆盖相机平移/滚转和目标自身运动。LK/RANSAC 提供旋转四边形，MIL 提供对非刚性外观变化更宽容的在线运动约束。工程默认锁定竖屏，使 UI/Viewport 不因系统方向切换而重建，但物理滚转仍由视觉变换跟踪。

## 依赖

工程使用 Maven Central/Google Maven 中的稳定、已构建验证版本：

```kotlin
implementation(platform("androidx.compose:compose-bom:2024.12.01"))
implementation("androidx.activity:activity-compose:1.10.1")

implementation("androidx.camera:camera-core:1.4.1")
implementation("androidx.camera:camera-camera2:1.4.1")
implementation("androidx.camera:camera-lifecycle:1.4.1")
implementation("androidx.camera:camera-view:1.4.1")

implementation("org.opencv:opencv:4.12.0")
implementation("com.google.mediapipe:tasks-genai:0.10.35")
implementation("com.google.mediapipe:tasks-core:0.10.35") // MPImage / BitmapImageBuilder

implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")
implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.8.7")
implementation("com.squareup.okhttp3:okhttp:4.12.0")
implementation(files("libs/sherpa-onnx-1.13.4.aar"))
```

OpenCV AAR 已包含 Java API 和各 ABI 的原生库，不需要单独安装 OpenCV Manager，也不需要 NDK。

Sherpa-ONNX 使用官方 GitHub Release 的 `sherpa-onnx-1.13.4.aar`，本地 SHA-256 为 `03f9c4df965f21c71269365a7951a7f23b5696fddd093fa318c80d65550ab780`。流式语音模型为官方 `sherpa-onnx-streaming-zipformer-small-bilingual-zh-en-2023-02-16-mobile` 包中的 INT8 encoder/joiner 组合，运行时文件位于：

```text
app/src/main/assets/sherpa-onnx-streaming-zipformer-small-bilingual-zh-en-2023-02-16/
├── encoder-epoch-99-avg-1.int8.onnx
├── decoder-epoch-99-avg-1.onnx
├── joiner-epoch-99-avg-1.int8.onnx
└── tokens.txt
```

## 导入 Gemma 3n 模型

模型体积很大，因此不会打包进 APK。停止相机后的 Ready 界面提供“导入 Gemma 3n 模型”按钮：

1. 点击导入按钮。
2. 在系统文件选择器中选择已有的 `gemma-3n-E2B-it-int4.task`。
3. 等待模型复制完成；导入期间不要关闭应用。
4. 模型被保存到应用专属外部目录的 `models/gemma-3n-E2B-it-int4.task`，识别不需要网络。

也可以在 Debug 调试时通过 ADB 放入同一应用专属目录。首次图像识别会初始化模型，耗时明显高于后续识别；建议使用高端真机并预留充足内存和数 GB 空间。

## 配置和使用云端 AI

1. 打开“设置”，填写服务器地址、`/v1` API 基础地址或完整的 `/v1/chat/completions` 地址；应用会自动补全 Chat Completions 路径。
2. 填写该服务中支持图片输入的模型名称和 API 密钥。
3. 启动预览并框选目标，等待 Gemma 本地识别完成。
4. 长按信息卡中的“询问 AI”开始本地实时转写；上滑 80 dp 后松手会放弃，滑回阈值内可恢复发送，正常松手会发送最终文字。
5. API 成功返回后，对象名称会替换成回答，例如“这是一个橙色的空格键”。

云端请求与 OliveChat 的已验证链路一致：使用 OkHttp 向 `chat/completions` 发送 `stream: true`，以 `text/event-stream` 接收并解析 SSE；最终本地转写文字以 `text` 发送，图片缩放到最长边 1024 px 并以 JPEG data URL 发送。遇到 404/405 时只会尝试一次标准 `/v1/chat/completions` 路由回退。因此所填模型只需支持文字和图像输入。应用不会保存/上传原始 PCM，不会自动发送连续相机帧，API 密钥也不会写入日志或明文偏好文件。AI 请求失败时会保留同一文字和图片，长按原按钮即可重试。

## 运行

### Android Studio

1. 用 Android Studio 打开工程根目录。
2. Gradle JDK 选择 **JDK 17 或更新版本**。
3. 安装 Android SDK Platform 35；连接带后置摄像头的真机。
4. Sync 后运行 `app`。
5. 在停止预览的 Ready 页面等待 GPU 模型加载完成。
6. 首次启动允许相机权限，点击“启动预览”。
7. 尽量紧贴鼠标外轮廓拖框，但让框中包含鼠标滚轮、Logo、边缘等纹理。
8. 使用“询问 AI”时允许麦克风权限；自定义 API 请求需要设备联网。

### 命令行

Windows：

```powershell
$env:ANDROID_HOME = "$env:LOCALAPPDATA\Android\Sdk"
.\gradlew.bat :app:assembleDebug
adb install -r .\app\build\outputs\apk\debug\app-debug.apk
```

macOS/Linux：

```bash
export ANDROID_HOME="$HOME/Library/Android/sdk" # Linux 按实际路径修改
./gradlew :app:assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

## 验收步骤

1. 静止手机框选鼠标，框应立即变为四边形跟踪框。
2. 水平/垂直平移手机，框应跟随鼠标在画面中的反向位移。
3. 绕镜头光轴缓慢滚转手机约 ±30°，框边应随画面反向旋转，而不是保持水平。
4. 缓慢靠近/远离，框应均匀放大/缩小。
5. 完全遮住目标或快速甩动导致丢失时，应显示“目标丢失”，然后可重新拖框。
6. 框选正在行走的狗或被手推动的物体；目标在画面内平移、转身时，框应继续跟随并周期更新特征。
7. 点击“停止预览”，CameraX 用例应解绑并停止分析。
8. 导入模型后重新启动预览并框选，信息卡左侧边应贴住并平行于框选瞬间的右侧边；手机旋转 90° 后仍应追随同一条边。
9. GPU 识别进程异常时，界面、预览和跟踪应继续运行并提示加载或识别失败，不再回退 CPU。
10. 退出并重启应用后进入“设置”，拖动不透明度选择条，预览和跟踪信息卡应同步变化且重启后保留。

## 版本规则

每次功能或界面更新都同时提升 `versionCode` 和 `versionName`；不要覆盖已有版本号发布。

## 开源许可

项目源代码采用 [Apache License 2.0](LICENSE) 开源，Copyright 2026 liu21。

`gemma-3n-E2B-it-int4.task` 模型文件不包含在仓库中。请自行获取模型，并遵守模型提供方适用的许可条款。

## 现实边界与增强方向

- MIL 能桥接短暂的角点不足，但纯色、强反光目标仍建议框入稳定边缘或纹理。
- 当前版本支持目标持续可见时的自身运动和非刚性姿态变化；完全遮挡后不做全画面自动重识别，避免把相似背景误认为目标。
- 若必须在长时间遮挡后自动找回，可增加“初始 ROI 的 ORB/AKAZE 描述子 + 全帧匹配 + RANSAC Homography”作为低频重检测器。
- 若目标经常发生强烈三维姿态变化，可替换为本地 Siamese 单目标网络；代价是模型体积、设备适配和推理延迟明显增加。

## 本工程的构建验证

在 Windows、JDK 23、Android SDK 35 环境执行：

```text
./gradlew :app:assembleDebug
BUILD SUCCESSFUL
```

生成物：`app/build/outputs/apk/debug/app-debug.apk`。
