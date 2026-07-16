# Live Tracker

一个完全离线的原生 Android 示例工程：CameraX 后置主摄 1× 预览、Material Design 3 界面、手指拖框选择目标、OpenCV 单目标跟踪，以及 Gemma 3n 本地图像识别。

当前版本：**1.7.2（versionCode 14）**。

## 设计结论

- **1× 是光学/变焦语义，不是像素尺寸。** 工程选择 `CameraSelector.DEFAULT_BACK_CAMERA`，绑定后调用 `cameraControl.setZoomRatio(1f)`。
- `PreviewView.ScaleType.FILL_CENTER` 按相机流宽高比等比缩放并中心裁切填满预览区域；没有把预览写死为某个像素宽高。
- 预览与 `ImageAnalysis` 放在同一个 `UseCaseGroup`/`ViewPort`，框选坐标和分析帧保持 WYSIWYG。
- 跟踪完全在设备本地执行，不上传图片，也不需要模型或云端 API。
- 用户框选后，应用立即冻结当时的完整预览帧，在目标外绘制青色定位框，并把该帧送入本地 `gemma-3n-E2B-it-int4.task`；选区裁图只用于稳定计算主体颜色。
- 用户刚完成框选时，应用会记录当时视觉上右侧边对应的角点索引。后续即使手机旋转 90°，信息卡仍追随这一条“初始右边”，而不会重新选择当前屏幕最右侧的其他边。
- 信息卡左边中点始终与初始右边中点重合；通过选择背离四边形中心的外法线确定卡片展开方向，因此旋转后仍位于目标框外侧。
- 识别引擎在独立进程中复用，模型上下文上限为 384 tokens，视觉输入最长边为 512 px、软件 `ARGB_8888`，与已验证项目的 Gemma 3n 图像链路一致，修复过小上下文导致的 `Failed to add image`。
- 停止预览后的 Ready 页面可切换 **CPU 稳定模式**与 **GPU 模式**；默认 CPU，GPU 识别进程异常时自动回退到 CPU。
- MediaPipe/JNI 推理已迁移到独立的 `:recognition` 应用进程；即使模型或原生驱动终止识别进程，CameraX 主界面与跟踪进程仍保持运行，并显示本地颜色回退结果。
- 已移除实时截图和 blur；信息条改为 Material Design 3 半透明 Surface、轻量渐变、描边和 elevation，不再产生持续位图分配。
- 信息卡内容层现在强制填满卡片宽度，修复识别结果右侧出现未覆盖底色条带的问题。
- 信息卡位于相机画面之上、跟踪框 Canvas 之下；布局可以越过预览边缘，但最外层圆角裁切保证圆角矩形外不会显示任何信息卡像素。
- 选择 CPU 或 GPU 后，独立识别进程会先实际创建对应的 MediaPipe/Gemma 引擎；只有收到加载完成结果后“启动预览”按钮才可点击。
- CPU/GPU 选择写入本地 `SharedPreferences`；应用重启后恢复上次模式，并自动加载对应后端。GPU 异常回退 CPU 时也会同步更新保存值。
- 顶部“设置”进入独立设置页；信息卡不透明度通过 Slider 在 30%–100% 之间以 5% 步进调整，实时预览并立即持久化。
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
| `app/src/main/java/com/example/mousetracker/recognition/LocalObjectRecognizer.kt` | 主进程识别代理、CPU/GPU 选择、跨进程结果接收、名称清洗与主体颜色回退 |
| `app/src/main/java/com/example/mousetracker/recognition/LocalRecognitionService.kt` | 独立 `:recognition` 进程中的持久 MediaPipe/Gemma 引擎及原生崩溃隔离 |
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
```

OpenCV AAR 已包含 Java API 和各 ABI 的原生库，不需要单独安装 OpenCV Manager，也不需要 NDK。

## 导入 Gemma 3n 模型

模型体积很大，因此不会打包进 APK。停止相机后的 Ready 界面提供“导入 Gemma 3n 模型”按钮：

1. 点击导入按钮。
2. 在系统文件选择器中选择已有的 `gemma-3n-E2B-it-int4.task`。
3. 等待模型复制完成；导入期间不要关闭应用。
4. 模型被保存到应用专属外部目录的 `models/gemma-3n-E2B-it-int4.task`，识别不需要网络。

也可以在 Debug 调试时通过 ADB 放入同一应用专属目录。首次图像识别会初始化模型，耗时明显高于后续识别；建议使用高端真机并预留充足内存和数 GB 空间。

## 运行

### Android Studio

1. 用 Android Studio 打开工程根目录。
2. Gradle JDK 选择 **JDK 17 或更新版本**。
3. 安装 Android SDK Platform 35；连接带后置摄像头的真机。
4. Sync 后运行 `app`。
5. 在停止预览的 Ready 页面选择 CPU 或 GPU；等待状态显示对应模型加载完成。
6. 首次启动允许相机权限，点击“启动预览”。
7. 尽量紧贴鼠标外轮廓拖框，但让框中包含鼠标滚轮、Logo、边缘等纹理。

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
9. 停止预览后切换 GPU 再次识别；如 GPU 进程异常，界面应继续运行并自动切回 CPU。
10. 退出并重启应用，CPU/GPU 应保持上次选择；进入“设置”，拖动不透明度选择条，预览和跟踪信息卡应同步变化且重启后保留。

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
