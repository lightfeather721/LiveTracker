package com.example.mousetracker

import android.Manifest
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.RectF
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.setContent
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.view.PreviewView
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.TransformOrigin
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalLifecycleOwner
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.viewinterop.AndroidView
import androidx.compose.ui.zIndex
import androidx.core.content.ContextCompat
import com.example.mousetracker.camera.CameraSession
import com.example.mousetracker.camera.SessionUpdate
import com.example.mousetracker.camera.TrackingPhase
import com.example.mousetracker.recognition.InferenceBackend
import com.example.mousetracker.recognition.LocalObjectRecognizer
import com.example.mousetracker.ui.MouseTrackerTheme
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.atan2
import org.opencv.android.OpenCVLoader

private const val SETTINGS_PREFERENCES = "live_tracker_settings"
private const val BACKEND_PREFERENCE = "inference_backend"
private const val INFO_OPACITY_PREFERENCE = "info_card_opacity"
private const val DEFAULT_INFO_OPACITY = 0.48f

private data class RecognitionUiState(
    val visible: Boolean = false,
    val analyzing: Boolean = false,
    val name: String = "未知",
    val colorName: String = "分析中",
    val colorArgb: Int = 0xFF808080.toInt(),
    val detail: String = "Gemma 3n · 本地识别",
)

private data class EdgeAttachment(
    val midpointX: Float,
    val midpointY: Float,
    val rotationDegrees: Float,
)

/** Uses the edge that was visually right when the user first drew the selection. */
private fun rightEdgeAttachment(corners: FloatArray, startIndex: Int): EdgeAttachment? {
    if (corners.size != 8 || startIndex !in 0..3) return null
    val endIndex = (startIndex + 1) % 4
    val startX = corners[startIndex * 2]
    val startY = corners[startIndex * 2 + 1]
    val endX = corners[endIndex * 2]
    val endY = corners[endIndex * 2 + 1]
    val midpointX = (startX + endX) / 2f
    val midpointY = (startY + endY) / 2f
    val centerX = (corners[0] + corners[2] + corners[4] + corners[6]) / 4f
    val centerY = (corners[1] + corners[3] + corners[5] + corners[7]) / 4f

    // Pick the edge normal that points away from the quad center. Local +X then
    // always extends the card outside the initially selected right edge, even at 90°.
    var normalX = -(endY - startY)
    var normalY = endX - startX
    if (normalX * (midpointX - centerX) + normalY * (midpointY - centerY) < 0f) {
        normalX = -normalX
        normalY = -normalY
    }
    val rotation = Math.toDegrees(atan2(normalY.toDouble(), normalX.toDouble())).toFloat()
    return EdgeAttachment(
        midpointX = midpointX,
        midpointY = midpointY,
        rotationDegrees = rotation,
    )
}

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        val openCvReady = OpenCVLoader.initLocal()
        setContent {
            MouseTrackerTheme {
                MouseTrackerApp(openCvReady)
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun MouseTrackerApp(openCvReady: Boolean) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val preferences = remember(context) {
        context.getSharedPreferences(SETTINGS_PREFERENCES, Context.MODE_PRIVATE)
    }
    var update by remember {
        mutableStateOf(
            SessionUpdate(
                if (openCvReady) TrackingPhase.STOPPED else TrackingPhase.ERROR,
                message = if (openCvReady) "点击按钮启动后置主摄" else "OpenCV 初始化失败",
            ),
        )
    }
    val session = remember(openCvReady) {
        CameraSession(context, lifecycleOwner) { update = it }
    }
    var inferenceBackend by remember {
        mutableStateOf(
            InferenceBackend.fromWire(preferences.getString(BACKEND_PREFERENCE, null)),
        )
    }
    var infoCardOpacity by remember {
        mutableStateOf(
            preferences.getFloat(INFO_OPACITY_PREFERENCE, DEFAULT_INFO_OPACITY)
                .coerceIn(0.30f, 1.00f),
        )
    }
    var settingsVisible by remember { mutableStateOf(false) }
    val recognizer = remember {
        LocalObjectRecognizer(context.applicationContext) { fallback ->
            inferenceBackend = fallback
            preferences.edit().putString(BACKEND_PREFERENCE, fallback.wireValue).apply()
        }
    }
    var modelReady by remember { mutableStateOf(recognizer.hasModel()) }
    var modelBusy by remember { mutableStateOf(false) }
    var modelMessage by remember {
        mutableStateOf(if (modelReady) "Gemma 3n 模型已就绪" else "尚未导入 Gemma 3n 模型")
    }
    var modelGeneration by remember { mutableStateOf(0) }
    var backendReady by remember { mutableStateOf(false) }
    var backendBusy by remember { mutableStateOf(false) }
    var backendMessage by remember {
        mutableStateOf(if (modelReady) "等待加载 CPU 模型" else "导入模型后才能加载推理后端")
    }
    var recognition by remember { mutableStateOf(RecognitionUiState()) }
    var recognitionRequestId by remember { mutableStateOf(0L) }
    DisposableEffect(session, recognizer) {
        onDispose {
            session.close()
            recognizer.close()
        }
    }

    var hasPermission by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) ==
                PackageManager.PERMISSION_GRANTED,
        )
    }
    var startAfterPermission by remember { mutableStateOf(false) }
    val permissionLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission(),
    ) { granted ->
        hasPermission = granted
        if (granted && startAfterPermission) session.start()
        if (!granted) {
            update = SessionUpdate(TrackingPhase.ERROR, message = "需要相机权限才能预览")
        }
        startAfterPermission = false
    }
    val modelPicker = rememberLauncherForActivityResult(
        ActivityResultContracts.OpenDocument(),
    ) { uri ->
        if (uri != null) {
            runCatching {
                context.contentResolver.takePersistableUriPermission(
                    uri,
                    Intent.FLAG_GRANT_READ_URI_PERMISSION,
                )
            }
            modelBusy = true
            backendReady = false
            modelMessage = "正在复制模型到应用目录，请保持应用开启…"
            recognizer.importModel(uri) { result ->
                modelBusy = false
                modelReady = recognizer.hasModel()
                modelGeneration += 1
                modelMessage = result.fold(
                    onSuccess = { "Gemma 3n 模型已就绪" },
                    onFailure = { "模型导入失败：${it.message ?: "未知错误"}" },
                )
            }
        }
    }

    LaunchedEffect(modelReady, inferenceBackend, modelGeneration) {
        if (!modelReady) {
            backendReady = false
            backendBusy = false
            backendMessage = "导入模型后才能加载推理后端"
            return@LaunchedEffect
        }
        val requestedBackend = inferenceBackend
        val requestedGeneration = modelGeneration
        backendReady = false
        backendBusy = true
        backendMessage = "正在加载 ${requestedBackend.displayName} 模型…"
        recognizer.setBackend(requestedBackend)
        recognizer.prepareBackend(
            backend = requestedBackend,
            forceReload = requestedGeneration > 0,
        ) { result ->
            if (inferenceBackend == requestedBackend && modelGeneration == requestedGeneration) {
                backendBusy = false
                backendReady = result.isSuccess
                backendMessage = result.fold(
                    onSuccess = { "${requestedBackend.displayName} 模型加载完成" },
                    onFailure = { "${requestedBackend.displayName} 加载失败：${it.message ?: "未知错误"}" },
                )
            }
        }
    }

    val running = update.phase !in setOf(TrackingPhase.STOPPED, TrackingPhase.ERROR)
    BackHandler(enabled = settingsVisible) { settingsVisible = false }
    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text(if (settingsVisible) "设置" else "Live Tracker") },
                navigationIcon = {
                    if (settingsVisible) {
                        TextButton(onClick = { settingsVisible = false }) {
                            Text("返回")
                        }
                    }
                },
                actions = {
                    if (!settingsVisible) {
                        TextButton(
                            onClick = {
                                if (running) {
                                    recognitionRequestId += 1
                                    session.stop()
                                    recognition = RecognitionUiState()
                                }
                                settingsVisible = true
                            },
                        ) {
                            Text("设置")
                        }
                    }
                },
            )
        },
    ) { insets ->
        if (settingsVisible) {
            SettingsScreen(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(insets),
                opacity = infoCardOpacity,
                onOpacityChange = { value ->
                    infoCardOpacity = value.coerceIn(0.30f, 1.00f)
                    preferences.edit()
                        .putFloat(INFO_OPACITY_PREFERENCE, infoCardOpacity)
                        .apply()
                },
            )
        } else {
            Column(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(insets)
                    .padding(horizontal = 16.dp, vertical = 8.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp),
            ) {
            PreviewPanel(
                modifier = Modifier
                    .fillMaxWidth()
                    .weight(1f)
                    .zIndex(2f),
                running = running,
                update = update,
                recognition = recognition,
                modelReady = modelReady,
                modelBusy = modelBusy,
                backendBusy = backendBusy,
                backendReady = backendReady,
                infoCardOpacity = infoCardOpacity,
                modelMessage = if (modelBusy || !modelReady) modelMessage else backendMessage,
                inferenceBackend = inferenceBackend,
                onBackendChange = { backend ->
                    inferenceBackend = backend
                    preferences.edit().putString(BACKEND_PREFERENCE, backend.wireValue).apply()
                },
                onImportModel = { modelPicker.launch(arrayOf("application/octet-stream", "*/*")) },
                onPreviewReady = session::attachPreviewView,
                onSelection = { selection ->
                    recognitionRequestId += 1
                    val requestId = recognitionRequestId
                    session.select(selection)
                    recognition = RecognitionUiState(visible = true, analyzing = true)
                    val capture = session.captureSelection(selection)
                    if (capture == null) {
                        recognition = RecognitionUiState(
                            visible = true,
                            name = "未知",
                            colorName = "未知色",
                            detail = "无法截取所选画面",
                        )
                    } else {
                        recognizer.recognize(
                            frame = capture.annotatedFrame,
                            colorCrop = capture.selectedCrop,
                        ) { result ->
                            if (requestId == recognitionRequestId) {
                                recognition = RecognitionUiState(
                                    visible = true,
                                    analyzing = false,
                                    name = result.name,
                                    colorName = result.colorName,
                                    colorArgb = result.colorArgb,
                                    detail = result.detail,
                                )
                            }
                        }
                    }
                },
            )

            StatusCard(update)

            Button(
                onClick = {
                    if (running) {
                        recognitionRequestId += 1
                        session.stop()
                        recognition = RecognitionUiState()
                    } else if (!openCvReady) {
                        update = SessionUpdate(TrackingPhase.ERROR, message = "OpenCV 初始化失败")
                    } else if (hasPermission) {
                        session.start()
                    } else {
                        startAfterPermission = true
                        permissionLauncher.launch(Manifest.permission.CAMERA)
                    }
                },
                modifier = Modifier
                    .fillMaxWidth()
                    .height(56.dp),
                enabled = running ||
                    (openCvReady && modelReady && backendReady && !modelBusy && !backendBusy),
                colors = if (running) {
                    ButtonDefaults.buttonColors(containerColor = MaterialTheme.colorScheme.error)
                } else {
                    ButtonDefaults.buttonColors()
                },
            ) {
                Text(
                    when {
                        running -> "停止预览"
                        backendBusy -> "正在加载 ${inferenceBackend.displayName}…"
                        else -> "启动预览"
                    },
                )
            }
            }
        }
    }
}

@Composable
private fun SettingsScreen(
    modifier: Modifier = Modifier,
    opacity: Float,
    onOpacityChange: (Float) -> Unit,
) {
    Column(
        modifier = modifier.padding(horizontal = 20.dp, vertical = 16.dp),
        verticalArrangement = Arrangement.spacedBy(18.dp),
    ) {
        Text(
            text = "信息卡",
            style = MaterialTheme.typography.headlineSmall,
            color = MaterialTheme.colorScheme.onSurface,
        )
        Surface(
            modifier = Modifier.fillMaxWidth(),
            shape = RoundedCornerShape(20.dp),
            color = MaterialTheme.colorScheme.surfaceContainer,
        ) {
            Column(
                modifier = Modifier.padding(horizontal = 20.dp, vertical = 18.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text("不透明度", style = MaterialTheme.typography.titleMedium)
                    Text(
                        text = "${(opacity * 100).roundToInt()}%",
                        style = MaterialTheme.typography.labelLarge,
                        color = MaterialTheme.colorScheme.primary,
                    )
                }
                Text(
                    text = "拖动选择条调整半透明玻璃背景，范围为 30%–100%。",
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                Slider(
                    value = opacity,
                    onValueChange = onOpacityChange,
                    valueRange = 0.30f..1.00f,
                    steps = 13,
                    modifier = Modifier.fillMaxWidth(),
                )
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                ) {
                    Text("30%", style = MaterialTheme.typography.labelSmall)
                    Text("100%", style = MaterialTheme.typography.labelSmall)
                }
            }
        }

        Text(
            text = "实时预览",
            style = MaterialTheme.typography.titleMedium,
            color = MaterialTheme.colorScheme.onSurface,
        )
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .height(220.dp)
                .clip(RoundedCornerShape(22.dp))
                .background(
                    Brush.linearGradient(
                        listOf(
                            Color(0xFF274860),
                            Color(0xFF6B4A45),
                            Color(0xFF283B33),
                        ),
                    ),
                ),
            contentAlignment = Alignment.Center,
        ) {
            ObjectInfoCard(
                state = RecognitionUiState(
                    visible = true,
                    name = "示例目标",
                    colorName = "橙色",
                    colorArgb = 0xFFD18446.toInt(),
                    detail = "Gemma 3n · CPU 本地识别",
                ),
                opacity = opacity,
                modifier = Modifier.width(172.dp),
            )
        }
        Text(
            text = "设置会立即保存，并在下次启动应用时继续使用。",
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        Text(
            text = "made by liu21",
            modifier = Modifier.align(Alignment.CenterHorizontally),
            style = MaterialTheme.typography.labelMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}

@Composable
private fun PreviewPanel(
    modifier: Modifier,
    running: Boolean,
    update: SessionUpdate,
    recognition: RecognitionUiState,
    modelReady: Boolean,
    modelBusy: Boolean,
    backendBusy: Boolean,
    backendReady: Boolean,
    infoCardOpacity: Float,
    modelMessage: String,
    inferenceBackend: InferenceBackend,
    onBackendChange: (InferenceBackend) -> Unit,
    onImportModel: () -> Unit,
    onPreviewReady: (PreviewView) -> Unit,
    onSelection: (RectF) -> Unit,
) {
    var dragStart by remember { mutableStateOf<Offset?>(null) }
    var dragEnd by remember { mutableStateOf<Offset?>(null) }
    var infoSize by remember { mutableStateOf(IntSize.Zero) }
    val outline = when (update.phase) {
        TrackingPhase.LOST, TrackingPhase.ERROR -> MaterialTheme.colorScheme.error
        else -> MaterialTheme.colorScheme.primary
    }
    val previewShape = RoundedCornerShape(24.dp)
    val cardAttachment = rightEdgeAttachment(
        update.cornersInView,
        update.attachmentEdgeStartIndex,
    )

    Box(
        modifier = modifier
            .clip(previewShape)
            .background(Color.Black),
    ) {
        AndroidView(
            factory = { viewContext ->
                PreviewView(viewContext).apply {
                    scaleType = PreviewView.ScaleType.FILL_CENTER
                    implementationMode = PreviewView.ImplementationMode.COMPATIBLE
                    onPreviewReady(this)
                }
            },
            update = onPreviewReady,
            modifier = Modifier
                .fillMaxSize()
                .clip(previewShape)
                .background(Color.Black),
        )

        // Lowest overlay layer: stay attached to the edge that was right at selection
        // time, rather than switching edges after the tracked quad rotates by 90°.
        if (running && recognition.visible && cardAttachment != null) {
            val x = cardAttachment.midpointX.roundToInt()
            val y = (cardAttachment.midpointY - infoSize.height / 2f).roundToInt()
            ObjectInfoCard(
                state = recognition,
                opacity = infoCardOpacity,
                modifier = Modifier
                    .offset { IntOffset(x, y) }
                    .graphicsLayer {
                        rotationZ = cardAttachment.rotationDegrees
                        transformOrigin = TransformOrigin(0f, 0.5f)
                    }
                    .width(172.dp)
                    .onSizeChanged { infoSize = it },
            )
        }

        Canvas(
            modifier = Modifier
                .fillMaxSize()
                .clip(previewShape)
                .pointerInput(running) {
                    if (!running) return@pointerInput
                    detectDragGestures(
                        onDragStart = { point ->
                            dragStart = point
                            dragEnd = point
                        },
                        onDrag = { change, _ ->
                            change.consume()
                            dragEnd = Offset(
                                change.position.x.coerceIn(0f, size.width.toFloat()),
                                change.position.y.coerceIn(0f, size.height.toFloat()),
                            )
                        },
                        onDragCancel = {
                            dragStart = null
                            dragEnd = null
                        },
                        onDragEnd = {
                            val start = dragStart
                            val end = dragEnd
                            if (start != null && end != null &&
                                abs(end.x - start.x) >= 48f && abs(end.y - start.y) >= 48f
                            ) {
                                onSelection(
                                    RectF(
                                        min(start.x, end.x),
                                        min(start.y, end.y),
                                        max(start.x, end.x),
                                        max(start.y, end.y),
                                    ),
                                )
                            }
                            dragStart = null
                            dragEnd = null
                        },
                    )
                },
        ) {
            if (running && update.cornersInView.size == 8) {
                val c = update.cornersInView
                val path = Path().apply {
                    moveTo(c[0], c[1])
                    lineTo(c[2], c[3])
                    lineTo(c[4], c[5])
                    lineTo(c[6], c[7])
                    close()
                }
                drawPath(path, outline.copy(alpha = 0.20f))
                drawPath(path, outline, style = Stroke(width = 2.dp.toPx()))
                for (index in 0 until 4) {
                    drawCircle(outline, 2.5.dp.toPx(), Offset(c[index * 2], c[index * 2 + 1]))
                }
            }

            val start = dragStart
            val end = dragEnd
            if (start != null && end != null) {
                val left = min(start.x, end.x)
                val top = min(start.y, end.y)
                drawRect(
                    color = Color.White.copy(alpha = 0.20f),
                    topLeft = Offset(left, top),
                    size = Size(abs(end.x - start.x), abs(end.y - start.y)),
                )
                drawRect(
                    color = Color.White,
                    topLeft = Offset(left, top),
                    size = Size(abs(end.x - start.x), abs(end.y - start.y)),
                    style = Stroke(1.5.dp.toPx()),
                )
            }
        }

        if (!running) {
            CameraIdlePanel(
                modelReady = modelReady,
                modelBusy = modelBusy,
                backendBusy = backendBusy,
                backendReady = backendReady,
                modelMessage = modelMessage,
                inferenceBackend = inferenceBackend,
                onBackendChange = onBackendChange,
                onImportModel = onImportModel,
            )
        }

    }
}

@Composable
private fun CameraIdlePanel(
    modelReady: Boolean,
    modelBusy: Boolean,
    backendBusy: Boolean,
    backendReady: Boolean,
    modelMessage: String,
    inferenceBackend: InferenceBackend,
    onBackendChange: (InferenceBackend) -> Unit,
    onImportModel: () -> Unit,
) {
    val accent = MaterialTheme.colorScheme.primary
    Surface(
        modifier = Modifier
            .fillMaxSize()
            .clip(RoundedCornerShape(24.dp)),
        color = MaterialTheme.colorScheme.surfaceContainerHigh,
    ) {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(horizontal = 32.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.Center,
        ) {
            Canvas(Modifier.size(148.dp)) {
                val center = Offset(size.width / 2f, size.height / 2f)
                drawCircle(
                    color = accent.copy(alpha = 0.08f),
                    radius = size.minDimension * 0.48f,
                    center = center,
                )
                drawCircle(
                    color = accent.copy(alpha = 0.24f),
                    radius = size.minDimension * 0.34f,
                    center = center,
                    style = Stroke(width = 1.dp.toPx()),
                )
                drawLine(
                    color = accent.copy(alpha = 0.38f),
                    start = Offset(center.x, size.height * 0.12f),
                    end = Offset(center.x, size.height * 0.88f),
                    strokeWidth = 1.dp.toPx(),
                )
                drawLine(
                    color = accent.copy(alpha = 0.38f),
                    start = Offset(size.width * 0.12f, center.y),
                    end = Offset(size.width * 0.88f, center.y),
                    strokeWidth = 1.dp.toPx(),
                )
                drawCircle(
                    color = accent,
                    radius = 7.dp.toPx(),
                    center = center,
                )
            }
            Spacer(Modifier.height(20.dp))
            Text(
                text = "Ready to track",
                style = MaterialTheme.typography.headlineSmall,
                color = MaterialTheme.colorScheme.onSurface,
            )
            Spacer(Modifier.height(8.dp))
            Text(
                text = "启动预览后拖动框选目标，所有分析均在设备本地完成。",
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                textAlign = TextAlign.Center,
            )
            Spacer(Modifier.height(20.dp))
            Surface(
                shape = RoundedCornerShape(50),
                color = MaterialTheme.colorScheme.primaryContainer,
            ) {
                Text(
                    text = "CameraX · 1× · On-device",
                    modifier = Modifier.padding(horizontal = 16.dp, vertical = 8.dp),
                    style = MaterialTheme.typography.labelLarge,
                    color = MaterialTheme.colorScheme.onPrimaryContainer,
                )
            }
            Spacer(Modifier.height(16.dp))
            Row(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                FilterChip(
                    selected = inferenceBackend == InferenceBackend.CPU,
                    onClick = { onBackendChange(InferenceBackend.CPU) },
                    enabled = !modelBusy,
                    label = { Text("CPU") },
                )
                FilterChip(
                    selected = inferenceBackend == InferenceBackend.GPU,
                    onClick = { onBackendChange(InferenceBackend.GPU) },
                    enabled = !modelBusy,
                    label = { Text("GPU") },
                )
            }
            Spacer(Modifier.height(12.dp))
            OutlinedButton(
                onClick = onImportModel,
                enabled = !modelBusy && !backendBusy,
            ) {
                Text(
                    when {
                        modelBusy -> "正在导入模型…"
                        modelReady -> "更换本地模型"
                        else -> "导入 Gemma 3n 模型"
                    },
                )
            }
            Spacer(Modifier.height(8.dp))
            Text(
                text = modelMessage,
                style = MaterialTheme.typography.labelMedium,
                color = if (modelReady && backendReady) {
                    MaterialTheme.colorScheme.primary
                } else {
                    MaterialTheme.colorScheme.onSurfaceVariant
                },
                textAlign = TextAlign.Center,
            )
        }
    }
}

@Composable
private fun ObjectInfoCard(
    state: RecognitionUiState,
    opacity: Float,
    modifier: Modifier = Modifier,
) {
    val shape = RoundedCornerShape(18.dp)
    Surface(
        modifier = modifier
            .border(
                1.dp,
                MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.62f),
                shape,
            ),
        shape = shape,
        color = MaterialTheme.colorScheme.surfaceContainerHigh.copy(
            alpha = opacity.coerceIn(0.30f, 1.00f),
        ),
        tonalElevation = 5.dp,
        shadowElevation = 6.dp,
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 14.dp, vertical = 10.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            Text(
                text = if (state.analyzing) "正在识别" else "对象信息",
                style = MaterialTheme.typography.labelMedium,
                color = MaterialTheme.colorScheme.primary,
            )
            Text(
                text = if (state.analyzing) "识别中…" else state.name,
                style = MaterialTheme.typography.titleMedium,
                color = MaterialTheme.colorScheme.onSurface,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
            if (state.analyzing) {
                LinearProgressIndicator(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(2.dp),
                    color = MaterialTheme.colorScheme.primary,
                    trackColor = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.55f),
                )
            }
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Surface(
                    modifier = Modifier.size(18.dp),
                    shape = RoundedCornerShape(4.dp),
                    color = Color(state.colorArgb),
                ) {}
                Text(
                    text = "主体颜色 · ${state.colorName}",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurface,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
            Text(
                text = state.detail,
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
        }
    }
}

@Composable
private fun StatusCard(update: SessionUpdate) {
    Surface(
        shape = RoundedCornerShape(18.dp),
        color = MaterialTheme.colorScheme.surfaceContainer,
        modifier = Modifier.fillMaxWidth(),
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 16.dp, vertical = 12.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            val dot = when (update.phase) {
                TrackingPhase.TRACKING -> Color(0xFF2E7D32)
                TrackingPhase.ERROR, TrackingPhase.LOST -> MaterialTheme.colorScheme.error
                TrackingPhase.INITIALIZING -> Color(0xFFF9A825)
                else -> MaterialTheme.colorScheme.outline
            }
            Spacer(
                Modifier
                    .size(10.dp)
                    .clip(RoundedCornerShape(50))
                    .background(dot),
            )
            Spacer(Modifier.size(12.dp))
            Text(update.message, style = MaterialTheme.typography.bodyMedium)
        }
    }
}
