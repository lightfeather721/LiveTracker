package com.example.mousetracker

import android.Manifest
import android.app.Activity
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.RectF
import android.net.Uri
import android.os.Bundle
import android.provider.Settings
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.setContent
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.view.PreviewView
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.expandVertically
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.scaleOut
import androidx.compose.animation.slideInHorizontally
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutHorizontally
import androidx.compose.animation.slideOutVertically
import androidx.compose.animation.shrinkVertically
import androidx.compose.animation.togetherWith
import androidx.compose.animation.core.CubicBezierEasing
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.gestures.detectDragGesturesAfterLongPress
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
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
import androidx.compose.ui.graphics.CompositingStrategy
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.TransformOrigin
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.viewinterop.AndroidView
import androidx.compose.ui.zIndex
import androidx.core.content.ContextCompat
import androidx.core.app.ActivityCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.viewmodel.compose.viewModel
import com.example.mousetracker.ai.AiVisionClient
import com.example.mousetracker.ai.ApiCredentialStore
import com.example.mousetracker.camera.CameraSession
import com.example.mousetracker.camera.SessionUpdate
import com.example.mousetracker.camera.TrackingPhase
import com.example.mousetracker.recognition.InferenceBackend
import com.example.mousetracker.recognition.LocalObjectRecognizer
import com.example.mousetracker.speech.SpeechRecognitionState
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
private const val AI_API_URL_PREFERENCE = "ai_api_url"
private const val AI_MODEL_PREFERENCE = "ai_model"
private const val CLOUD_ONLY_PREFERENCE = "cloud_only_recognition"
private const val AUDIO_PERMISSION_REQUESTED_PREFERENCE = "audio_permission_requested"
private const val DEFAULT_INFO_OPACITY = 0.48f
private const val CLOUD_RECOGNITION_PROMPT =
    "请识别框选图片中的主要物体，用一句中文说明它是什么、主体颜色或主要用途。"
private val EmphasizedDecelerateEasing = CubicBezierEasing(0.16f, 1f, 0.3f, 1f)

private data class RecognitionUiState(
    val visible: Boolean = false,
    val analyzing: Boolean = false,
    val name: String = "未知",
    val colorName: String = "分析中",
    val colorArgb: Int = 0xFF808080.toInt(),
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
    val liveTrackerViewModel: LiveTrackerViewModel = viewModel()
    val speechState by liveTrackerViewModel.speechState.collectAsStateWithLifecycle()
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
    val apiCredentialStore = remember(context) { ApiCredentialStore(context.applicationContext) }
    var aiApiUrl by remember {
        mutableStateOf(preferences.getString(AI_API_URL_PREFERENCE, "").orEmpty())
    }
    var aiModel by remember {
        mutableStateOf(preferences.getString(AI_MODEL_PREFERENCE, "").orEmpty())
    }
    var cloudOnlyRecognition by remember {
        mutableStateOf(preferences.getBoolean(CLOUD_ONLY_PREFERENCE, false))
    }
    var aiApiKey by remember { mutableStateOf(apiCredentialStore.loadApiKey()) }
    var audioPermissionRequestedBefore by remember {
        mutableStateOf(preferences.getBoolean(AUDIO_PERMISSION_REQUESTED_PREFERENCE, false))
    }
    var settingsVisible by remember { mutableStateOf(false) }
    val recognizer = remember { LocalObjectRecognizer(context.applicationContext) }
    var modelReady by remember { mutableStateOf(recognizer.hasModel()) }
    var modelBusy by remember { mutableStateOf(false) }
    var modelMessage by remember {
        mutableStateOf(if (modelReady) "Gemma 3n 模型已就绪" else "尚未导入 Gemma 3n 模型")
    }
    var modelGeneration by remember { mutableStateOf(0) }
    var backendReady by remember { mutableStateOf(false) }
    var backendBusy by remember { mutableStateOf(false) }
    var backendMessage by remember {
        mutableStateOf(if (modelReady) "等待加载 GPU 模型" else "导入模型后才能加载推理后端")
    }
    var recognition by remember { mutableStateOf(RecognitionUiState()) }
    var recognitionRequestId by remember { mutableStateOf(0L) }
    var voiceAskImage by remember { mutableStateOf<Bitmap?>(null) }
    val clearVoiceAskImage: () -> Unit = {
        voiceAskImage?.let { if (!it.isRecycled) it.recycle() }
        voiceAskImage = null
    }
    var aiBusy by remember { mutableStateOf(false) }
    var lastFailedAiText by remember { mutableStateOf<String?>(null) }
    var lastFailedAiImage by remember { mutableStateOf<Bitmap?>(null) }
    var retryGestureActive by remember { mutableStateOf(false) }
    val clearAiRetryState: () -> Unit = {
        lastFailedAiImage?.let { if (!it.isRecycled) it.recycle() }
        lastFailedAiImage = null
        lastFailedAiText = null
        retryGestureActive = false
    }
    val aiClient = remember { AiVisionClient() }
    DisposableEffect(session, recognizer, aiClient) {
        onDispose {
            session.close()
            recognizer.close()
            aiClient.close()
            clearVoiceAskImage()
        }
    }
    DisposableEffect(lifecycleOwner, liveTrackerViewModel) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_STOP) {
                liveTrackerViewModel.cancelVoiceInputForLifecycle()
                clearVoiceAskImage()
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose {
            lifecycleOwner.lifecycle.removeObserver(observer)
            liveTrackerViewModel.cancelVoiceInputForLifecycle()
        }
    }
    LaunchedEffect(speechState.errorMessage) {
        speechState.errorMessage?.let { message ->
            Toast.makeText(context, message, Toast.LENGTH_LONG).show()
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
    val audioPermissionLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission(),
    ) { granted ->
        val permanentlyDenied = !granted && audioPermissionRequestedBefore &&
            (context as? Activity)?.let { activity ->
                !ActivityCompat.shouldShowRequestPermissionRationale(
                    activity,
                    Manifest.permission.RECORD_AUDIO,
                )
            } == true
        Toast.makeText(
            context,
            when {
                granted -> "麦克风权限已开启，请再次长按询问 AI"
                permanentlyDenied -> "麦克风权限已永久拒绝，请在系统设置中开启"
                else -> "需要麦克风权限才能使用语音输入"
            },
            Toast.LENGTH_SHORT,
        ).show()
        if (permanentlyDenied) {
            context.startActivity(
                Intent(
                    Settings.ACTION_APPLICATION_DETAILS_SETTINGS,
                    Uri.parse("package:${context.packageName}"),
                ),
            )
        }
        audioPermissionRequestedBefore = true
        preferences.edit().putBoolean(AUDIO_PERMISSION_REQUESTED_PREFERENCE, true).apply()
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

    LaunchedEffect(modelReady, inferenceBackend, modelGeneration, cloudOnlyRecognition) {
        if (cloudOnlyRecognition) {
            backendReady = false
            backendBusy = false
            backendMessage = "仅使用云端模型"
            return@LaunchedEffect
        }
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
            if (
                !cloudOnlyRecognition &&
                inferenceBackend == requestedBackend &&
                modelGeneration == requestedGeneration
            ) {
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
    val cloudAiConfigured = aiApiUrl.isNotBlank() && aiApiKey.isNotBlank() && aiModel.isNotBlank()
    val submitAiRequest: (String, Bitmap) -> Unit = { recognizedText, sourceImage ->
        val requestImage = sourceImage.copy(Bitmap.Config.ARGB_8888, false)
        val retryImage = sourceImage.copy(Bitmap.Config.ARGB_8888, false)
        val previousRetryImage = lastFailedAiImage
        if (requestImage == null || retryImage == null) {
            retryImage?.let { if (!it.isRecycled) it.recycle() }
            requestImage?.let { if (!it.isRecycled) it.recycle() }
            recognition = recognition.copy(analyzing = false)
            Toast.makeText(context, "框选图片不可用，请重新框选目标", Toast.LENGTH_SHORT).show()
        } else {
            val requestId = recognitionRequestId
            aiBusy = true
            aiClient.ask(
                apiUrl = aiApiUrl,
                apiKey = aiApiKey,
                model = aiModel,
                userPrompt = recognizedText,
                image = requestImage,
            ) { result ->
                if (requestId == recognitionRequestId) {
                    aiBusy = false
                    result.fold(
                        onSuccess = { answer ->
                            previousRetryImage?.let { if (!it.isRecycled) it.recycle() }
                            if (!retryImage.isRecycled) retryImage.recycle()
                            lastFailedAiText = null
                            lastFailedAiImage = null
                            recognition = recognition.copy(name = answer, analyzing = false)
                        },
                        onFailure = { error ->
                            previousRetryImage?.let { if (!it.isRecycled) it.recycle() }
                            lastFailedAiText = recognizedText
                            lastFailedAiImage = retryImage
                            recognition = recognition.copy(analyzing = false)
                            Toast.makeText(
                                context,
                                "AI 请求失败：${error.message ?: "未知错误"}。可长按原按钮重试",
                                Toast.LENGTH_LONG,
                            ).show()
                        },
                    )
                } else if (!retryImage.isRecycled) {
                    retryImage.recycle()
                }
            }
        }
    }
    val submitVoiceText: (String) -> Unit = { recognizedText ->
        val image = voiceAskImage
        voiceAskImage = null
        if (image == null || image.isRecycled) {
            Toast.makeText(context, "无法读取按下语音键时的画面，请重试", Toast.LENGTH_SHORT).show()
        } else {
            submitAiRequest(recognizedText, image)
            if (!image.isRecycled) image.recycle()
        }
    }
    val startVoiceAsk: () -> Unit = {
        when {
            !cloudAiConfigured -> {
                Toast.makeText(context, "请先在设置中填写 API 地址、模型和密钥", Toast.LENGTH_SHORT).show()
            }
            aiBusy -> Unit
            lastFailedAiText != null && lastFailedAiImage?.isRecycled == false -> {
                retryGestureActive = true
            }
            speechState.isModelLoading -> {
                Toast.makeText(context, "语音模型正在加载，请稍候", Toast.LENGTH_SHORT).show()
            }
            !speechState.isModelReady -> {
                Toast.makeText(
                    context,
                    speechState.errorMessage ?: "语音模型尚未准备好",
                    Toast.LENGTH_LONG,
                ).show()
            }
            ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) !=
                PackageManager.PERMISSION_GRANTED -> {
                audioPermissionLauncher.launch(Manifest.permission.RECORD_AUDIO)
            }
            else -> {
                val currentFrame = session.captureTrackedObject(update.cornersInView)
                if (currentFrame == null) {
                    Toast.makeText(context, "当前跟踪画面不可用，请重新框选目标", Toast.LENGTH_SHORT).show()
                } else {
                    clearVoiceAskImage()
                    voiceAskImage = currentFrame
                    liveTrackerViewModel.onVoicePressStarted()
                }
            }
        }
    }
    val finishVoiceAsk: () -> Unit = {
        if (retryGestureActive) {
            retryGestureActive = false
            val retryText = lastFailedAiText
            val retryImage = lastFailedAiImage
            if (!retryText.isNullOrBlank() && retryImage != null && !retryImage.isRecycled) {
                submitAiRequest(retryText, retryImage)
            }
        } else {
            liveTrackerViewModel.onVoicePressReleased(
                onFinalText = submitVoiceText,
                onError = { message ->
                    clearVoiceAskImage()
                    Toast.makeText(context, message, Toast.LENGTH_LONG).show()
                },
                onCancelled = clearVoiceAskImage,
            )
        }
    }
    val cancelVoiceAsk: () -> Unit = {
        clearVoiceAskImage()
        if (retryGestureActive) {
            retryGestureActive = false
        } else {
            liveTrackerViewModel.onVoiceGestureCancelled()
        }
    }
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
                                liveTrackerViewModel.cancelVoiceInputForLifecycle()
                                clearVoiceAskImage()
                                clearAiRetryState()
                                aiBusy = false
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
        AnimatedContent(
            targetState = settingsVisible,
            transitionSpec = {
                if (targetState) {
                    (slideInHorizontally(
                        animationSpec = tween(280),
                        initialOffsetX = { width -> width / 4 },
                    ) + fadeIn(animationSpec = tween(220))) togetherWith
                        (slideOutHorizontally(
                            animationSpec = tween(220),
                            targetOffsetX = { width -> -width / 10 },
                        ) + fadeOut(animationSpec = tween(140)))
                } else {
                    (slideInHorizontally(
                        animationSpec = tween(280),
                        initialOffsetX = { width -> -width / 4 },
                    ) + fadeIn(animationSpec = tween(220))) togetherWith
                        (slideOutHorizontally(
                            animationSpec = tween(220),
                            targetOffsetX = { width -> width / 10 },
                        ) + fadeOut(animationSpec = tween(140)))
                }
            },
            label = "settings-transition",
        ) { showSettings ->
            if (showSettings) {
                SettingsScreen(
                    modifier = Modifier
                        .fillMaxSize()
                        .padding(insets),
                    opacity = infoCardOpacity,
                    apiUrl = aiApiUrl,
                    apiKey = aiApiKey,
                    model = aiModel,
                    cloudOnlyRecognition = cloudOnlyRecognition,
                    onOpacityChange = { value ->
                        infoCardOpacity = value.coerceIn(0.30f, 1.00f)
                        preferences.edit()
                            .putFloat(INFO_OPACITY_PREFERENCE, infoCardOpacity)
                            .apply()
                    },
                    onApiUrlChange = { value ->
                        aiApiUrl = value
                        preferences.edit().putString(AI_API_URL_PREFERENCE, value).apply()
                    },
                    onApiKeyChange = { value ->
                        aiApiKey = value
                        runCatching { apiCredentialStore.saveApiKey(value) }
                            .onFailure {
                                Toast.makeText(context, "API 密钥保存失败", Toast.LENGTH_SHORT).show()
                            }
                    },
                    onModelChange = { value ->
                        aiModel = value
                        preferences.edit().putString(AI_MODEL_PREFERENCE, value).apply()
                    },
                    onCloudOnlyRecognitionChange = { enabled ->
                        cloudOnlyRecognition = enabled
                        preferences.edit().putBoolean(CLOUD_ONLY_PREFERENCE, enabled).apply()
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
                cloudAiConfigured = cloudAiConfigured,
                cloudOnlyRecognition = cloudOnlyRecognition,
                aiImageAvailable = running &&
                    update.phase == TrackingPhase.TRACKING &&
                    update.cornersInView.size == 8,
                speechState = speechState,
                aiBusy = aiBusy,
                aiRetryAvailable = lastFailedAiText != null &&
                    lastFailedAiImage?.isRecycled == false,
                retryGestureActive = retryGestureActive,
                modelMessage = if (modelBusy || !modelReady) modelMessage else backendMessage,
                inferenceBackend = inferenceBackend,
                onBackendChange = { backend ->
                    inferenceBackend = backend
                    preferences.edit().putString(BACKEND_PREFERENCE, backend.wireValue).apply()
                },
                onImportModel = { modelPicker.launch(arrayOf("application/octet-stream", "*/*")) },
                onVoiceStart = startVoiceAsk,
                onVoiceFinish = finishVoiceAsk,
                onVoiceCancel = cancelVoiceAsk,
                onVoiceDragChanged = liveTrackerViewModel::onVoiceDragChanged,
                onPreviewReady = session::attachPreviewView,
                onSelection = { selection ->
                    recognitionRequestId += 1
                    val requestId = recognitionRequestId
                    liveTrackerViewModel.cancelVoiceInputForLifecycle()
                    clearVoiceAskImage()
                    clearAiRetryState()
                    aiBusy = false
                    session.select(selection)
                    recognition = RecognitionUiState(visible = true, analyzing = true)
                    val capture = session.captureSelection(selection)
                    if (capture == null) {
                        recognition = RecognitionUiState(
                            visible = true,
                            name = "未知",
                            colorName = "未知色",
                        )
                    } else {
                        if (cloudOnlyRecognition) {
                            val cloudImage = capture.selectedCrop.copy(Bitmap.Config.ARGB_8888, false)
                            capture.annotatedFrame.recycle()
                            recognizer.analyzeColorOnly(capture.selectedCrop) { result ->
                                if (requestId == recognitionRequestId) {
                                    recognition = recognition.copy(
                                        colorName = result.colorName,
                                        colorArgb = result.colorArgb,
                                    )
                                }
                            }
                            if (cloudImage == null || cloudImage.isRecycled) {
                                recognition = recognition.copy(
                                    analyzing = false,
                                    name = "未知",
                                )
                            } else {
                                submitAiRequest(CLOUD_RECOGNITION_PROMPT, cloudImage)
                                if (!cloudImage.isRecycled) cloudImage.recycle()
                            }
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
                                    )
                                }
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
                        liveTrackerViewModel.cancelVoiceInputForLifecycle()
                        clearVoiceAskImage()
                        clearAiRetryState()
                        aiBusy = false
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
                    (openCvReady && if (cloudOnlyRecognition) {
                        cloudAiConfigured && !aiBusy
                    } else {
                        modelReady && backendReady && !modelBusy && !backendBusy
                    }),
                colors = if (running) {
                    ButtonDefaults.buttonColors(containerColor = MaterialTheme.colorScheme.error)
                } else {
                    ButtonDefaults.buttonColors()
                },
            ) {
                Text(
                    when {
                        running -> "停止预览"
                        cloudOnlyRecognition && !cloudAiConfigured -> "请先配置云端 AI"
                        backendBusy -> "正在加载 ${inferenceBackend.displayName}…"
                        else -> "启动预览"
                    },
                )
            }
                }
            }
        }
    }
}

@Composable
private fun SettingsScreen(
    modifier: Modifier = Modifier,
    opacity: Float,
    apiUrl: String,
    apiKey: String,
    model: String,
    cloudOnlyRecognition: Boolean,
    onOpacityChange: (Float) -> Unit,
    onApiUrlChange: (String) -> Unit,
    onApiKeyChange: (String) -> Unit,
    onModelChange: (String) -> Unit,
    onCloudOnlyRecognitionChange: (Boolean) -> Unit,
) {
    Column(
        modifier = modifier
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 20.dp, vertical = 16.dp),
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

        SettingsInfoCardPreview(opacity = opacity)

        Text(
            text = "云端 AI",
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
                verticalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Column(
                        modifier = Modifier.weight(1f),
                        verticalArrangement = Arrangement.spacedBy(3.dp),
                    ) {
                        Text(
                            text = "仅使用云端模型",
                            style = MaterialTheme.typography.titleMedium,
                        )
                        Text(
                            text = "开启后不加载 Gemma 3n，框选目标后直接发送图片进行云端识别。",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                    Switch(
                        checked = cloudOnlyRecognition,
                        onCheckedChange = onCloudOnlyRecognitionChange,
                    )
                }
                Text(
                    text = "使用兼容 OpenAI Chat Completions 图像与文字输入的接口。可填写服务器地址、API 基础地址或完整请求地址，应用会自动补全 chat/completions。",
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                OutlinedTextField(
                    value = apiUrl,
                    onValueChange = onApiUrlChange,
                    modifier = Modifier.fillMaxWidth(),
                    label = { Text("API 地址") },
                    placeholder = { Text("https://example.com/v1") },
                    singleLine = true,
                )
                OutlinedTextField(
                    value = model,
                    onValueChange = onModelChange,
                    modifier = Modifier.fillMaxWidth(),
                    label = { Text("模型名称") },
                    placeholder = { Text("支持图像输入的模型") },
                    singleLine = true,
                )
                OutlinedTextField(
                    value = apiKey,
                    onValueChange = onApiKeyChange,
                    modifier = Modifier.fillMaxWidth(),
                    label = { Text("API 密钥") },
                    visualTransformation = PasswordVisualTransformation(),
                    singleLine = true,
                )
                Text(
                    text = "API 密钥由 Android Keystore 加密保存。语音仅在设备本地转成文字；松手后只发送最终文字和框选图片，原始音频不会保存或上传。",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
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
private fun SettingsInfoCardPreview(opacity: Float) {
    Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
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
                ),
                opacity = opacity,
                modifier = Modifier.width(172.dp),
            )
        }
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
    cloudAiConfigured: Boolean,
    cloudOnlyRecognition: Boolean,
    aiImageAvailable: Boolean,
    speechState: SpeechRecognitionState,
    aiBusy: Boolean,
    aiRetryAvailable: Boolean,
    retryGestureActive: Boolean,
    modelMessage: String,
    inferenceBackend: InferenceBackend,
    onBackendChange: (InferenceBackend) -> Unit,
    onImportModel: () -> Unit,
    onVoiceStart: () -> Unit,
    onVoiceFinish: () -> Unit,
    onVoiceCancel: () -> Unit,
    onVoiceDragChanged: (Float) -> Unit,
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

        // Pointer input stays below the information card so its long-press button wins
        // hit testing, while the visual tracking canvas can still be drawn above both.
        Box(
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
        )

        // Lowest overlay layer: stay attached to the edge that was right at selection
        // time, rather than switching edges after the tracked quad rotates by 90°.
        if (cardAttachment != null) {
            val x = cardAttachment.midpointX.roundToInt()
            val y = (cardAttachment.midpointY - infoSize.height / 2f).roundToInt()
            AnimatedVisibility(
                visible = running && recognition.visible,
                modifier = Modifier
                    .offset { IntOffset(x, y) }
                    .graphicsLayer {
                        rotationZ = cardAttachment.rotationDegrees
                        transformOrigin = TransformOrigin(0f, 0.5f)
                    }
                    .width(172.dp),
                enter = fadeIn(
                    animationSpec = tween(180, easing = EmphasizedDecelerateEasing),
                ) + scaleIn(
                    initialScale = 0.86f,
                    transformOrigin = TransformOrigin(0f, 0.5f),
                    animationSpec = tween(260, easing = EmphasizedDecelerateEasing),
                ),
                exit = fadeOut(animationSpec = tween(120)) + scaleOut(
                    targetScale = 0.94f,
                    transformOrigin = TransformOrigin(0f, 0.5f),
                    animationSpec = tween(150),
                ),
                label = "object-info-card",
            ) {
                ObjectInfoCard(
                    state = recognition,
                    opacity = infoCardOpacity,
                    showAskButton = true,
                    cloudAiConfigured = cloudAiConfigured,
                    aiImageAvailable = aiImageAvailable,
                    speechState = speechState,
                    aiBusy = aiBusy,
                    aiRetryAvailable = aiRetryAvailable,
                    retryGestureActive = retryGestureActive,
                    onVoiceStart = onVoiceStart,
                    onVoiceFinish = onVoiceFinish,
                    onVoiceCancel = onVoiceCancel,
                    onVoiceDragChanged = onVoiceDragChanged,
                    modifier = Modifier
                        .fillMaxWidth()
                        .onSizeChanged { infoSize = it },
                )
            }
        }

        Canvas(
            modifier = Modifier
                .fillMaxSize()
                .clip(previewShape),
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
                cloudOnlyRecognition = cloudOnlyRecognition,
                cloudAiConfigured = cloudAiConfigured,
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
    cloudOnlyRecognition: Boolean,
    cloudAiConfigured: Boolean,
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
            Spacer(Modifier.height(24.dp))
            if (cloudOnlyRecognition) {
                FilterChip(
                    selected = true,
                    onClick = {},
                    label = { Text("云端 AI") },
                )
            } else {
                Row(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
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
            }
            Spacer(Modifier.height(8.dp))
            Text(
                text = if (cloudOnlyRecognition) {
                    if (cloudAiConfigured) "云端模型已配置，框选后自动识别" else "请先在设置中填写云端 AI 配置"
                } else {
                    modelMessage
                },
                style = MaterialTheme.typography.labelMedium,
                color = if (
                    (cloudOnlyRecognition && cloudAiConfigured) ||
                    (!cloudOnlyRecognition && modelReady && backendReady)
                ) {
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
    showAskButton: Boolean = false,
    cloudAiConfigured: Boolean = false,
    aiImageAvailable: Boolean = false,
    speechState: SpeechRecognitionState = SpeechRecognitionState(),
    aiBusy: Boolean = false,
    aiRetryAvailable: Boolean = false,
    retryGestureActive: Boolean = false,
    onVoiceStart: () -> Unit = {},
    onVoiceFinish: () -> Unit = {},
    onVoiceCancel: () -> Unit = {},
    onVoiceDragChanged: (Float) -> Unit = {},
) {
    val shape = RoundedCornerShape(18.dp)
    val glassColor = MaterialTheme.colorScheme.surfaceContainerHigh.copy(
        alpha = opacity.coerceIn(0.30f, 1.00f),
    )
    Box(
        modifier = modifier
            .graphicsLayer {
                this.shape = shape
                clip = true
                shadowElevation = 6.dp.toPx()
                compositingStrategy = CompositingStrategy.Offscreen
            }
            .background(glassColor)
            .border(
                1.dp,
                MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.62f),
                shape,
            ),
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
            AnimatedContent(
                targetState = if (state.analyzing) "识别中…" else state.name,
                transitionSpec = {
                    (fadeIn(
                        animationSpec = tween(220, easing = EmphasizedDecelerateEasing),
                    ) + slideInVertically(
                        animationSpec = tween(260, easing = EmphasizedDecelerateEasing),
                        initialOffsetY = { height -> height / 3 },
                    )) togetherWith
                        (fadeOut(animationSpec = tween(100)) + slideOutVertically(
                            animationSpec = tween(140),
                            targetOffsetY = { height -> -height / 4 },
                        ))
                },
                label = "object-name",
            ) { displayName ->
                Text(
                    text = displayName,
                    style = MaterialTheme.typography.titleMedium,
                    color = MaterialTheme.colorScheme.onSurface,
                    maxLines = 3,
                    overflow = TextOverflow.Ellipsis,
                )
            }
            AnimatedVisibility(
                visible = state.analyzing,
                enter = fadeIn(animationSpec = tween(120)) + expandVertically(
                    animationSpec = tween(180, easing = EmphasizedDecelerateEasing),
                    expandFrom = Alignment.Top,
                ),
                exit = fadeOut(animationSpec = tween(90)) + shrinkVertically(
                    animationSpec = tween(160, easing = EmphasizedDecelerateEasing),
                    shrinkTowards = Alignment.Top,
                ),
                label = "local-recognition-progress",
            ) {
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
            if (showAskButton && !state.analyzing) {
                val speechScrollState = rememberScrollState()
                LaunchedEffect(speechState.displayText, speechState.isRecording) {
                    if (speechState.isRecording) {
                        speechScrollState.animateScrollTo(speechScrollState.maxValue)
                    }
                }
                AnimatedVisibility(
                    visible = speechState.isRecording,
                    enter = fadeIn(
                        animationSpec = tween(160, easing = EmphasizedDecelerateEasing),
                    ) + expandVertically(
                        animationSpec = tween(240, easing = EmphasizedDecelerateEasing),
                        expandFrom = Alignment.Top,
                    ),
                    exit = fadeOut(animationSpec = tween(100)) + shrinkVertically(
                        animationSpec = tween(180, easing = EmphasizedDecelerateEasing),
                        shrinkTowards = Alignment.Top,
                    ),
                    label = "speech-preview",
                ) {
                    Surface(
                        modifier = Modifier
                            .fillMaxWidth()
                            .heightIn(min = 42.dp, max = 78.dp),
                        shape = RoundedCornerShape(10.dp),
                        color = MaterialTheme.colorScheme.surface.copy(alpha = 0.42f),
                    ) {
                        Text(
                            text = speechState.displayText.ifBlank { "正在聆听…" },
                            modifier = Modifier
                                .verticalScroll(speechScrollState)
                                .padding(horizontal = 9.dp, vertical = 7.dp),
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurface,
                        )
                    }
                }
                VoiceAskButton(
                    cloudAiConfigured = cloudAiConfigured,
                    imageAvailable = aiImageAvailable,
                    modelLoading = speechState.isModelLoading,
                    modelReady = speechState.isModelReady,
                    modelError = speechState.errorMessage,
                    recording = speechState.isRecording,
                    sending = aiBusy,
                    retryAvailable = aiRetryAvailable,
                    retryGestureActive = retryGestureActive,
                    onHoldStart = onVoiceStart,
                    onDragChanged = onVoiceDragChanged,
                    onRelease = onVoiceFinish,
                    onCancel = onVoiceCancel,
                )
            }
        }
    }
}

@Composable
private fun VoiceAskButton(
    cloudAiConfigured: Boolean,
    imageAvailable: Boolean,
    modelLoading: Boolean,
    modelReady: Boolean,
    modelError: String?,
    recording: Boolean,
    sending: Boolean,
    retryAvailable: Boolean,
    retryGestureActive: Boolean,
    onHoldStart: () -> Unit,
    onDragChanged: (Float) -> Unit,
    onRelease: () -> Unit,
    onCancel: () -> Unit,
) {
    val cancelDistance = with(LocalDensity.current) { 80.dp.toPx() }
    var cancelReady by remember { mutableStateOf(false) }
    var accumulatedY by remember { mutableStateOf(0f) }
    val enabled = cloudAiConfigured && imageAvailable &&
        (modelReady || retryAvailable) && !sending
    val label = when {
        sending -> "正在询问 AI…"
        cancelReady -> "松手取消"
        retryGestureActive -> "松手重新发送"
        recording -> "录音中 · 松手发送"
        retryAvailable -> "长按重试发送"
        modelLoading -> "语音模型加载中…"
        !modelReady && modelError != null -> "语音模型加载失败"
        !modelReady -> "语音模型未就绪"
        !cloudAiConfigured -> "先在设置配置 AI"
        !imageAvailable -> "请重新框选目标"
        else -> "长按询问 AI"
    }
    Surface(
        modifier = Modifier
            .fillMaxWidth()
            .height(38.dp)
            .pointerInput(enabled) {
                if (!enabled) return@pointerInput
                detectDragGesturesAfterLongPress(
                    onDragStart = {
                        accumulatedY = 0f
                        cancelReady = false
                        onHoldStart()
                    },
                    onDrag = { change, dragAmount ->
                        change.consume()
                        accumulatedY += dragAmount.y
                        cancelReady = accumulatedY <= -cancelDistance
                        onDragChanged(accumulatedY)
                    },
                    onDragEnd = {
                        if (cancelReady) onCancel() else onRelease()
                        accumulatedY = 0f
                        cancelReady = false
                    },
                    onDragCancel = {
                        onCancel()
                        accumulatedY = 0f
                        cancelReady = false
                    },
                )
            },
        shape = RoundedCornerShape(12.dp),
        color = when {
            cancelReady -> MaterialTheme.colorScheme.errorContainer
            enabled -> MaterialTheme.colorScheme.primaryContainer
            else -> MaterialTheme.colorScheme.surfaceVariant
        },
    ) {
        Box(contentAlignment = Alignment.Center) {
            Text(
                text = label,
                style = MaterialTheme.typography.labelMedium,
                color = when {
                    cancelReady -> MaterialTheme.colorScheme.onErrorContainer
                    enabled -> MaterialTheme.colorScheme.onPrimaryContainer
                    else -> MaterialTheme.colorScheme.onSurfaceVariant
                },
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
