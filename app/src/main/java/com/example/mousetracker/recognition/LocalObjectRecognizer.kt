package com.example.mousetracker.recognition

import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.graphics.Bitmap
import android.graphics.Color
import android.net.Uri
import android.os.Bundle
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.ResultReceiver
import androidx.core.content.ContextCompat
import java.io.File
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.max

enum class InferenceBackend(val wireValue: String, val displayName: String) {
    GPU("gpu", "GPU");

    companion object {
        fun fromWire(value: String?): InferenceBackend =
            entries.firstOrNull { it.wireValue == value } ?: GPU
    }
}

data class ObjectRecognition(
    val name: String,
    val colorName: String,
    val colorArgb: Int,
    val modelSucceeded: Boolean,
    val detail: String,
)

/**
 * Main-process facade. MediaPipe and Gemma run in the private :recognition process,
 * so a native or GPU driver failure does not terminate CameraX and the Compose UI.
 */
class LocalObjectRecognizer(
    context: Context,
) : AutoCloseable {
    private val context = context.applicationContext
    private val executor = Executors.newSingleThreadExecutor()
    private val mainHandler = Handler(Looper.getMainLooper())
    private val nextRequestId = AtomicLong(0)
    private val pending = ConcurrentHashMap<Long, PendingRequest>()
    private val pendingPreparations = ConcurrentHashMap<Long, PendingPreparation>()
    @Volatile private var preferredBackend = InferenceBackend.GPU
    @Volatile private var closed = false
    private var serviceBound = false

    private data class DominantColor(val argb: Int, val name: String)

    private data class PendingRequest(
        val dominant: DominantColor,
        val backend: InferenceBackend,
        val imageFile: File,
        val timeout: Runnable,
        val callback: (ObjectRecognition) -> Unit,
    )

    private data class PendingPreparation(
        val backend: InferenceBackend,
        val timeout: Runnable,
        val callback: (Result<Unit>) -> Unit,
    )

    private val serviceConnection = object : ServiceConnection {
        override fun onServiceConnected(name: ComponentName?, service: IBinder?) {
            serviceBound = true
        }

        override fun onServiceDisconnected(name: ComponentName?) {
            serviceBound = false
            handleServiceExit("识别进程异常退出，预览与跟踪仍可继续")
        }

        override fun onBindingDied(name: ComponentName?) {
            serviceBound = false
            handleServiceExit("识别进程已重新启动，预览与跟踪仍可继续")
        }
    }

    init {
        runCatching {
            serviceBound = context.bindService(
                Intent(context, LocalRecognitionService::class.java),
                serviceConnection,
                Context.BIND_AUTO_CREATE,
            )
        }
    }

    fun setBackend(backend: InferenceBackend) {
        preferredBackend = backend
    }

    /** Completes only after the selected MediaPipe backend has loaded the model. */
    fun prepareBackend(
        backend: InferenceBackend,
        forceReload: Boolean = false,
        onComplete: (Result<Unit>) -> Unit,
    ) {
        preferredBackend = backend
        if (!hasModel()) {
            dispatch { onComplete(Result.failure(IllegalStateException("请先导入完整模型"))) }
            return
        }
        val requestId = nextRequestId.incrementAndGet()
        dispatch {
            if (closed) {
                onComplete(Result.failure(IllegalStateException("识别服务已关闭")))
                return@dispatch
            }
            val timeout = Runnable {
                completePreparation(requestId, "加载 ${backend.displayName} 模型超时")
            }
            pendingPreparations[requestId] = PendingPreparation(backend, timeout, onComplete)
            mainHandler.postDelayed(timeout, PREPARATION_TIMEOUT_MS)
            val receiver = object : ResultReceiver(mainHandler) {
                override fun onReceiveResult(resultCode: Int, resultData: Bundle?) {
                    completePreparation(
                        requestId,
                        resultData?.getString(LocalRecognitionService.RESULT_ERROR),
                    )
                }
            }
            val intent = Intent(context, LocalRecognitionService::class.java)
                .setAction(LocalRecognitionService.ACTION_PREPARE)
                .putExtra(LocalRecognitionService.EXTRA_REQUEST_ID, requestId)
                .putExtra(LocalRecognitionService.EXTRA_BACKEND, backend.wireValue)
                .putExtra(LocalRecognitionService.EXTRA_FORCE_RELOAD, forceReload)
                .putExtra(LocalRecognitionService.EXTRA_RECEIVER, receiver)
            runCatching { context.startService(intent) }
                .onFailure { completePreparation(requestId, "无法启动本地识别服务") }
        }
    }

    fun modelFile(): File = File(
        context.getExternalFilesDir("models") ?: File(context.filesDir, "models"),
        MODEL_FILE_NAME,
    )

    fun hasModel(): Boolean = modelFile().let { it.isFile && it.length() >= MIN_MODEL_BYTES }

    fun importModel(uri: Uri, onComplete: (Result<File>) -> Unit) {
        executor.execute {
            val result = runCatching {
                val target = modelFile()
                target.parentFile?.mkdirs()
                val temporary = File(target.parentFile, "$MODEL_FILE_NAME.importing")
                context.contentResolver.openInputStream(uri).use { input ->
                    requireNotNull(input) { "无法读取所选模型文件" }
                    temporary.outputStream().buffered(COPY_BUFFER_BYTES).use { output ->
                        input.copyTo(output, COPY_BUFFER_BYTES)
                    }
                }
                require(temporary.length() >= MIN_MODEL_BYTES) {
                    "请选择完整的 Gemma 3n E2B .task 模型"
                }
                if (target.exists() && !target.delete()) error("无法替换旧模型")
                if (!temporary.renameTo(target)) {
                    temporary.copyTo(target, overwrite = true)
                    temporary.delete()
                }
                target
            }
            dispatch { onComplete(result) }
        }
    }

    /** Sends the exact selection-time frame to Gemma and uses the crop only for color. */
    fun recognize(
        frame: Bitmap,
        colorCrop: Bitmap,
        onComplete: (ObjectRecognition) -> Unit,
    ) {
        executor.execute {
            val dominant = try {
                dominantColor(colorCrop)
            } finally {
                colorCrop.recycleSafely()
            }
            if (closed) {
                frame.recycleSafely()
                return@execute
            }
            if (!hasModel()) {
                frame.recycleSafely()
                dispatch {
                    onComplete(
                        fallback(dominant, "请先导入 $MODEL_FILE_NAME"),
                    )
                }
                return@execute
            }

            val backend = preferredBackend
            val requestId = nextRequestId.incrementAndGet()
            val imageFile = File(context.cacheDir, "recognition/$requestId.jpg")
            val preparation = runCatching {
                imageFile.parentFile?.mkdirs()
                imageFile.outputStream().buffered().use { output ->
                    check(frame.compress(Bitmap.CompressFormat.JPEG, 95, output)) {
                        "无法保存识别图像"
                    }
                }
            }
            frame.recycleSafely()
            if (preparation.isFailure) {
                imageFile.delete()
                dispatch { onComplete(fallback(dominant, "无法准备识别图像")) }
                return@execute
            }

            dispatch {
                if (closed) {
                    imageFile.delete()
                    return@dispatch
                }
                val timeout = Runnable {
                    completeRequest(requestId, response = null, error = "本地识别超时")
                }
                pending[requestId] = PendingRequest(
                    dominant = dominant,
                    backend = backend,
                    imageFile = imageFile,
                    timeout = timeout,
                    callback = onComplete,
                )
                mainHandler.postDelayed(timeout, RECOGNITION_TIMEOUT_MS)
                val receiver = object : ResultReceiver(mainHandler) {
                    override fun onReceiveResult(resultCode: Int, resultData: Bundle?) {
                        completeRequest(
                            requestId = requestId,
                            response = resultData?.getString(LocalRecognitionService.RESULT_RESPONSE),
                            error = resultData?.getString(LocalRecognitionService.RESULT_ERROR),
                        )
                    }
                }
                val intent = Intent(context, LocalRecognitionService::class.java)
                    .setAction(LocalRecognitionService.ACTION_RECOGNIZE)
                    .putExtra(LocalRecognitionService.EXTRA_REQUEST_ID, requestId)
                    .putExtra(LocalRecognitionService.EXTRA_IMAGE_PATH, imageFile.absolutePath)
                    .putExtra(LocalRecognitionService.EXTRA_BACKEND, backend.wireValue)
                    .putExtra(LocalRecognitionService.EXTRA_RECEIVER, receiver)
                runCatching { context.startService(intent) }
                    .onFailure {
                        completeRequest(requestId, null, "无法启动本地识别服务")
                    }
            }
        }
    }

    /** Computes the color label without loading or invoking the Gemma model. */
    fun analyzeColorOnly(
        colorCrop: Bitmap,
        onComplete: (ObjectRecognition) -> Unit,
    ) {
        executor.execute {
            val dominant = try {
                dominantColor(colorCrop)
            } finally {
                colorCrop.recycleSafely()
            }
            if (closed) return@execute
            dispatch {
                onComplete(
                    fallback(dominant, "仅计算主体颜色，物体名称由云端模型识别"),
                )
            }
        }
    }

    override fun close() {
        closed = true
        failAllPending("识别已取消")
        failAllPreparations("模型加载已取消")
        if (serviceBound) {
            runCatching { context.unbindService(serviceConnection) }
            serviceBound = false
        }
        executor.shutdown()
    }

    private fun completeRequest(requestId: Long, response: String?, error: String?) {
        val request = pending.remove(requestId) ?: return
        mainHandler.removeCallbacks(request.timeout)
        request.imageFile.delete()
        request.callback(
            if (response.isNullOrBlank()) {
                fallback(request.dominant, error ?: "图像识别未完成，已保留颜色结果")
            } else {
                parseResponse(response, request.dominant, request.backend)
            },
        )
    }

    private fun completePreparation(requestId: Long, error: String?) {
        val request = pendingPreparations.remove(requestId) ?: return
        mainHandler.removeCallbacks(request.timeout)
        request.callback(
            if (error.isNullOrBlank()) Result.success(Unit)
            else Result.failure(IllegalStateException(error)),
        )
    }

    private fun handleServiceExit(message: String) {
        failAllPending(message)
        failAllPreparations(message)
    }

    private fun failAllPending(message: String) {
        mainHandler.post {
            pending.keys.toList().forEach { requestId ->
                completeRequest(requestId, null, message)
            }
        }
    }

    private fun failAllPreparations(message: String) {
        mainHandler.post {
            pendingPreparations.keys.toList().forEach { requestId ->
                completePreparation(requestId, message)
            }
        }
    }

    private fun fallback(dominant: DominantColor, detail: String) = ObjectRecognition(
        name = UNKNOWN_NAME,
        colorName = dominant.name,
        colorArgb = dominant.argb,
        modelSucceeded = false,
        detail = detail,
    )

    private fun parseResponse(
        response: String,
        dominant: DominantColor,
        backend: InferenceBackend,
    ): ObjectRecognition {
        val candidate = response
            .lineSequence()
            .map(String::trim)
            .firstOrNull { it.isNotBlank() }
            .orEmpty()
            .removePrefix("答案：")
            .removePrefix("答案:")
            .removePrefix("物体：")
            .removePrefix("物体:")
            .trim(' ', '`', '"', '\'', '。', '！', '!', '？', '?', '，', ',', '-', '*')
        val name = candidate
            .takeIf { it.isNotBlank() && it.length <= MAX_NAME_LENGTH }
            ?.takeUnless { value -> UNKNOWN_WORDS.any { value.contains(it, ignoreCase = true) } }
            ?: UNKNOWN_NAME
        return ObjectRecognition(
            name = name,
            colorName = dominant.name,
            colorArgb = dominant.argb,
            modelSucceeded = true,
            detail = "Gemma 3n · ${backend.displayName} 本地识别",
        )
    }

    private fun dominantColor(source: Bitmap): DominantColor {
        val sample = Bitmap.createScaledBitmap(source, 64, 64, true)
        val buckets = Array(15) { Bucket() }
        val hsv = FloatArray(3)
        for (y in 4 until 60) {
            for (x in 4 until 60) {
                val color = sample.getPixel(x, y)
                Color.colorToHSV(color, hsv)
                val bucketIndex = when {
                    hsv[2] < 0.16f -> 12
                    hsv[1] < 0.14f && hsv[2] > 0.86f -> 13
                    hsv[1] < 0.18f -> 14
                    else -> ((hsv[0] / 30f).toInt()).coerceIn(0, 11)
                }
                buckets[bucketIndex].add(color)
            }
        }
        if (sample !== source) sample.recycle()
        val winner = buckets.withIndex().maxByOrNull { it.value.count }
            ?: return DominantColor(Color.GRAY, "灰色")
        val argb = winner.value.averageColor()
        val finalHsv = FloatArray(3).also { Color.colorToHSV(argb, it) }
        return DominantColor(argb, colorName(finalHsv))
    }

    private fun colorName(hsv: FloatArray): String {
        val hue = hsv[0]
        val saturation = hsv[1]
        val value = hsv[2]
        if (value < 0.16f) return "黑色"
        if (saturation < 0.14f && value > 0.86f) return "白色"
        if (saturation < 0.18f) return "灰色"
        if (hue in 15f..45f && value < 0.62f) return "棕色"
        return when {
            hue < 15f || hue >= 345f -> "红色"
            hue < 45f -> "橙色"
            hue < 70f -> "黄色"
            hue < 155f -> "绿色"
            hue < 190f -> "青色"
            hue < 255f -> "蓝色"
            hue < 290f -> "紫色"
            hue < 345f -> "粉色"
            else -> "红色"
        }
    }

    private class Bucket {
        var count = 0
        private var red = 0L
        private var green = 0L
        private var blue = 0L

        fun add(color: Int) {
            count++
            red += Color.red(color)
            green += Color.green(color)
            blue += Color.blue(color)
        }

        fun averageColor(): Int {
            val divisor = max(count, 1).toLong()
            return Color.rgb(
                (red / divisor).toInt(),
                (green / divisor).toInt(),
                (blue / divisor).toInt(),
            )
        }
    }

    private fun dispatch(block: () -> Unit) {
        ContextCompat.getMainExecutor(context).execute(block)
    }

    private fun Bitmap.recycleSafely() {
        if (!isRecycled) recycle()
    }

    private companion object {
        const val MODEL_FILE_NAME = "gemma-3n-E2B-it-int4.task"
        const val UNKNOWN_NAME = "未知"
        const val MIN_MODEL_BYTES = 2_000_000_000L
        const val COPY_BUFFER_BYTES = 8 * 1024 * 1024
        const val RECOGNITION_TIMEOUT_MS = 90_000L
        const val PREPARATION_TIMEOUT_MS = 180_000L
        const val MAX_NAME_LENGTH = 24
        val UNKNOWN_WORDS = listOf("未知", "不知道", "无法识别", "不确定", "unknown")
    }
}
