package com.example.mousetracker.recognition

import android.app.Service
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.Binder
import android.os.Build
import android.os.Bundle
import android.os.IBinder
import android.os.ResultReceiver
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.genai.llminference.GraphOptions
import com.google.mediapipe.tasks.genai.llminference.LlmInference
import com.google.mediapipe.tasks.genai.llminference.LlmInferenceSession
import java.io.File
import java.util.concurrent.ExecutionException
import java.util.concurrent.Executors

/** Keeps one Gemma engine alive in the private :recognition process. */
class LocalRecognitionService : Service() {
    private val binder = Binder()
    private val executor = Executors.newSingleThreadExecutor()
    private var inference: LlmInference? = null
    private var loadedBackend: InferenceBackend? = null

    override fun onBind(intent: Intent?): IBinder = binder

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val backend = InferenceBackend.fromWire(intent?.getStringExtra(EXTRA_BACKEND))
        val receiver = intent?.resultReceiver(EXTRA_RECEIVER)
        if (intent == null || receiver == null) {
            stopSelf(startId)
            return START_NOT_STICKY
        }
        if (intent.action == ACTION_PREPARE) {
            val forceReload = intent.getBooleanExtra(EXTRA_FORCE_RELOAD, false)
            executor.execute {
                val bundle = Bundle()
                runCatching {
                    val modelFile = requireModelFile()
                    if (forceReload) closeInference()
                    getOrCreateInference(modelFile, backend)
                }.onFailure { error ->
                    bundle.putString(RESULT_ERROR, error.readableMessage().take(160))
                }
                receiver.send(0, bundle)
                stopSelf(startId)
            }
            return START_NOT_STICKY
        }

        val imagePath = intent.getStringExtra(EXTRA_IMAGE_PATH)
        if (imagePath == null) {
            receiver.send(0, Bundle().apply { putString(RESULT_ERROR, "没有收到识别图像") })
            stopSelf(startId)
            return START_NOT_STICKY
        }
        executor.execute {
            val bundle = Bundle()
            runCatching { runInference(imagePath, backend) }
                .onSuccess { bundle.putString(RESULT_RESPONSE, it) }
                .onFailure { error ->
                    bundle.putString(
                        RESULT_ERROR,
                        error.readableMessage().take(160),
                    )
                }
            receiver.send(0, bundle)
            File(imagePath).delete()
            stopSelf(startId)
        }
        return START_NOT_STICKY
    }

    override fun onDestroy() {
        executor.execute { closeInference() }
        executor.shutdown()
        super.onDestroy()
    }

    private fun runInference(imagePath: String, backend: InferenceBackend): String {
        val modelFile = requireModelFile()
        val engine = getOrCreateInference(modelFile, backend)
        val decoded = requireNotNull(BitmapFactory.decodeFile(imagePath)) { "无法读取识别图像" }
        val bitmap = if (decoded.config == Bitmap.Config.ARGB_8888 && !decoded.isHardwareBacked()) {
            decoded
        } else {
            decoded.copy(Bitmap.Config.ARGB_8888, false).also { decoded.recycle() }
        }
        try {
            val sessionOptions = LlmInferenceSession.LlmInferenceSessionOptions.builder()
                .setTopK(1)
                .setTopP(1f)
                .setTemperature(0f)
                .setRandomSeed(7)
                .setGraphOptions(
                    GraphOptions.builder()
                        .setEnableVisionModality(true)
                        .setEnableAudioModality(false)
                        .build(),
                )
                .build()
            val session = LlmInferenceSession.createFromOptions(engine, sessionOptions)
            try {
                session.addQueryChunk(PROMPT)
                BitmapImageBuilder(bitmap).build().use(session::addImage)
                return try {
                    session.generateResponseAsync().get()
                } catch (error: ExecutionException) {
                    throw error.cause ?: error
                }
            } finally {
                session.close()
            }
        } finally {
            bitmap.recycle()
        }
    }

    private fun requireModelFile(): File = File(
        getExternalFilesDir("models") ?: File(filesDir, "models"),
        MODEL_FILE_NAME,
    ).also { modelFile ->
        check(modelFile.isFile && modelFile.length() >= MIN_MODEL_BYTES) {
            "请导入完整的 Gemma 3n E2B 模型"
        }
    }

    private fun getOrCreateInference(
        modelFile: File,
        backend: InferenceBackend,
    ): LlmInference {
        inference?.takeIf { loadedBackend == backend }?.let { return it }
        closeInference()
        return LlmInference.createFromOptions(
            applicationContext,
            LlmInference.LlmInferenceOptions.builder()
                .setModelPath(modelFile.absolutePath)
                // MediaPipe counts prompt + image tokens + generated tokens here.
                .setMaxTokens(MAX_CONTEXT_TOKENS)
                .setMaxNumImages(1)
                .setMaxTopK(1)
                .setPreferredBackend(
                    when (backend) {
                        InferenceBackend.CPU -> LlmInference.Backend.CPU
                        InferenceBackend.GPU -> LlmInference.Backend.GPU
                    },
                )
                .build(),
        ).also {
            inference = it
            loadedBackend = backend
        }
    }

    private fun closeInference() {
        inference?.close()
        inference = null
        loadedBackend = null
    }

    private fun Bitmap.isHardwareBacked(): Boolean =
        Build.VERSION.SDK_INT >= Build.VERSION_CODES.O && config == Bitmap.Config.HARDWARE

    private fun Throwable.readableMessage(): String = when (this) {
        is OutOfMemoryError -> "设备内存不足，无法完成本地识别"
        is IllegalArgumentException, is IllegalStateException -> message ?: "模型不可用"
        else -> message ?: "本地模型没有完成请求"
    }

    @Suppress("DEPRECATION")
    private fun Intent.resultReceiver(key: String): ResultReceiver? =
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            getParcelableExtra(key, ResultReceiver::class.java)
        } else {
            getParcelableExtra(key)
        }

    companion object {
        const val ACTION_PREPARE = "com.example.mousetracker.action.PREPARE_MODEL"
        const val ACTION_RECOGNIZE = "com.example.mousetracker.action.RECOGNIZE"
        const val EXTRA_REQUEST_ID = "recognition_request_id"
        const val EXTRA_IMAGE_PATH = "recognition_image_path"
        const val EXTRA_BACKEND = "recognition_backend"
        const val EXTRA_FORCE_RELOAD = "recognition_force_reload"
        const val EXTRA_RECEIVER = "recognition_receiver"
        const val RESULT_RESPONSE = "recognition_response"
        const val RESULT_ERROR = "recognition_error"
        private const val MODEL_FILE_NAME = "gemma-3n-E2B-it-int4.task"
        private const val MIN_MODEL_BYTES = 2_000_000_000L
        private const val MAX_CONTEXT_TOKENS = 384
        private const val PROMPT =
            "识别青色矩形框内的单个主要物体。只输出简练的中文物体名称，不解释，" +
                "不写完整句子；无法可靠识别时只输出：未知。"
    }
}
