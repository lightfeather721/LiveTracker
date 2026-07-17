package com.example.mousetracker.speech

import android.content.Context
import android.os.SystemClock
import com.k2fsa.sherpa.onnx.OnlineRecognizer
import com.k2fsa.sherpa.onnx.OnlineStream
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.sqrt
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext

class SherpaStreamingRecognizer(context: Context) : StreamingSpeechRecognizer {
    private val appContext = context.applicationContext
    private val audioRecorder = AudioRecorder(appContext)
    private val workerScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val operationMutex = Mutex()
    private val sessionCounter = AtomicLong(0L)
    private val releaseLock = Any()

    private val mutableState = MutableStateFlow(SpeechRecognitionState())
    override val state: StateFlow<SpeechRecognitionState> = mutableState.asStateFlow()

    private var recognizer: OnlineRecognizer? = null
    private var activeSession: SpeechSession? = null
    @Volatile private var released = false

    override suspend fun initialize() {
        operationMutex.withLock {
            if (released || recognizer != null) return
            mutableState.update {
                it.copy(isModelLoading = true, errorMessage = null)
            }
            runCatching {
                withContext(Dispatchers.Default) {
                    SpeechModelManager.createRecognizer(appContext)
                }
            }.onSuccess { loadedRecognizer ->
                if (released) {
                    loadedRecognizer.release()
                } else {
                    recognizer = loadedRecognizer
                    mutableState.value = SpeechRecognitionState(isModelReady = true)
                }
            }.onFailure { error ->
                mutableState.value = SpeechRecognitionState(
                    errorMessage = "语音模型加载失败：${error.message ?: "未知错误"}",
                )
            }
        }
    }

    override suspend fun start() {
        operationMutex.withLock {
            check(!released) { "语音识别器已释放" }
            val onlineRecognizer = recognizer ?: error("语音模型尚未加载完成")
            if (activeSession != null) return

            val stream = onlineRecognizer.createStream()
            val capture = runCatching { audioRecorder.start() }
                .getOrElse { error ->
                    stream.release()
                    mutableState.update {
                        it.copy(
                            isRecording = false,
                            errorMessage = error.message ?: "无法启动麦克风",
                        )
                    }
                    throw error
                }
            val session = SpeechSession(
                id = sessionCounter.incrementAndGet(),
                stream = stream,
                capture = capture,
                startedAtMillis = SystemClock.elapsedRealtime(),
            )
            activeSession = session
            mutableState.value = SpeechRecognitionState(
                isModelReady = true,
                isRecording = true,
            )
            session.job = workerScope.launch { captureLoop(session, onlineRecognizer) }
        }
    }

    override suspend fun stopAndGetFinalText(): String = operationMutex.withLock {
        val session = activeSession ?: return@withLock state.value.displayText.trim()
        stopCapture(session)
        session.job?.join()

        session.failure?.let { failure ->
            releaseSession(session)
            activeSession = null
            throw failure
        }

        val onlineRecognizer = recognizer ?: run {
            releaseSession(session)
            activeSession = null
            error("语音识别器不可用")
        }
        runCatching {
            session.stream.acceptWaveform(TRAILING_SILENCE, AudioRecorder.SAMPLE_RATE)
            session.stream.inputFinished()
            while (onlineRecognizer.isReady(session.stream)) {
                onlineRecognizer.decode(session.stream)
            }
            session.partialText = onlineRecognizer.getResult(session.stream).text.trim()
        }.onFailure { error ->
            releaseSession(session)
            activeSession = null
            mutableState.update {
                it.copy(isRecording = false, errorMessage = "语音解码失败：${error.message ?: "未知错误"}")
            }
            throw error
        }

        val finalText = mergeText(session.committedText, session.partialText).trim()
        releaseSession(session)
        activeSession = null
        mutableState.value = SpeechRecognitionState(
            isModelReady = true,
            committedText = finalText,
            displayText = finalText,
        )
        finalText
    }

    override suspend fun cancel() {
        operationMutex.withLock {
            val session = activeSession
            if (session != null) {
                session.cancelled.set(true)
                stopCapture(session)
                session.job?.join()
                releaseSession(session)
                activeSession = null
            }
            mutableState.value = SpeechRecognitionState(
                isModelReady = recognizer != null && !released,
            )
        }
    }

    override fun setCancelPending(pending: Boolean) {
        mutableState.update { current ->
            if (current.isRecording) current.copy(isCancelPending = pending) else current
        }
    }

    private fun captureLoop(session: SpeechSession, onlineRecognizer: OnlineRecognizer) {
        try {
            while (session.running.get() && !session.cancelled.get()) {
                val count = audioRecorder.readChunk(session.capture) {
                    session.running.get() && !session.cancelled.get()
                }
                if (count == 0) break

                session.stream.acceptWaveform(
                    samples = session.capture.floatBuffer,
                    sampleRate = AudioRecorder.SAMPLE_RATE,
                )
                while (onlineRecognizer.isReady(session.stream)) {
                    onlineRecognizer.decode(session.stream)
                }
                session.partialText = onlineRecognizer.getResult(session.stream).text.trim()
                val endpoint = onlineRecognizer.isEndpoint(session.stream)
                if (endpoint) {
                    session.committedText = mergeText(
                        session.committedText,
                        session.partialText,
                    )
                    session.partialText = ""
                    onlineRecognizer.reset(session.stream)
                }
                publishProgress(session, force = endpoint)
            }
        } catch (error: Throwable) {
            if (!session.cancelled.get() && session.running.get()) {
                session.failure = error
                mutableState.update {
                    it.copy(
                        isRecording = false,
                        audioLevel = 0f,
                        errorMessage = "实时语音识别失败：${error.message ?: "未知错误"}",
                    )
                }
            }
        } finally {
            session.running.set(false)
            audioRecorder.stopAndRelease(session.capture)
        }
    }

    private fun publishProgress(session: SpeechSession, force: Boolean) {
        if (activeSession?.id != session.id || session.cancelled.get()) return
        val now = SystemClock.elapsedRealtime()
        if (!force && now - session.lastUiUpdateMillis < UI_UPDATE_INTERVAL_MILLIS) return
        session.lastUiUpdateMillis = now
        val display = mergeText(session.committedText, session.partialText)
        mutableState.update { current ->
            current.copy(
                isRecording = true,
                committedText = session.committedText,
                partialText = session.partialText,
                displayText = display,
                audioLevel = calculateAudioLevel(session.capture.floatBuffer),
                durationMillis = now - session.startedAtMillis,
                errorMessage = null,
            )
        }
    }

    private fun stopCapture(session: SpeechSession) {
        session.running.set(false)
        audioRecorder.requestStop(session.capture)
    }

    private fun releaseSession(session: SpeechSession) {
        runCatching { session.stream.release() }
    }

    override fun release() {
        synchronized(releaseLock) {
            if (released) return
            released = true
        }
        activeSession?.let { session ->
            session.cancelled.set(true)
            stopCapture(session)
        }
        workerScope.launch {
            operationMutex.withLock {
                val session = activeSession
                session?.job?.join()
                if (session != null) releaseSession(session)
                activeSession = null
                recognizer?.release()
                recognizer = null
                mutableState.value = SpeechRecognitionState()
            }
            workerScope.cancel()
        }
    }

    private data class SpeechSession(
        val id: Long,
        val stream: OnlineStream,
        val capture: AudioRecorder.Capture,
        val startedAtMillis: Long,
        val running: AtomicBoolean = AtomicBoolean(true),
        val cancelled: AtomicBoolean = AtomicBoolean(false),
        var committedText: String = "",
        var partialText: String = "",
        var lastUiUpdateMillis: Long = 0L,
        var failure: Throwable? = null,
        var job: Job? = null,
    )

    private companion object {
        const val UI_UPDATE_INTERVAL_MILLIS = 125L
        val TRAILING_SILENCE = FloatArray(4_800)

        fun calculateAudioLevel(samples: FloatArray): Float {
            var squaredSum = 0.0
            for (sample in samples) squaredSum += sample * sample
            return (sqrt(squaredSum / samples.size) * 4.0).toFloat().coerceIn(0f, 1f)
        }

        fun mergeText(committed: String, next: String): String {
            val left = committed.trim()
            val right = next.trim()
            if (left.isEmpty()) return right
            if (right.isEmpty()) return left
            val needsSpace = left.last().isAsciiWordCharacter() && right.first().isAsciiWordCharacter()
            return if (needsSpace) "$left $right" else left + right
        }

        fun Char.isAsciiWordCharacter(): Boolean =
            this in 'a'..'z' || this in 'A'..'Z' || this in '0'..'9'
    }
}
