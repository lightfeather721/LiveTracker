package com.example.mousetracker

import android.app.Application
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.example.mousetracker.speech.SherpaStreamingRecognizer
import com.example.mousetracker.speech.SpeechRecognitionState
import com.example.mousetracker.speech.StreamingSpeechRecognizer
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock

class LiveTrackerViewModel(application: Application) : AndroidViewModel(application) {
    private val speechRecognizer: StreamingSpeechRecognizer =
        SherpaStreamingRecognizer(application)
    private val voiceOperationMutex = Mutex()
    private val releaseMutex = Mutex()
    private val cancelThresholdPx =
        80f * application.resources.displayMetrics.density

    val speechState: StateFlow<SpeechRecognitionState> = speechRecognizer.state

    private val mutableVoiceGestureActive = MutableStateFlow(false)
    val isVoiceGestureActive: StateFlow<Boolean> = mutableVoiceGestureActive.asStateFlow()

    private val mutableVoiceCancelPending = MutableStateFlow(false)
    val isVoiceCancelPending: StateFlow<Boolean> = mutableVoiceCancelPending.asStateFlow()

    init {
        viewModelScope.launch { speechRecognizer.initialize() }
    }

    fun onVoicePressStarted() {
        if (mutableVoiceGestureActive.value || !speechState.value.isModelReady) return
        mutableVoiceGestureActive.value = true
        mutableVoiceCancelPending.value = false
        speechRecognizer.setCancelPending(false)
        viewModelScope.launch {
            voiceOperationMutex.withLock {
                runCatching { speechRecognizer.start() }
                    .onFailure {
                        mutableVoiceGestureActive.value = false
                        mutableVoiceCancelPending.value = false
                    }
            }
        }
    }

    fun onVoiceDragChanged(verticalOffsetPx: Float) {
        if (!mutableVoiceGestureActive.value) return
        val pending = verticalOffsetPx <= -cancelThresholdPx
        mutableVoiceCancelPending.value = pending
        speechRecognizer.setCancelPending(pending)
    }

    fun onVoicePressReleased(
        onFinalText: (String) -> Unit,
        onError: (String) -> Unit,
        onCancelled: () -> Unit = {},
    ) {
        if (!releaseMutex.tryLock()) return
        viewModelScope.launch {
            try {
                var finalText: String? = null
                var errorMessage: String? = null
                var cancelled = false
                var handled = false
                voiceOperationMutex.withLock {
                    if (!mutableVoiceGestureActive.value) return@withLock
                    handled = true
                    if (mutableVoiceCancelPending.value) {
                        cancelled = true
                        speechRecognizer.cancel()
                    } else {
                        runCatching { speechRecognizer.stopAndGetFinalText().trim() }
                            .onSuccess { text -> finalText = text }
                            .onFailure { error ->
                                errorMessage = error.message ?: "语音识别失败"
                            }
                    }
                    mutableVoiceGestureActive.value = false
                    mutableVoiceCancelPending.value = false
                    speechRecognizer.setCancelPending(false)
                }
                when {
                    !handled || cancelled -> onCancelled()
                    errorMessage != null -> onError(errorMessage!!)
                    finalText.isNullOrBlank() -> onError("没有识别到语音")
                    else -> onFinalText(finalText!!)
                }
            } finally {
                releaseMutex.unlock()
            }
        }
    }

    fun onVoiceGestureCancelled() {
        if (!releaseMutex.tryLock()) return
        viewModelScope.launch {
            try {
                voiceOperationMutex.withLock {
                    speechRecognizer.cancel()
                    mutableVoiceGestureActive.value = false
                    mutableVoiceCancelPending.value = false
                }
            } finally {
                releaseMutex.unlock()
            }
        }
    }

    fun cancelVoiceInputForLifecycle() {
        onVoiceGestureCancelled()
    }

    override fun onCleared() {
        speechRecognizer.release()
        super.onCleared()
    }
}
