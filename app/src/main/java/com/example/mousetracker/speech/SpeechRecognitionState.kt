package com.example.mousetracker.speech

data class SpeechRecognitionState(
    val isModelLoading: Boolean = false,
    val isModelReady: Boolean = false,
    val isRecording: Boolean = false,
    val isCancelPending: Boolean = false,
    val committedText: String = "",
    val partialText: String = "",
    val displayText: String = "",
    val audioLevel: Float = 0f,
    val durationMillis: Long = 0L,
    val errorMessage: String? = null,
)
