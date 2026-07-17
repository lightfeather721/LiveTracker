package com.example.mousetracker.speech

import kotlinx.coroutines.flow.StateFlow

interface StreamingSpeechRecognizer {
    val state: StateFlow<SpeechRecognitionState>

    suspend fun initialize()

    suspend fun start()

    suspend fun stopAndGetFinalText(): String

    suspend fun cancel()

    fun setCancelPending(pending: Boolean)

    fun release()
}
