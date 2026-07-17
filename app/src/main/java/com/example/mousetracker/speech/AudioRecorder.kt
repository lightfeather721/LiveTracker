package com.example.mousetracker.speech

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import androidx.core.content.ContextCompat

/** Owns one 16 kHz mono PCM capture session and reuses its sample buffers. */
internal class AudioRecorder(private val context: Context) {
    internal class Capture(
        val recorder: AudioRecord,
        val shortBuffer: ShortArray,
        val floatBuffer: FloatArray,
    )

    @Suppress("MissingPermission")
    fun start(): Capture {
        check(
            ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) ==
                PackageManager.PERMISSION_GRANTED,
        ) { "需要麦克风权限才能使用语音输入" }

        val minimumBytes = AudioRecord.getMinBufferSize(
            SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
        )
        check(minimumBytes > 0) { "设备不支持 16 kHz 单声道录音" }

        val recorder = AudioRecord(
            MediaRecorder.AudioSource.VOICE_RECOGNITION,
            SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
            maxOf(minimumBytes * 2, CHUNK_SAMPLES * 4),
        )
        if (recorder.state != AudioRecord.STATE_INITIALIZED) {
            recorder.release()
            error("麦克风录音器初始化失败")
        }

        runCatching { recorder.startRecording() }
            .getOrElse { error ->
                recorder.release()
                throw IllegalStateException("无法启动麦克风：${error.message ?: "未知错误"}", error)
            }
        if (recorder.recordingState != AudioRecord.RECORDSTATE_RECORDING) {
            recorder.release()
            error("麦克风正被其他应用占用")
        }
        return Capture(
            recorder = recorder,
            shortBuffer = ShortArray(CHUNK_SAMPLES),
            floatBuffer = FloatArray(CHUNK_SAMPLES),
        )
    }

    /** Returns a complete reusable 100 ms chunk, or 0 after capture has stopped. */
    fun readChunk(capture: Capture, keepReading: () -> Boolean): Int {
        var offset = 0
        while (offset < capture.shortBuffer.size && keepReading()) {
            val count = capture.recorder.read(
                capture.shortBuffer,
                offset,
                capture.shortBuffer.size - offset,
                AudioRecord.READ_BLOCKING,
            )
            when {
                count > 0 -> offset += count
                !keepReading() -> return 0
                count == AudioRecord.ERROR_DEAD_OBJECT -> error("麦克风连接已断开")
                count == AudioRecord.ERROR_INVALID_OPERATION -> error("麦克风当前不可用")
                count == AudioRecord.ERROR_BAD_VALUE -> error("麦克风缓冲区配置无效")
                else -> error("麦克风读取失败（$count）")
            }
        }
        if (offset != capture.shortBuffer.size) return 0
        for (index in capture.shortBuffer.indices) {
            capture.floatBuffer[index] = capture.shortBuffer[index] / 32768.0f
        }
        return offset
    }

    fun stopAndRelease(capture: Capture) {
        runCatching {
            if (capture.recorder.recordingState == AudioRecord.RECORDSTATE_RECORDING) {
                capture.recorder.stop()
            }
        }
        capture.recorder.release()
    }

    fun requestStop(capture: Capture) {
        runCatching {
            if (capture.recorder.recordingState == AudioRecord.RECORDSTATE_RECORDING) {
                capture.recorder.stop()
            }
        }
    }

    companion object {
        const val SAMPLE_RATE = 16_000
        private const val CHUNK_SAMPLES = 1_600
    }
}
