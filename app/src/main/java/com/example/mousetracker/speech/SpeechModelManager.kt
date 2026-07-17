package com.example.mousetracker.speech

import android.content.Context
import com.k2fsa.sherpa.onnx.EndpointConfig
import com.k2fsa.sherpa.onnx.EndpointRule
import com.k2fsa.sherpa.onnx.FeatureConfig
import com.k2fsa.sherpa.onnx.OnlineModelConfig
import com.k2fsa.sherpa.onnx.OnlineRecognizer
import com.k2fsa.sherpa.onnx.OnlineRecognizerConfig
import com.k2fsa.sherpa.onnx.OnlineTransducerModelConfig

internal object SpeechModelManager {
    const val MODEL_DIRECTORY =
        "sherpa-onnx-streaming-zipformer-small-bilingual-zh-en-2023-02-16"
    private const val ENCODER = "encoder-epoch-99-avg-1.int8.onnx"
    private const val DECODER = "decoder-epoch-99-avg-1.onnx"
    private const val JOINER = "joiner-epoch-99-avg-1.int8.onnx"
    private const val TOKENS = "tokens.txt"

    fun createRecognizer(context: Context): OnlineRecognizer {
        verifyAssets(context)
        val config = OnlineRecognizerConfig(
            featConfig = FeatureConfig(
                sampleRate = AudioRecorder.SAMPLE_RATE,
                featureDim = 80,
            ),
            modelConfig = OnlineModelConfig(
                transducer = OnlineTransducerModelConfig(
                    encoder = "$MODEL_DIRECTORY/$ENCODER",
                    decoder = "$MODEL_DIRECTORY/$DECODER",
                    joiner = "$MODEL_DIRECTORY/$JOINER",
                ),
                tokens = "$MODEL_DIRECTORY/$TOKENS",
                numThreads = 2,
                debug = false,
                provider = "cpu",
                modelType = "zipformer",
            ),
            endpointConfig = EndpointConfig(
                rule1 = EndpointRule(false, 2.4f, 0f),
                rule2 = EndpointRule(true, 1.2f, 0f),
                rule3 = EndpointRule(false, 0f, 20f),
            ),
            enableEndpoint = true,
            decodingMethod = "greedy_search",
        )
        return OnlineRecognizer(context.assets, config)
    }

    private fun verifyAssets(context: Context) {
        listOf(ENCODER, DECODER, JOINER, TOKENS).forEach { fileName ->
            context.assets.open("$MODEL_DIRECTORY/$fileName").use { input ->
                check(input.read() >= 0) { "语音模型文件为空：$fileName" }
            }
        }
    }
}
