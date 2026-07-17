package com.example.mousetracker.ai

import android.graphics.Bitmap
import android.os.Handler
import android.os.Looper
import android.util.Base64
import java.io.ByteArrayOutputStream
import java.net.URL
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import okhttp3.ResponseBody
import org.json.JSONArray
import org.json.JSONObject

/** Calls an OpenAI-compatible chat-completions endpoint with text and an image data URL. */
class AiVisionClient : AutoCloseable {
    private val executor = Executors.newSingleThreadExecutor()
    private val mainHandler = Handler(Looper.getMainLooper())
    private val httpClient = OkHttpClient.Builder()
        .connectTimeout(30, TimeUnit.SECONDS)
        .readTimeout(0, TimeUnit.MILLISECONDS)
        .writeTimeout(60, TimeUnit.SECONDS)
        .followRedirects(true)
        .followSslRedirects(true)
        .build()
    @Volatile private var closed = false

    fun ask(
        apiUrl: String,
        apiKey: String,
        model: String,
        userPrompt: String,
        image: Bitmap,
        onComplete: (Result<String>) -> Unit,
    ) {
        executor.execute {
            val result = runCatching {
                request(
                    apiUrl = apiUrl.trim(),
                    apiKey = apiKey.trim(),
                    model = model.trim(),
                    userPrompt = userPrompt.trim(),
                    imageDataUrl = encodeImage(image),
                )
            }
            if (!image.isRecycled) image.recycle()
            mainHandler.post {
                if (!closed) onComplete(result)
            }
        }
    }

    private fun request(
        apiUrl: String,
        apiKey: String,
        model: String,
        userPrompt: String,
        imageDataUrl: String,
    ): String {
        require(apiUrl.isNotBlank()) { "请先填写 API 地址" }
        require(apiKey.isNotBlank()) { "请先填写 API 密钥" }
        require(model.isNotBlank()) { "请先填写模型名称" }
        require(userPrompt.isNotBlank()) { "语音识别文字为空" }
        val urls = resolveChatCompletionsUrls(apiUrl)

        val content = JSONArray()
            .put(
                JSONObject()
                    .put("type", "text")
                    .put("text", userPrompt),
            )
            .put(
                JSONObject()
                    .put("type", "image_url")
                    .put("image_url", JSONObject().put("url", imageDataUrl)),
            )
        val messages = JSONArray()
            .put(
                JSONObject()
                    .put("role", "system")
                    .put(
                        "content",
                        "你是实时视觉助手。理解用户的问题并结合图片主体，用一句自然、简洁的中文直接回答。" +
                            "优先说明物体是什么、主体颜色或用途；不要描述分析过程，也不要使用列表。" +
                            "回答正文不得超过27个字，标点也计入字数；只输出答案，不要解释。",
                    ),
            )
            .put(JSONObject().put("role", "user").put("content", content))
        val body = JSONObject()
            .put("model", model)
            .put("stream", true)
            .put("messages", messages)
            .toString()

        var lastRoutingFailure = ""
        urls.forEachIndexed { index, url ->
            val request = Request.Builder()
                .url(url)
                .header("Authorization", "Bearer $apiKey")
                .header("Accept", "text/event-stream")
                .post(body.toRequestBody(JSON_MEDIA_TYPE))
                .build()
            httpClient.newCall(request).execute().use { response ->
                if (response.isSuccessful) {
                    val responseBody = response.body ?: error("API 响应内容为空")
                    return if (
                        response.header("Content-Type")
                            .orEmpty()
                            .contains("text/event-stream", ignoreCase = true)
                    ) {
                        parseSseAnswer(responseBody)
                    } else {
                        parseAnswer(responseBody.string())
                    }
                }
                val responseText = response.body?.string().orEmpty()
                val detail = parseErrorMessage(responseText)
                val canRetryRoute = response.code == 404 || response.code == 405
                if (canRetryRoute && index < urls.lastIndex) {
                    lastRoutingFailure = "HTTP ${response.code}：$url"
                    return@use
                }
                val routeHint = if (canRetryRoute) {
                    "；已尝试：${urls.joinToString()}"
                } else {
                    ""
                }
                error(
                    detail.ifBlank {
                        "API 请求失败（HTTP ${response.code}）$routeHint"
                    },
                )
            }
        }
        error("API 路由不可用：$lastRoutingFailure；已尝试：${urls.joinToString()}")
    }

    private fun parseSseAnswer(responseBody: ResponseBody): String {
        val answer = buildString {
            val source = responseBody.source()
            while (!source.exhausted()) {
                val line = source.readUtf8Line() ?: break
                if (!line.startsWith("data:")) continue
                val payload = line.removePrefix("data:").trim()
                if (payload == "[DONE]") break
                if (payload.isBlank()) continue
                val event = JSONObject(payload)
                event.optJSONObject("error")?.let { error ->
                    throw IllegalStateException(error.optString("message", "AI 流式响应失败"))
                }
                val delta = event
                    .optJSONArray("choices")
                    ?.optJSONObject(0)
                    ?.optJSONObject("delta")
                    ?.optString("content")
                    .orEmpty()
                if (delta.isNotEmpty()) append(delta)
            }
        }.trim()
        check(answer.isNotBlank()) { "AI 流式响应中没有回答文字" }
        return limitAnswerLength(answer)
    }

    private fun parseAnswer(response: String): String {
        val choice = JSONObject(response).optJSONArray("choices")?.optJSONObject(0)
            ?: error("API 响应中没有 choices")
        val message = choice.optJSONObject("message")
        val content = message?.opt("content")
        val answer = when (content) {
            is String -> content
            is JSONArray -> buildString {
                for (index in 0 until content.length()) {
                    val part = content.optJSONObject(index)?.optString("text").orEmpty()
                    if (part.isNotBlank()) append(part)
                }
            }
            else -> choice.optString("text")
        }.trim()
        check(answer.isNotBlank()) { "AI 返回了空回答" }
        return limitAnswerLength(answer)
    }

    /** Enforces the UI limit even when a compatible provider ignores the system prompt. */
    private fun limitAnswerLength(value: String): String {
        val clean = value.trim()
        if (clean.codePointCount(0, clean.length) <= MAX_AI_ANSWER_CODE_POINTS) return clean
        val endIndex = clean.offsetByCodePoints(0, MAX_AI_ANSWER_CODE_POINTS)
        return clean.substring(0, endIndex)
    }

    private fun parseErrorMessage(response: String): String = runCatching {
        val json = JSONObject(response)
        json.optJSONObject("error")?.optString("message")
            .orEmpty()
            .ifBlank { json.optString("message") }
    }.getOrDefault("")

    /** Mirrors OliveChat's base-url + chat/completions route and adds a narrow fallback. */
    private fun resolveChatCompletionsUrls(value: String): List<URL> {
        val original = URL(value.trim())
        require(original.protocol == "https" || original.protocol == "http") {
            "API 地址必须以 http:// 或 https:// 开头"
        }
        val path = original.path.orEmpty().trimEnd('/')
        val endpointPaths = linkedSetOf<String>()
        when {
            path.endsWith("/chat/completions", ignoreCase = true) -> endpointPaths += path
            path.isBlank() -> endpointPaths += "/v1/chat/completions"
            else -> {
                val v1 = Regex("/v1(?=/|$)", RegexOption.IGNORE_CASE).find(path)
                if (v1 != null) {
                    endpointPaths += path.substring(0, v1.range.last + 1) + "/chat/completions"
                } else {
                    endpointPaths += "$path/chat/completions"
                }
            }
        }
        endpointPaths += "/v1/chat/completions"
        return endpointPaths.take(2).map { endpointPath ->
            val file = buildString {
                append(endpointPath)
                original.query?.takeIf { it.isNotBlank() }?.let { query ->
                    append('?')
                    append(query)
                }
            }
            URL(original.protocol, original.host, original.port, file)
        }
    }

    private fun encodeImage(source: Bitmap): String {
        val longest = maxOf(source.width, source.height)
        val scale = minOf(1f, MAX_IMAGE_EDGE.toFloat() / longest.toFloat())
        val scaled = if (scale < 1f) {
            Bitmap.createScaledBitmap(
                source,
                (source.width * scale).toInt().coerceAtLeast(1),
                (source.height * scale).toInt().coerceAtLeast(1),
                true,
            )
        } else {
            source
        }
        val bytes = ByteArrayOutputStream().use { output ->
            check(scaled.compress(Bitmap.CompressFormat.JPEG, 88, output)) { "无法编码框选图片" }
            output.toByteArray()
        }
        if (scaled !== source && !scaled.isRecycled) scaled.recycle()
        return "data:image/jpeg;base64,${Base64.encodeToString(bytes, Base64.NO_WRAP)}"
    }

    override fun close() {
        closed = true
        httpClient.dispatcher.cancelAll()
        httpClient.connectionPool.evictAll()
        httpClient.dispatcher.executorService.shutdownNow()
        executor.shutdownNow()
    }

    private companion object {
        const val MAX_AI_ANSWER_CODE_POINTS = 27
        const val MAX_IMAGE_EDGE = 1024
        val JSON_MEDIA_TYPE = "application/json; charset=utf-8".toMediaType()
    }
}
