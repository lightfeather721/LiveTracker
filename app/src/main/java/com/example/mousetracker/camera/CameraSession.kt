package com.example.mousetracker.camera

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.RectF
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.UseCaseGroup
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import com.example.mousetracker.tracking.HybridSingleObjectTracker
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.min
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Rect

enum class TrackingPhase {
    STOPPED,
    SELECTING,
    INITIALIZING,
    TRACKING,
    LOST,
    ERROR,
}

data class SessionUpdate(
    val phase: TrackingPhase,
    val cornersInView: FloatArray = FloatArray(0),
    val confidence: Float = 0f,
    val message: String,
    /** Corner index where the selection-time right edge begins. */
    val attachmentEdgeStartIndex: Int = -1,
)

data class SelectionCapture(
    val annotatedFrame: Bitmap,
    val selectedCrop: Bitmap,
)

/** Owns CameraX Preview + ImageAnalysis and all analyzer-thread tracking state. */
class CameraSession(
    private val context: Context,
    private val lifecycleOwner: LifecycleOwner,
    private val onUpdate: (SessionUpdate) -> Unit,
) : AutoCloseable {
    private val analyzerExecutor = Executors.newSingleThreadExecutor()
    private val tracker = HybridSingleObjectTracker()
    private val pendingSelection = AtomicReference<RectF?>(null)

    private var cameraProvider: ProcessCameraProvider? = null
    private var previewView: PreviewView? = null
    private var analysis: ImageAnalysis? = null
    @Volatile private var running = false
    @Volatile private var trackingActive = false
    @Volatile private var attachmentEdgeStartIndex = -1

    fun attachPreviewView(view: PreviewView) {
        previewView = view
    }

    fun start() {
        if (running) return
        running = true
        dispatch(TrackingPhase.SELECTING, message = "拖动矩形框选一个目标")
        val future = ProcessCameraProvider.getInstance(context)
        future.addListener(
            {
                try {
                    cameraProvider = future.get()
                    val view = previewView
                    if (view == null) {
                        dispatch(TrackingPhase.ERROR, message = "预览控件尚未就绪")
                        running = false
                    } else {
                        view.post { bindUseCases(view) }
                    }
                } catch (error: Exception) {
                    running = false
                    dispatch(TrackingPhase.ERROR, message = "相机启动失败：${error.message}")
                }
            },
            ContextCompat.getMainExecutor(context),
        )
    }

    fun stop() {
        running = false
        trackingActive = false
        attachmentEdgeStartIndex = -1
        pendingSelection.set(null)
        analysis?.clearAnalyzer()
        cameraProvider?.unbindAll()
        analyzerExecutor.execute { tracker.reset() }
        dispatch(TrackingPhase.STOPPED, message = "预览已停止")
    }

    fun select(rectInView: RectF) {
        if (!running) return
        attachmentEdgeStartIndex = -1
        pendingSelection.set(RectF(rectInView))
        dispatch(TrackingPhase.INITIALIZING, message = "正在提取目标特征…")
    }

    /** Captures the exact displayed frame and marks the user's selected object for Gemma. */
    fun captureSelection(rectInView: RectF): SelectionCapture? {
        val source = previewView?.bitmap ?: return null
        val left = rectInView.left.toInt().coerceIn(0, source.width - 1)
        val top = rectInView.top.toInt().coerceIn(0, source.height - 1)
        val right = rectInView.right.toInt().coerceIn(left + 1, source.width)
        val bottom = rectInView.bottom.toInt().coerceIn(top + 1, source.height)
        val cropSource = Bitmap.createBitmap(source, left, top, right - left, bottom - top)
        val cropped = cropSource.copy(Bitmap.Config.ARGB_8888, false)
        if (cropped !== cropSource) cropSource.recycle()
        val longest = maxOf(source.width, source.height)
        val scale = minOf(1f, MODEL_IMAGE_MAX_EDGE.toFloat() / longest.toFloat())
        val scaledFrame = Bitmap.createScaledBitmap(
            source,
            (source.width * scale).toInt().coerceAtLeast(1),
            (source.height * scale).toInt().coerceAtLeast(1),
            true,
        )
        val frame = scaledFrame.copy(Bitmap.Config.ARGB_8888, true)
        if (scaledFrame !== source) scaledFrame.recycle()
        source.recycle()

        val selectedRect = RectF(
            left * scale,
            top * scale,
            right * scale,
            bottom * scale,
        )
        Canvas(frame).drawRect(
            selectedRect,
            Paint(Paint.ANTI_ALIAS_FLAG).apply {
                color = Color.rgb(0x4D, 0xD7, 0xFF)
                style = Paint.Style.STROKE
                strokeWidth = 4f
            },
        )
        return SelectionCapture(frame, cropped)
    }

    /** Captures the object at its current tracked position when voice input begins. */
    fun captureTrackedObject(cornersInView: FloatArray): Bitmap? {
        if (!running || cornersInView.size != 8 || cornersInView.any { !it.isFinite() }) return null
        val source = previewView?.bitmap ?: return null
        if (source.width < 2 || source.height < 2) {
            source.recycle()
            return null
        }
        val left = floor(
            minOf(cornersInView[0], cornersInView[2], cornersInView[4], cornersInView[6]),
        ).toInt().coerceIn(0, source.width - 1)
        val top = floor(
            minOf(cornersInView[1], cornersInView[3], cornersInView[5], cornersInView[7]),
        ).toInt().coerceIn(0, source.height - 1)
        val right = ceil(
            maxOf(cornersInView[0], cornersInView[2], cornersInView[4], cornersInView[6]),
        ).toInt().coerceIn(left + 1, source.width)
        val bottom = ceil(
            maxOf(cornersInView[1], cornersInView[3], cornersInView[5], cornersInView[7]),
        ).toInt().coerceIn(top + 1, source.height)
        val crop = Bitmap.createBitmap(source, left, top, right - left, bottom - top)
        val result = crop.copy(Bitmap.Config.ARGB_8888, false)
        if (crop !== source) crop.recycle()
        source.recycle()
        return result
    }

    override fun close() {
        stop()
        analyzerExecutor.shutdown()
    }

    private fun bindUseCases(view: PreviewView) {
        if (!running) return
        if (view.width == 0 || view.height == 0) {
            view.post { bindUseCases(view) }
            return
        }
        val provider = cameraProvider ?: return
        val viewPort = view.viewPort
        if (viewPort == null) {
            view.post { bindUseCases(view) }
            return
        }

        val rotation = view.display?.rotation ?: android.view.Surface.ROTATION_0
        val preview = Preview.Builder()
            .setTargetRotation(rotation)
            .build()
        val imageAnalysis = ImageAnalysis.Builder()
            .setTargetRotation(rotation)
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_YUV_420_888)
            .build()
        imageAnalysis.setAnalyzer(analyzerExecutor) { image -> analyze(image, view) }

        val group = UseCaseGroup.Builder()
            .setViewPort(viewPort)
            .addUseCase(preview)
            .addUseCase(imageAnalysis)
            .build()

        try {
            provider.unbindAll()
            val camera = provider.bindToLifecycle(
                lifecycleOwner,
                CameraSelector.DEFAULT_BACK_CAMERA,
                group,
            )
            preview.setSurfaceProvider(view.surfaceProvider)
            camera.cameraControl.setZoomRatio(1f)
            analysis = imageAnalysis
        } catch (error: Exception) {
            running = false
            dispatch(TrackingPhase.ERROR, message = "无法绑定后置主摄：${error.message}")
        }
    }

    private fun analyze(image: ImageProxy, view: PreviewView) {
        try {
            if (!running || view.width == 0 || view.height == 0) return
            val gray = imageToGray(image)
            try {
                val imageToView = imageToViewMatrix(image, view)
                val selection = pendingSelection.getAndSet(null)
                if (selection != null) {
                    val viewToImage = Matrix()
                    if (!imageToView.invert(viewToImage)) {
                        dispatch(TrackingPhase.ERROR, message = "坐标变换不可逆，请重启预览")
                        return
                    }
                    val imageRect = RectF(selection)
                    viewToImage.mapRect(imageRect)
                    val roi = Rect(
                        imageRect.left.toInt(),
                        imageRect.top.toInt(),
                        imageRect.width().toInt(),
                        imageRect.height().toInt(),
                    )
                    if (tracker.initialize(gray, roi)) {
                        trackingActive = true
                        val rawCorners = floatArrayOf(
                            imageRect.left, imageRect.top,
                            imageRect.right, imageRect.top,
                            imageRect.right, imageRect.bottom,
                            imageRect.left, imageRect.bottom,
                        )
                        imageToView.mapPoints(rawCorners)
                        // CameraX sensor rotation changes the mapped corner start order.
                        // Capture which indexed edge is visually right at selection time,
                        // then preserve that semantic edge while the phone rotates.
                        attachmentEdgeStartIndex = visuallyRightmostEdgeStart(rawCorners)
                        dispatch(
                            TrackingPhase.TRACKING,
                            rawCorners,
                            1f,
                            "跟踪中；可再次拖框重选",
                        )
                    } else {
                        trackingActive = false
                        dispatch(
                            TrackingPhase.LOST,
                            message = "目标纹理特征不足，请扩大框选或改善光线",
                        )
                    }
                } else {
                    val result = tracker.track(gray)
                    if (result.isLost) {
                        if (trackingActive) {
                            trackingActive = false
                            dispatch(
                                TrackingPhase.LOST,
                                message = "目标丢失，请重新拖框选择",
                            )
                        }
                    } else {
                        val viewCorners = result.corners.copyOf()
                        imageToView.mapPoints(viewCorners)
                        dispatch(
                            TrackingPhase.TRACKING,
                            viewCorners,
                            result.confidence,
                            "跟踪中 · 置信度 ${(result.confidence * 100).toInt()}%",
                        )
                    }
                }
            } finally {
                gray.release()
            }
        } catch (error: Exception) {
            dispatch(TrackingPhase.LOST, message = "跟踪中断：${error.message ?: "请重新框选"}")
            tracker.reset()
        } finally {
            image.close()
        }
    }

    private fun imageToGray(image: ImageProxy): Mat {
        val plane = image.planes[0]
        require(plane.pixelStride == 1) { "Unsupported Y pixel stride ${plane.pixelStride}" }
        val rowStride = plane.rowStride
        val buffer = plane.buffer.duplicate()
        buffer.rewind()
        val bytes = ByteArray(rowStride * image.height)
        buffer.get(bytes, 0, min(bytes.size, buffer.remaining()))
        val padded = Mat(image.height, rowStride, CvType.CV_8UC1)
        padded.put(0, 0, bytes)
        val gray = padded.colRange(0, image.width).clone()
        padded.release()
        return gray
    }

    /** CameraX's documented crop/rotation mapping from ImageAnalysis to PreviewView. */
    private fun imageToViewMatrix(image: ImageProxy, view: PreviewView): Matrix {
        val crop = image.cropRect
        val source = floatArrayOf(
            crop.left.toFloat(), crop.top.toFloat(),
            crop.right.toFloat(), crop.top.toFloat(),
            crop.right.toFloat(), crop.bottom.toFloat(),
            crop.left.toFloat(), crop.bottom.toFloat(),
        )
        val destination = floatArrayOf(
            0f, 0f,
            view.width.toFloat(), 0f,
            view.width.toFloat(), view.height.toFloat(),
            0f, view.height.toFloat(),
        )
        val shift = image.imageInfo.rotationDegrees / 90 * 2
        val unshifted = destination.clone()
        for (index in source.indices) {
            destination[index] = unshifted[(index + shift) % source.size]
        }
        return Matrix().apply {
            setPolyToPoly(source, 0, destination, 0, 4)
        }
    }

    private fun dispatch(
        phase: TrackingPhase,
        corners: FloatArray = FloatArray(0),
        confidence: Float = 0f,
        message: String,
        edgeStartIndex: Int = if (corners.size == 8) attachmentEdgeStartIndex else -1,
    ) {
        // An ImageAnalysis frame can finish after stop(). Never let that stale frame
        // overwrite STOPPED and make the UI require a second stop tap.
        if (!running && phase != TrackingPhase.STOPPED && phase != TrackingPhase.ERROR) return
        val update = SessionUpdate(phase, corners, confidence, message, edgeStartIndex)
        val view = previewView
        if (view == null) {
            ContextCompat.getMainExecutor(context).execute {
                if (running || phase == TrackingPhase.STOPPED || phase == TrackingPhase.ERROR) {
                    onUpdate(update)
                }
            }
        } else {
            view.post {
                if (running || phase == TrackingPhase.STOPPED || phase == TrackingPhase.ERROR) {
                    onUpdate(update)
                }
            }
        }
    }

    private fun visuallyRightmostEdgeStart(corners: FloatArray): Int {
        if (corners.size != 8) return -1
        return (0 until 4).maxByOrNull { index ->
            val next = (index + 1) % 4
            (corners[index * 2] + corners[next * 2]) / 2f
        } ?: -1
    }

    private companion object {
        const val MODEL_IMAGE_MAX_EDGE = 512
    }
}
