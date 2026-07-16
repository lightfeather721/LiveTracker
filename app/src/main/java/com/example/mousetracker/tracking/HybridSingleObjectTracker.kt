package com.example.mousetracker.tracking

import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt
import org.opencv.calib3d.Calib3d
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfByte
import org.opencv.core.MatOfFloat
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import org.opencv.video.Video
import org.opencv.video.TrackerMIL
import org.opencv.video.TrackerMIL_Params

/**
 * Sparse pyramidal Lucas-Kanade + forward/backward validation + RANSAC similarity
 * transform. The estimated transform contains translation, rotation and uniform scale,
 * so the quadrilateral naturally counter-rotates when the phone rolls.
 */
class HybridSingleObjectTracker {
    data class Result(
        val corners: FloatArray,
        val confidence: Float,
        val isLost: Boolean,
    )

    private var previousGray = Mat()
    private var previousPoints = MatOfPoint2f()
    private var currentCorners = emptyArray<Point>()
    private var initialized = false
    private var motionTracker: TrackerMIL? = null
    private var motionScale = 1.0
    private var frameNumber = 0

    fun initialize(gray: Mat, requestedRoi: Rect): Boolean {
        reset()
        val roi = clampRoi(requestedRoi, gray.cols(), gray.rows())
        if (roi.width < MIN_ROI_SIZE || roi.height < MIN_ROI_SIZE) return false

        currentCorners = arrayOf(
            Point(roi.x.toDouble(), roi.y.toDouble()),
            Point((roi.x + roi.width).toDouble(), roi.y.toDouble()),
            Point((roi.x + roi.width).toDouble(), (roi.y + roi.height).toDouble()),
            Point(roi.x.toDouble(), (roi.y + roi.height).toDouble()),
        )
        previousGray = gray.clone()
        previousPoints = detectFeatures(previousGray, currentCorners)
        val motionReady = initializeMotionTracker(gray, roi)
        initialized = previousPoints.rows() >= MIN_INLIERS || motionReady
        if (!initialized) reset()
        return initialized
    }

    fun track(gray: Mat): Result {
        if (!initialized || previousGray.empty()) return lost()
        val motionBox = updateMotionTracker(gray)

        if (previousPoints.rows() < TARGET_FEATURES / 3) {
            previousPoints.release()
            previousPoints = detectFeatures(previousGray, currentCorners)
        }
        if (previousPoints.rows() < MIN_INLIERS) {
            return recoverWithMotion(gray, motionBox) ?: markLost()
        }

        val nextPoints = MatOfPoint2f()
        val forwardStatus = MatOfByte()
        val forwardError = MatOfFloat()
        Video.calcOpticalFlowPyrLK(
            previousGray,
            gray,
            previousPoints,
            nextPoints,
            forwardStatus,
            forwardError,
            Size(21.0, 21.0),
            3,
            org.opencv.core.TermCriteria(
                org.opencv.core.TermCriteria.COUNT or org.opencv.core.TermCriteria.EPS,
                30,
                0.01,
            ),
            0,
            1e-4,
        )

        val backPoints = MatOfPoint2f()
        val backwardStatus = MatOfByte()
        val backwardError = MatOfFloat()
        Video.calcOpticalFlowPyrLK(
            gray,
            previousGray,
            nextPoints,
            backPoints,
            backwardStatus,
            backwardError,
        )

        val old = previousPoints.toArray()
        val next = nextPoints.toArray()
        val back = backPoints.toArray()
        val forwardOk = forwardStatus.toArray()
        val backwardOk = backwardStatus.toArray()
        val from = ArrayList<Point>(old.size)
        val to = ArrayList<Point>(old.size)
        for (i in old.indices) {
            if (forwardOk[i].toInt() == 0 || backwardOk[i].toInt() == 0) continue
            if (hypot(old[i].x - back[i].x, old[i].y - back[i].y) > MAX_FB_ERROR) continue
            from += old[i]
            to += next[i]
        }

        nextPoints.release()
        backPoints.release()
        forwardStatus.release()
        backwardStatus.release()
        forwardError.release()
        backwardError.release()

        if (from.size < MIN_INLIERS) {
            return recoverWithMotion(gray, motionBox) ?: markLost()
        }

        val fromMat = MatOfPoint2f(*from.toTypedArray())
        val toMat = MatOfPoint2f(*to.toTypedArray())
        val inlierMask = Mat()
        val affine = Calib3d.estimateAffinePartial2D(
            fromMat,
            toMat,
            inlierMask,
            Calib3d.RANSAC,
            3.0,
            2_000,
            0.99,
            10,
        )
        fromMat.release()

        if (!isPlausible(affine)) {
            toMat.release()
            inlierMask.release()
            affine.release()
            return recoverWithMotion(gray, motionBox) ?: markLost()
        }

        val inlierPoints = ArrayList<Point>(to.size)
        for (i in to.indices) {
            if (inlierMask.get(i, 0)?.firstOrNull()?.let { it != 0.0 } == true) {
                inlierPoints += to[i]
            }
        }
        val transformedCorners = MatOfPoint2f()
        val cornerMat = MatOfPoint2f(*currentCorners)
        Core.transform(cornerMat, transformedCorners, affine)
        val updatedCorners = transformedCorners.toArray()

        cornerMat.release()
        transformedCorners.release()
        toMat.release()
        inlierMask.release()
        affine.release()

        if (inlierPoints.size < MIN_INLIERS || !validQuad(updatedCorners, gray.cols(), gray.rows())) {
            return recoverWithMotion(gray, motionBox) ?: markLost()
        }

        // MIL follows the target's online appearance and is less dependent on rigid
        // corner motion. Blend a conservative center/scale correction into the LK
        // rotation estimate so walking animals and other deforming objects stay held.
        if (motionBox != null) {
            correctCornersWithMotion(updatedCorners, motionBox, translationBlend = 0.28)
        }
        if (!validQuad(updatedCorners, gray.cols(), gray.rows())) {
            return recoverWithMotion(gray, motionBox) ?: markLost()
        }

        currentCorners = updatedCorners
        frameNumber++
        previousGray.release()
        previousGray = gray.clone()
        previousPoints.release()
        previousPoints = if (
            frameNumber % FEATURE_RESEED_INTERVAL != 0 &&
            inlierPoints.size >= TARGET_FEATURES / 3
        ) {
            MatOfPoint2f(*inlierPoints.toTypedArray())
        } else {
            // Periodic reseeding adapts to changing fur, limbs and body pose instead
            // of following only the features visible in the original selection.
            detectFeatures(previousGray, currentCorners)
        }

        val confidence = (inlierPoints.size.toFloat() / from.size.toFloat()).coerceIn(0f, 1f)
        return Result(cornersAsFloatArray(), confidence, false)
    }

    fun reset() {
        previousGray.release()
        previousPoints.release()
        previousGray = Mat()
        previousPoints = MatOfPoint2f()
        currentCorners = emptyArray()
        initialized = false
        motionTracker = null
        motionScale = 1.0
        frameNumber = 0
    }

    private fun initializeMotionTracker(gray: Mat, roi: Rect): Boolean {
        motionScale = min(1.0, MOTION_MAX_EDGE / max(gray.cols(), gray.rows()).toDouble())
        val frame = motionFrame(gray)
        return try {
            val parameters = TrackerMIL_Params().apply {
                set_featureSetNumFeatures(MOTION_FEATURES)
                set_samplerSearchWinSize(MOTION_SEARCH_WINDOW)
            }
            val tracker = TrackerMIL.create(parameters)
            val scaledRoi = Rect(
                (roi.x * motionScale).toInt(),
                (roi.y * motionScale).toInt(),
                max((roi.width * motionScale).toInt(), 2),
                max((roi.height * motionScale).toInt(), 2),
            )
            tracker.init(frame, scaledRoi)
            motionTracker = tracker
            true
        } catch (_: Exception) {
            motionTracker = null
            false
        } finally {
            frame.release()
        }
    }

    private fun updateMotionTracker(gray: Mat): Rect? {
        val tracker = motionTracker ?: return null
        val frame = motionFrame(gray)
        return try {
            val scaledBox = Rect()
            if (!tracker.update(frame, scaledBox) || scaledBox.width < 2 || scaledBox.height < 2) {
                null
            } else {
                Rect(
                    (scaledBox.x / motionScale).toInt(),
                    (scaledBox.y / motionScale).toInt(),
                    (scaledBox.width / motionScale).toInt(),
                    (scaledBox.height / motionScale).toInt(),
                ).takeIf { box ->
                    box.width >= MIN_ROI_SIZE && box.height >= MIN_ROI_SIZE &&
                        box.x < gray.cols() && box.y < gray.rows() &&
                        box.x + box.width > 0 && box.y + box.height > 0
                }
            }
        } catch (_: Exception) {
            null
        } finally {
            frame.release()
        }
    }

    private fun motionFrame(gray: Mat): Mat = Mat().also { output ->
        Imgproc.resize(
            gray,
            output,
            Size(
                max((gray.cols() * motionScale).toInt(), 2).toDouble(),
                max((gray.rows() * motionScale).toInt(), 2).toDouble(),
            ),
            0.0,
            0.0,
            Imgproc.INTER_AREA,
        )
    }

    private fun recoverWithMotion(gray: Mat, box: Rect?): Result? {
        if (box == null || currentCorners.size != 4) return null
        val recovered = currentCorners.map { Point(it.x, it.y) }.toTypedArray()
        if (!correctCornersWithMotion(recovered, box, translationBlend = 1.0)) return null
        if (!validQuad(recovered, gray.cols(), gray.rows())) return null

        currentCorners = recovered
        previousGray.release()
        previousGray = gray.clone()
        previousPoints.release()
        previousPoints = detectFeatures(previousGray, currentCorners)
        frameNumber++
        initialized = true
        val confidence = if (previousPoints.rows() >= MIN_INLIERS) 0.55f else 0.38f
        return Result(cornersAsFloatArray(), confidence, false)
    }

    private fun correctCornersWithMotion(
        corners: Array<Point>,
        box: Rect,
        translationBlend: Double,
    ): Boolean {
        if (corners.size != 4 || box.width <= 0 || box.height <= 0) return false
        val left = corners.minOf { it.x }
        val top = corners.minOf { it.y }
        val right = corners.maxOf { it.x }
        val bottom = corners.maxOf { it.y }
        val width = right - left
        val height = bottom - top
        if (width < 1.0 || height < 1.0) return false

        val centerX = (left + right) / 2.0
        val centerY = (top + bottom) / 2.0
        val targetCenterX = box.x + box.width / 2.0
        val targetCenterY = box.y + box.height / 2.0
        if (hypot(targetCenterX - centerX, targetCenterY - centerY) > max(width, height) * 2.5) {
            return false
        }
        val areaRatio = sqrt((box.width.toDouble() * box.height) / (width * height))
        if (areaRatio !in 0.45..2.20) return false
        val scaleBlend = if (translationBlend >= 1.0) 0.35 else 0.12
        val appliedScale = 1.0 + (areaRatio - 1.0) * scaleBlend
        val movedCenterX = centerX + (targetCenterX - centerX) * translationBlend
        val movedCenterY = centerY + (targetCenterY - centerY) * translationBlend
        corners.forEach { point ->
            point.x = movedCenterX + (point.x - centerX) * appliedScale
            point.y = movedCenterY + (point.y - centerY) * appliedScale
        }
        return true
    }

    private fun detectFeatures(gray: Mat, quad: Array<Point>): MatOfPoint2f {
        val mask = Mat.zeros(gray.rows(), gray.cols(), CvType.CV_8UC1)
        val polygon = MatOfPoint(*quad)
        Imgproc.fillConvexPoly(mask, polygon, Scalar(255.0))
        val points = MatOfPoint()
        Imgproc.goodFeaturesToTrack(
            gray,
            points,
            TARGET_FEATURES,
            0.01,
            6.0,
            mask,
            7,
            false,
            0.04,
        )
        val result = MatOfPoint2f(*points.toArray())
        polygon.release()
        points.release()
        mask.release()
        return result
    }

    private fun isPlausible(affine: Mat): Boolean {
        if (affine.empty() || affine.rows() != 2 || affine.cols() != 3) return false
        val a = affine.get(0, 0)[0]
        val b = affine.get(0, 1)[0]
        val scale = hypot(a, b)
        val determinant = a * affine.get(1, 1)[0] - b * affine.get(1, 0)[0]
        return scale in 0.70..1.40 && abs(determinant) > 0.25
    }

    private fun validQuad(quad: Array<Point>, width: Int, height: Int): Boolean {
        if (quad.size != 4) return false
        val contour = MatOfPoint2f(*quad)
        val area = abs(Imgproc.contourArea(contour))
        contour.release()
        if (area < MIN_ROI_SIZE * MIN_ROI_SIZE || area > width * height * 0.95) return false
        val marginX = width * 0.25
        val marginY = height * 0.25
        return quad.all { it.x in -marginX..(width + marginX) && it.y in -marginY..(height + marginY) }
    }

    private fun cornersAsFloatArray() = FloatArray(8).also { output ->
        currentCorners.forEachIndexed { index, point ->
            output[index * 2] = point.x.toFloat()
            output[index * 2 + 1] = point.y.toFloat()
        }
    }

    private fun markLost(): Result {
        reset()
        return lost()
    }

    private fun lost() = Result(FloatArray(0), 0f, true)

    private fun clampRoi(roi: Rect, width: Int, height: Int): Rect {
        val left = roi.x.coerceIn(0, width - 1)
        val top = roi.y.coerceIn(0, height - 1)
        val right = (roi.x + roi.width).coerceIn(left + 1, width)
        val bottom = (roi.y + roi.height).coerceIn(top + 1, height)
        return Rect(left, top, right - left, bottom - top)
    }

    private companion object {
        const val TARGET_FEATURES = 180
        const val MIN_INLIERS = 8
        const val MIN_ROI_SIZE = 40
        const val MAX_FB_ERROR = 1.8
        const val FEATURE_RESEED_INTERVAL = 8
        const val MOTION_MAX_EDGE = 640.0
        const val MOTION_FEATURES = 180
        const val MOTION_SEARCH_WINDOW = 35f
    }
}
