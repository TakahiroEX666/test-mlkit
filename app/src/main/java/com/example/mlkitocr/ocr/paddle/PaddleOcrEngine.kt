package com.example.mlkitocr.ocr.paddle

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.graphics.Bitmap
import com.example.mlkitocr.ocr.OcrEngine
import com.example.mlkitocr.ocr.OcrLine
import com.example.mlkitocr.ocr.OcrResult
import java.io.File
import kotlin.math.max
import kotlin.math.min

/**
 * PaddleOCR (PP-OCR) running fully on device through ONNX Runtime.
 *
 * Pipeline: detection (DB) -> axis-aligned boxes -> per line crop -> recognition (CTC).
 * Detection is language agnostic; the recognition model used here is th_PP-OCRv5_mobile_rec
 * (Thai + English).
 *
 * The ONNX sessions are expensive to create, so they are cached in [PaddleEngineProvider].
 */
class PaddleOcrEngine(
    detModel: File,
    recModel: File,
    private val dictionary: List<String>
) : OcrEngine {

    private val environment: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val detSession: OrtSession = createSession(detModel)
    private val recSession: OrtSession = createSession(recModel)
    private val detInputName: String = detSession.inputNames.first()
    private val recInputName: String = recSession.inputNames.first()

    @Volatile
    private var decoder: CtcDecoder? = null

    private fun createSession(model: File): OrtSession {
        val options = OrtSession.SessionOptions()
        return try {
            options.setIntraOpNumThreads(THREADS)
            options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            environment.createSession(model.absolutePath, options)
        } finally {
            options.close()
        }
    }

    override suspend fun recognize(bitmap: Bitmap): OcrResult {
        val boxes = detect(bitmap)
        val lines = ArrayList<OcrLine>(boxes.size)
        for (box in boxes) {
            val line = recognizeBox(bitmap, box)
            if (line != null && line.text.isNotBlank()) {
                lines.add(line)
            }
        }
        val text = lines.joinToString("\n") { it.text }
        return OcrResult(text, lines, LABEL)
    }

    // ------------------------------------------------------------------ detection

    private fun detect(bitmap: Bitmap): List<DetPostProcessor.Box> {
        val longestSide = max(bitmap.width, bitmap.height).toFloat()
        val scale = min(1f, DET_MAX_SIDE.toFloat() / longestSide)
        // The exported det model has dynamic H/W (PP-OCR det exports are), so we pick the size.
        val inputWidth = alignTo32((bitmap.width * scale).toInt().coerceAtLeast(MIN_SIDE))
        val inputHeight = alignTo32((bitmap.height * scale).toInt().coerceAtLeast(MIN_SIDE))

        val inputBuffer = ImageOps.toTensor(bitmap, inputWidth, inputHeight, DET_MEAN, DET_STD)
        val inputTensor = OnnxTensor.createTensor(
            environment,
            inputBuffer,
            longArrayOf(1, 3, inputHeight.toLong(), inputWidth.toLong())
        )
        val outputs = try {
            detSession.run(mapOf(detInputName to inputTensor))
        } finally {
            inputTensor.close()
        }

        val boxes = ArrayList<DetPostProcessor.Box>()
        try {
            val output = outputs.get(0) as OnnxTensor
            val shape = outputShape(output)
            if (shape.size < 3) return emptyList()

            val mapHeight = shape[shape.size - 2].toInt()
            val mapWidth = shape[shape.size - 1].toInt()
            val probability = FloatArray(mapWidth * mapHeight)

            val buffer = output.floatBuffer
            buffer.rewind()
            if (buffer.remaining() < probability.size) return emptyList()
            buffer.get(probability, 0, probability.size)

            val rawBoxes = DetPostProcessor.extractBoxes(probability, mapWidth, mapHeight)
            val scaleX = bitmap.width.toFloat() / mapWidth.toFloat()
            val scaleY = bitmap.height.toFloat() / mapHeight.toFloat()

            for (box in rawBoxes) {
                val left = box.left * scaleX
                val right = box.right * scaleX
                val top = box.top * scaleY
                val bottom = box.bottom * scaleY
                if (right - left < MIN_BOX_SIZE || bottom - top < MIN_BOX_SIZE) continue
                boxes.add(DetPostProcessor.Box(left, top, right, bottom, box.score))
            }
        } finally {
            outputs.close()
        }

        return mergeSameLine(boxes)
    }

    /**
     * The DB detector often returns one box per word (Thai has no spaces, so it also happens
     * per phrase). Glue boxes that sit on the same baseline and are close together so the
     * recognition model sees a whole text line instead of fragments.
     */
    private fun mergeSameLine(boxes: List<DetPostProcessor.Box>): List<DetPostProcessor.Box> {
        val sorted = boxes.sortedWith(compareBy({ it.top }, { it.left }))
        val merged = ArrayList<DetPostProcessor.Box>(sorted.size)
        for (box in sorted) {
            val previous = merged.lastOrNull()
            if (previous != null && belongsToSameLine(previous, box)) {
                merged[merged.size - 1] = DetPostProcessor.Box(
                    left = min(previous.left, box.left),
                    top = min(previous.top, box.top),
                    right = max(previous.right, box.right),
                    bottom = max(previous.bottom, box.bottom),
                    score = max(previous.score, box.score)
                )
            } else {
                merged.add(box)
            }
        }
        return merged
    }

    private fun belongsToSameLine(
        previous: DetPostProcessor.Box,
        next: DetPostProcessor.Box
    ): Boolean {
        val previousHeight = previous.bottom - previous.top
        val nextHeight = next.bottom - next.top
        if (previousHeight <= 0f || nextHeight <= 0f) return false

        val overlap = min(previous.bottom, next.bottom) - max(previous.top, next.top)
        if (overlap < 0.6f * min(previousHeight, nextHeight)) return false

        val gap = next.left - previous.right
        return gap <= 0.6f * max(previousHeight, nextHeight)
    }

    // --------------------------------------------------------------- recognition

    private fun recognizeBox(source: Bitmap, box: DetPostProcessor.Box): OcrLine? {
        val crop = ImageOps.cropWithPadding(source, box.left, box.top, box.right, box.bottom)
        val ratio = crop.width.toFloat() / crop.height.toFloat().coerceAtLeast(1f)
        val targetWidth = (ratio * REC_HEIGHT).toInt().coerceIn(16, REC_MAX_WIDTH)
        val scaled = if (crop.width == targetWidth && crop.height == REC_HEIGHT) {
            crop
        } else {
            Bitmap.createScaledBitmap(crop, targetWidth, REC_HEIGHT, true)
        }

        val buffer = ImageOps.toTensor(scaled, targetWidth, REC_HEIGHT, REC_MEAN, REC_STD)
        val tensor = OnnxTensor.createTensor(
            environment,
            buffer,
            longArrayOf(1, 3, REC_HEIGHT.toLong(), targetWidth.toLong())
        )
        val outputs = try {
            recSession.run(mapOf(recInputName to tensor))
        } finally {
            tensor.close()
        }

        return try {
            val output = outputs.get(0) as OnnxTensor
            val shape = outputShape(output)
            if (shape.size < 3) return null

            val timeSteps = shape[shape.size - 2].toInt()
            val classes = shape[shape.size - 1].toInt()
            if (timeSteps <= 0 || classes <= 1) return null

            val logits = FloatArray(timeSteps * classes)
            val data = output.floatBuffer
            data.rewind()
            if (data.remaining() < logits.size) return null
            data.get(logits, 0, logits.size)

            val decoded = decoderFor(classes).decode(logits, timeSteps, classes)
            OcrLine(decoded.text, decoded.confidence)
        } finally {
            outputs.close()
        }
    }

    /**
     * ORT exposes the shape through TensorInfo; the cast keeps this compiling regardless of
     * whether getInfo() is narrowed to TensorInfo on OnnxTensor.
     */
    private fun outputShape(tensor: OnnxTensor): LongArray {
        val info = tensor.info as? TensorInfo ?: return LongArray(0)
        return info.shape
    }

    private fun decoderFor(classes: Int): CtcDecoder {
        val current = decoder
        if (current != null && current.classCount == classes) return current
        val created = CtcDecoder.create(dictionary, classes)
        decoder = created
        return created
    }

    private fun alignTo32(value: Int): Int {
        val aligned = ((value + 31) / 32) * 32
        return max(MIN_SIDE, aligned)
    }

    companion object {
        const val LABEL = "PaddleOCR (ไทย)"

        private const val THREADS = 2
        private const val DET_MAX_SIDE = 960
        private const val MIN_SIDE = 32
        private const val MIN_BOX_SIZE = 4f
        /**
         * th_PP-OCRv5_mobile_rec expects NCHW = 3 x 48 x W (dynamic width).
         * NOTE: the model repo's config.json says 32, but the ONNX graph really wants 48 -
         * ORT reports "Got: 32 Expected: 48" at index 2 otherwise. The models are pinned by
         * SHA-256, so hardcoding 48 here can never drift.
         */
        private const val REC_HEIGHT = 48
        private const val REC_MAX_WIDTH = 2000

        private val DET_MEAN = floatArrayOf(0.485f, 0.456f, 0.406f)
        private val DET_STD = floatArrayOf(0.229f, 0.224f, 0.225f)
        private val REC_MEAN = floatArrayOf(0.5f, 0.5f, 0.5f)
        private val REC_STD = floatArrayOf(0.5f, 0.5f, 0.5f)
    }
}
