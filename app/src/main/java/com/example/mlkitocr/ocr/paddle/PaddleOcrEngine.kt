package com.example.mlkitocr.ocr.paddle

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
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

    // Both models are exported with dynamic shapes, but read the real shape anyway so a
    // fixed-shape export would still work instead of failing inside OrtSession.run().
    private val detInputShape: LongArray by lazy { inputShape(detSession) }
    private val recInputShape: LongArray by lazy { inputShape(recSession) }

    @Volatile
    private var decoder: CtcDecoder? = null

    private fun inputShape(session: OrtSession): LongArray {
        val info = session.inputInfo.values.firstOrNull() ?: return LongArray(0)
        return info.shape
    }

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
        val fixedWidth = detInputShape.getOrNull(3)?.takeIf { it > 0 }?.toInt() ?: 0
        val fixedHeight = detInputShape.getOrNull(2)?.takeIf { it > 0 }?.toInt() ?: 0
        val inputWidth = if (fixedWidth > 0) {
            fixedWidth
        } else {
            alignTo32((bitmap.width * scale).toInt().coerceAtLeast(MIN_SIDE))
        }
        val inputHeight = if (fixedHeight > 0) {
            fixedHeight
        } else {
            alignTo32((bitmap.height * scale).toInt().coerceAtLeast(MIN_SIDE))
        }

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
            val shape = output.info.shape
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

        boxes.sortWith(compareBy({ it.top }, { it.left }))
        return boxes
    }

    // --------------------------------------------------------------- recognition

    private fun recognizeBox(source: Bitmap, box: DetPostProcessor.Box): OcrLine? {
        val targetHeight = recInputShape.getOrNull(2)?.takeIf { it > 0 }?.toInt() ?: REC_HEIGHT
        val fixedWidth = recInputShape.getOrNull(3)?.takeIf { it > 0 }?.toInt() ?: 0

        val crop = ImageOps.cropWithPadding(source, box.left, box.top, box.right, box.bottom)
        val ratio = crop.width.toFloat() / crop.height.toFloat().coerceAtLeast(1f)
        val targetWidth = if (fixedWidth > 0) {
            fixedWidth
        } else {
            (ratio * targetHeight).toInt().coerceIn(16, REC_MAX_WIDTH)
        }
        val scaled = if (crop.width == targetWidth && crop.height == targetHeight) {
            crop
        } else {
            Bitmap.createScaledBitmap(crop, targetWidth, targetHeight, true)
        }

        val buffer = ImageOps.toTensor(scaled, targetWidth, targetHeight, REC_MEAN, REC_STD)
        val tensor = OnnxTensor.createTensor(
            environment,
            buffer,
            longArrayOf(1, 3, targetHeight.toLong(), targetWidth.toLong())
        )
        val outputs = try {
            recSession.run(mapOf(recInputName to tensor))
        } finally {
            tensor.close()
        }

        return try {
            val output = outputs.get(0) as OnnxTensor
            val shape = output.info.shape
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
        private const val REC_HEIGHT = 32
        private const val REC_MAX_WIDTH = 1200

        private val DET_MEAN = floatArrayOf(0.485f, 0.456f, 0.406f)
        private val DET_STD = floatArrayOf(0.229f, 0.224f, 0.225f)
        private val REC_MEAN = floatArrayOf(0.5f, 0.5f, 0.5f)
        private val REC_STD = floatArrayOf(0.5f, 0.5f, 0.5f)
    }
}
