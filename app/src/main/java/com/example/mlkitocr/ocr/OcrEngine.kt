package com.example.mlkitocr.ocr

import android.graphics.Bitmap

/** One recognized text line (a paragraph line / slip row / sign line). */
data class OcrLine(
    val text: String,
    val confidence: Float
)

/** Result of one OCR run, normalized across engines. */
data class OcrResult(
    val text: String,
    val lines: List<OcrLine>,
    val engineLabel: String
)

/**
 * Engine-agnostic OCR contract.
 * Implementations must be safe to call from a background thread (Dispatchers.Default).
 */
interface OcrEngine {
    suspend fun recognize(bitmap: Bitmap): OcrResult
}
