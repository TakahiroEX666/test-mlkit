package com.example.mlkitocr.ocr

import android.graphics.Bitmap
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.Text
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.TextRecognizer
import com.google.mlkit.vision.text.TextRecognizerOptionsInterface
import com.google.mlkit.vision.text.chinese.ChineseTextRecognizerOptions
import com.google.mlkit.vision.text.devanagari.DevanagariTextRecognizerOptions
import com.google.mlkit.vision.text.japanese.JapaneseTextRecognizerOptions
import com.google.mlkit.vision.text.korean.KoreanTextRecognizerOptions
import com.google.mlkit.vision.text.latin.TextRecognizerOptions
import kotlinx.coroutines.tasks.await

/**
 * Google ML Kit Text Recognition v2 wrapper (bundled models, fully offline).
 * Supports Latin / Japanese / Korean / Chinese / Devanagari - but NOT Thai.
 */
class MlKitOcrEngine(private val scriptIndex: Int) : OcrEngine {

    override suspend fun recognize(bitmap: Bitmap): OcrResult {
        val image = InputImage.fromBitmap(bitmap, 0)
        val options: TextRecognizerOptionsInterface = when (scriptIndex) {
            1 -> JapaneseTextRecognizerOptions.Builder().build()
            2 -> KoreanTextRecognizerOptions.Builder().build()
            3 -> ChineseTextRecognizerOptions.Builder().build()
            4 -> DevanagariTextRecognizerOptions.Builder().build()
            else -> TextRecognizerOptions.DEFAULT_OPTIONS
        }
        val recognizer: TextRecognizer = TextRecognition.getClient(options)
        val result: Text = try {
            recognizer.process(image).await()
        } finally {
            recognizer.close()
        }

        val lines = ArrayList<OcrLine>()
        for (block in result.textBlocks) {
            for (line in block.lines) {
                lines.add(OcrLine(line.text, 0f))
            }
        }
        return OcrResult(result.text, lines, LABEL)
    }

    companion object {
        const val LABEL = "ML Kit"
    }
}
