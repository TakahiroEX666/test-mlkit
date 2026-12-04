package com.example.mlkitocr.ocr.paddle

import android.content.Context

/**
 * Process-wide holder for the ONNX engine: creating the sessions takes noticeable time,
 * and keeping them cached makes repeat scans fast (also across configuration changes).
 */
object PaddleEngineProvider {

    @Volatile
    private var engine: PaddleOcrEngine? = null

    fun get(context: Context, repository: ModelRepository): PaddleOcrEngine {
        engine?.let { return it }
        synchronized(this) {
            engine?.let { return it }
            val created = PaddleOcrEngine(
                detModel = repository.detModel,
                recModel = repository.recModel,
                dictionary = ThaiDictionary.load(context.applicationContext)
            )
            engine = created
            return created
        }
    }
}
