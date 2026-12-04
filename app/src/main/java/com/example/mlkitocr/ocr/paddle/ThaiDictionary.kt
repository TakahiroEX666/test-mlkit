package com.example.mlkitocr.ocr.paddle

import android.content.Context
import java.io.IOException

/** Thai recognition dictionary, shipped as an asset (524 characters, one per line). */
internal object ThaiDictionary {

    private const val ASSET_PATH = "ocr/th_dict.txt"

    fun load(context: Context): List<String> {
        val content = context.assets.open(ASSET_PATH)
            .bufferedReader(Charsets.UTF_8)
            .use { reader -> reader.readText() }

        val characters = content.split('\n')
            .map { line -> line.trimEnd('\r') }
            .filter { line -> line.isNotEmpty() }

        if (characters.size !in 100..5000) {
            throw IOException("Thai dictionary looks invalid (" + characters.size + " entries)")
        }
        return characters
    }
}
