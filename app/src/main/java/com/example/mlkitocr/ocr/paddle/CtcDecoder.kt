package com.example.mlkitocr.ocr.paddle

import kotlin.math.exp

/** Greedy CTC decoder for PP-OCR recognition models. */
internal class CtcDecoder private constructor(private val characters: List<String>) {

    val classCount: Int
        get() = characters.size

    data class Decoded(val text: String, val confidence: Float)

    fun decode(logits: FloatArray, timeSteps: Int, classes: Int): Decoded {
        val text = StringBuilder()
        var previousIndex = 0
        var probabilitySum = 0.0
        var characterCount = 0

        for (step in 0 until timeSteps) {
            val offset = step * classes
            if (offset + classes > logits.size) break

            var bestIndex = 0
            var bestValue = logits[offset]
            for (index in 1 until classes) {
                val value = logits[offset + index]
                if (value > bestValue) {
                    bestValue = value
                    bestIndex = index
                }
            }

            if (bestIndex != 0 && bestIndex != previousIndex) {
                val character = characters.getOrNull(bestIndex)
                if (!character.isNullOrEmpty()) {
                    text.append(character)
                    probabilitySum += bestProbability(logits, offset, classes, bestValue)
                    characterCount++
                }
            }
            previousIndex = bestIndex
        }

        val confidence = if (characterCount == 0) {
            0f
        } else {
            (probabilitySum / characterCount).toFloat()
        }
        return Decoded(text.toString(), confidence)
    }

    /** Softmax probability of the winning class, computed numerically safely. */
    private fun bestProbability(
        logits: FloatArray,
        offset: Int,
        classes: Int,
        bestValue: Float
    ): Double {
        var sum = 0.0
        for (index in 0 until classes) {
            sum += exp((logits[offset + index] - bestValue).toDouble())
        }
        return if (sum <= 0.0) 0.0 else 1.0 / sum
    }

    companion object {
        /**
         * PaddleOCR stores the dictionary without the CTC blank and, for most models,
         * appends a space character. Index 0 is always the blank label.
         */
        fun create(dictionary: List<String>, modelClasses: Int): CtcDecoder {
            val useSpaceCharacter = modelClasses >= dictionary.size + 2
            val table = ArrayList<String>(dictionary.size + 2)
            table.add("")
            table.addAll(dictionary)
            if (useSpaceCharacter) {
                table.add(" ")
            }
            return CtcDecoder(table)
        }
    }
}
