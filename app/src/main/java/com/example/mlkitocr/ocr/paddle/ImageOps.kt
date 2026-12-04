package com.example.mlkitocr.ocr.paddle

import android.graphics.Bitmap
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

/** Bitmap -> normalized NCHW tensor, and line cropping helpers. */
internal object ImageOps {

    /** Converts [bitmap] to a CHW float buffer normalized with (value/255 - mean) / std. */
    fun toTensor(
        bitmap: Bitmap,
        width: Int,
        height: Int,
        mean: FloatArray,
        std: FloatArray
    ): FloatBuffer {
        val source = if (bitmap.width == width && bitmap.height == height) {
            bitmap
        } else {
            Bitmap.createScaledBitmap(bitmap, width, height, true)
        }
        val pixels = IntArray(width * height)
        source.getPixels(pixels, 0, width, 0, 0, width, height)

        val planeSize = width * height
        // Direct buffer: no extra copy inside ONNX Runtime.
        val buffer = ByteBuffer.allocateDirect(planeSize * 3 * Float.SIZE_BYTES)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer()
        for (channel in 0 until 3) {
            val planeOffset = channel * planeSize
            val meanValue = mean[channel]
            val stdValue = std[channel]
            for (index in pixels.indices) {
                val pixel = pixels[index]
                val channelValue = when (channel) {
                    0 -> (pixel shr 16) and 0xFF
                    1 -> (pixel shr 8) and 0xFF
                    else -> pixel and 0xFF
                }
                buffer.put(planeOffset + index, ((channelValue / 255f) - meanValue) / stdValue)
            }
        }
        buffer.rewind()
        if (source !== bitmap) {
            source.recycle()
        }
        return buffer
    }

    /** Crops a detection box out of [source] with a small safety margin. */
    fun cropWithPadding(
        source: Bitmap,
        left: Float,
        top: Float,
        right: Float,
        bottom: Float
    ): Bitmap {
        val width = (right - left).coerceAtLeast(1f)
        val height = (bottom - top).coerceAtLeast(1f)
        val padX = width * 0.04f
        val padY = height * 0.15f

        val cropLeft = (left - padX).toInt().coerceIn(0, source.width - 1)
        val cropTop = (top - padY).toInt().coerceIn(0, source.height - 1)
        val cropRight = (right + padX).toInt().coerceIn(cropLeft + 1, source.width)
        val cropBottom = (bottom + padY).toInt().coerceIn(cropTop + 1, source.height)

        return Bitmap.createBitmap(
            source,
            cropLeft,
            cropTop,
            cropRight - cropLeft,
            cropBottom - cropTop
        )
    }
}
