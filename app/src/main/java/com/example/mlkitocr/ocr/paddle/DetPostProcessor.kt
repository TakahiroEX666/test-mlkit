package com.example.mlkitocr.ocr.paddle

/**
 * Turns the DB probability map produced by the detection model into text boxes.
 *
 * Note: this is a lightweight connected-component version of PaddleOCR's DB post-processing
 * (no contour tracing / min-area-rect), so boxes are axis aligned. Good enough for photos of
 * documents, signs and receipts; rotated text can be improved later without touching the rest.
 */
internal object DetPostProcessor {

    data class Box(
        val left: Float,
        val top: Float,
        val right: Float,
        val bottom: Float,
        val score: Float
    )

    fun extractBoxes(
        probability: FloatArray,
        width: Int,
        height: Int,
        pixelThreshold: Float = 0.3f,
        boxThreshold: Float = 0.6f,
        minSize: Int = 3
    ): List<Box> {
        val total = width * height
        if (total <= 0 || probability.size < total) return emptyList()

        val visited = BooleanArray(total)
        val stack = IntArray(total)
        val boxes = ArrayList<Box>()

        for (start in 0 until total) {
            if (visited[start] || probability[start] < pixelThreshold) continue

            var stackSize = 0
            stack[stackSize++] = start
            visited[start] = true

            var minX = width
            var maxX = -1
            var minY = height
            var maxY = -1
            var pixelCount = 0
            var scoreSum = 0f

            while (stackSize > 0) {
                val index = stack[--stackSize]
                val x = index % width
                val y = index / width

                if (x < minX) minX = x
                if (x > maxX) maxX = x
                if (y < minY) minY = y
                if (y > maxY) maxY = y
                pixelCount++
                scoreSum += probability[index]

                if (x > 0) {
                    val next = index - 1
                    if (!visited[next] && probability[next] >= pixelThreshold) {
                        visited[next] = true
                        stack[stackSize++] = next
                    }
                }
                if (x + 1 < width) {
                    val next = index + 1
                    if (!visited[next] && probability[next] >= pixelThreshold) {
                        visited[next] = true
                        stack[stackSize++] = next
                    }
                }
                if (y > 0) {
                    val next = index - width
                    if (!visited[next] && probability[next] >= pixelThreshold) {
                        visited[next] = true
                        stack[stackSize++] = next
                    }
                }
                if (y + 1 < height) {
                    val next = index + width
                    if (!visited[next] && probability[next] >= pixelThreshold) {
                        visited[next] = true
                        stack[stackSize++] = next
                    }
                }
            }

            val boxWidth = maxX - minX + 1
            val boxHeight = maxY - minY + 1
            if (boxWidth < minSize || boxHeight < minSize) continue

            val average = if (pixelCount == 0) 0f else scoreSum / pixelCount
            if (average < boxThreshold) continue

            boxes.add(
                Box(
                    left = minX.toFloat(),
                    top = minY.toFloat(),
                    right = (maxX + 1).toFloat(),
                    bottom = (maxY + 1).toFloat(),
                    score = average
                )
            )
        }
        return boxes
    }
}
