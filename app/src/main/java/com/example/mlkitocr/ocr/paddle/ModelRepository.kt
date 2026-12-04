package com.example.mlkitocr.ocr.paddle

import android.content.Context
import java.io.File
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/**
 * Downloads the ONNX models on first use (they are NOT shipped inside the APK).
 * Every file is pinned to a Hugging Face revision and verified with SHA-256.
 */
class ModelRepository(context: Context) {

    private val directory = File(context.applicationContext.filesDir, MODEL_DIR)

    val detModel: File = File(directory, DET_FILE)
    val recModel: File = File(directory, REC_FILE)

    fun isReady(): Boolean = isComplete(detModel, DET_SIZE) && isComplete(recModel, REC_SIZE)

    suspend fun ensureModels(onProgress: (label: String, percent: Int) -> Unit) {
        withContext(Dispatchers.IO) {
            if (!directory.exists() && !directory.mkdirs()) {
                throw IOException("cannot create " + directory.absolutePath)
            }
            downloadIfNeeded(detModel, DET_URL, DET_SHA256, DET_SIZE, "det", onProgress)
            downloadIfNeeded(recModel, REC_URL, REC_SHA256, REC_SIZE, "rec", onProgress)
        }
    }

    private fun isComplete(file: File, expectedSize: Long): Boolean =
        file.isFile && file.length() == expectedSize

    private fun downloadIfNeeded(
        target: File,
        url: String,
        expectedDigest: String,
        expectedSize: Long,
        label: String,
        onProgress: (label: String, percent: Int) -> Unit
    ) {
        if (isComplete(target, expectedSize) && sha256(target) == expectedDigest) {
            onProgress(label, 100)
            return
        }

        val temporary = File(target.parentFile, target.name + ".part")
        if (temporary.exists() && !temporary.delete()) {
            throw IOException("cannot delete stale " + temporary.name)
        }

        val connection = (URL(url).openConnection() as HttpURLConnection).apply {
            connectTimeout = CONNECT_TIMEOUT_MS
            readTimeout = READ_TIMEOUT_MS
            instanceFollowRedirects = true
            setRequestProperty("User-Agent", USER_AGENT)
        }

        try {
            val status = connection.responseCode
            if (status !in 200..299) {
                throw IOException("HTTP " + status + " while downloading " + label)
            }
            val total = connection.contentLengthLong.let { if (it > 0) it else expectedSize }
            val digest = MessageDigest.getInstance("SHA-256")
            var downloaded = 0L
            var lastPercent = -1

            connection.inputStream.use { input ->
                temporary.outputStream().use { output ->
                    val buffer = ByteArray(BUFFER_SIZE)
                    while (true) {
                        val read = input.read(buffer)
                        if (read <= 0) break
                        output.write(buffer, 0, read)
                        digest.update(buffer, 0, read)
                        downloaded += read
                        val percent = ((downloaded * 100) / total).toInt().coerceIn(0, 100)
                        if (percent != lastPercent) {
                            lastPercent = percent
                            onProgress(label, percent)
                        }
                    }
                    output.flush()
                }
            }

            val actualDigest = digest.digest().joinToString("") { byte -> "%02x".format(byte) }
            if (!actualDigest.equals(expectedDigest, ignoreCase = true)) {
                temporary.delete()
                throw IOException("checksum mismatch for " + label)
            }
            if (downloaded != expectedSize) {
                temporary.delete()
                throw IOException("size mismatch for " + label)
            }
            if (target.exists() && !target.delete()) {
                temporary.delete()
                throw IOException("cannot replace " + target.name)
            }
            if (!temporary.renameTo(target)) {
                temporary.delete()
                throw IOException("cannot move " + target.name + " into place")
            }
            onProgress(label, 100)
        } finally {
            connection.disconnect()
        }
    }

    private fun sha256(file: File): String? = try {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { stream ->
            val buffer = ByteArray(BUFFER_SIZE)
            while (true) {
                val read = stream.read(buffer)
                if (read <= 0) break
                digest.update(buffer, 0, read)
            }
        }
        digest.digest().joinToString("") { byte -> "%02x".format(byte) }
    } catch (e: IOException) {
        null
    }

    companion object {
        private const val MODEL_DIR = "ocr_models"
        private const val DET_FILE = "det_v3.onnx"
        private const val REC_FILE = "rec_th.onnx"
        private const val BUFFER_SIZE = 64 * 1024
        private const val CONNECT_TIMEOUT_MS = 20_000
        private const val READ_TIMEOUT_MS = 120_000
        private const val USER_AGENT = "MlKitOcrTester/1.1"

        /** Pinned Hugging Face revision: the URLs and checksums can never drift. */
        private const val REVISION = "7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65"
        private const val BASE_URL = "https://huggingface.co/monkt/paddleocr-onnx/resolve/" + REVISION + "/"

        /** PP-OCRv3 mobile text detector (2.4 MB, language agnostic). */
        private const val DET_URL = BASE_URL + "detection/v3/det.onnx"
        private const val DET_SIZE = 2_429_873L
        private const val DET_SHA256 =
            "ee40e80071ba3a320d4efda75f3e22047a7d049e9bf7bcaaf9daea23fc21b935"

        /** th_PP-OCRv5_mobile_rec - Thai + English (7.9 MB). */
        private const val REC_URL = BASE_URL + "languages/thai/rec.onnx"
        private const val REC_SIZE = 7_873_480L
        private const val REC_SHA256 =
            "2b6e56b1872200349e227574c25aeb0e0f9af9b8356e9ff5f75ac543a535669a"
    }
}
