package com.example.mlkitocr

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.net.Uri
import android.os.Bundle
import android.util.Log
import android.view.View
import android.widget.AdapterView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.exifinterface.media.ExifInterface
import androidx.lifecycle.lifecycleScope
import com.example.mlkitocr.databinding.ActivityMainBinding
import com.example.mlkitocr.ocr.MlKitOcrEngine
import com.example.mlkitocr.ocr.OcrResult
import com.example.mlkitocr.ocr.paddle.ModelRepository
import com.example.mlkitocr.ocr.paddle.PaddleEngineProvider
import com.example.mlkitocr.ocr.paddle.PaddleOcrEngine
import java.io.File
import java.io.IOException
import java.io.InputStream
import java.net.UnknownHostException
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * OCR playground with two engines:
 *  - Google ML Kit (bundled, Latin/Japanese/Korean/Chinese/Devanagari)
 *  - PaddleOCR (ONNX Runtime, on device, Thai + English; models downloaded on first use)
 *
 * Images come from the system camera (FileProvider), the gallery or the SAF picker.
 * In AUTO mode PaddleOCR looks for Thai text and ML Kit is used when the result is Latin only.
 */
class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding

    private val modelRepository: ModelRepository by lazy { ModelRepository(this) }

    private var currentBitmap: Bitmap? = null
    private var pendingCaptureUri: Uri? = null
    private var selectedScriptIndex = 0
    private var isBusy = false
    private var statusNormalColor = 0

    private val takePictureLauncher =
        registerForActivityResult(ActivityResultContracts.TakePicture()) { saved ->
            val uri = pendingCaptureUri
            pendingCaptureUri = null
            if (saved && uri != null) {
                processImage(uri, getString(R.string.source_camera))
            } else {
                setStatus(getString(R.string.status_camera_cancelled), false)
            }
        }

    private val galleryLauncher =
        registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
            if (uri != null) {
                processImage(uri, getString(R.string.source_gallery))
            } else {
                setStatus(getString(R.string.status_pick_cancelled), false)
            }
        }

    private val safLauncher =
        registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
            if (uri != null) {
                processImage(uri, getString(R.string.source_saf))
            } else {
                setStatus(getString(R.string.status_pick_cancelled), false)
            }
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        statusNormalColor = binding.statusText.currentTextColor

        // targetSdk 35 forces edge-to-edge on Android 15+, so consume the system bars here.
        ViewCompat.setOnApplyWindowInsetsListener(binding.root) { view, insets ->
            val bars = insets.getInsets(
                WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout()
            )
            view.setPadding(bars.left, bars.top, bars.right, bars.bottom)
            WindowInsetsCompat.CONSUMED
        }

        if (savedInstanceState != null) {
            val savedUri = savedInstanceState.getString(STATE_PENDING_CAPTURE)
            if (savedUri != null) {
                pendingCaptureUri = Uri.parse(savedUri)
            }
        }

        binding.spinnerEngine.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(
                parent: AdapterView<*>?,
                view: View?,
                position: Int,
                id: Long
            ) {
                updateEngineUi()
            }

            override fun onNothingSelected(parent: AdapterView<*>?) = Unit
        }

        binding.spinnerScript.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(
                parent: AdapterView<*>?,
                view: View?,
                position: Int,
                id: Long
            ) {
                if (position == selectedScriptIndex) return
                selectedScriptIndex = position
                // Re-run OCR with the new ML Kit model when an image is already loaded.
                if (currentBitmap != null) rescan()
            }

            override fun onNothingSelected(parent: AdapterView<*>?) = Unit
        }

        binding.buttonCamera.setOnClickListener { launchCamera() }
        binding.buttonGallery.setOnClickListener { galleryLauncher.launch(MIME_IMAGE) }
        binding.buttonSaf.setOnClickListener { safLauncher.launch(arrayOf(MIME_IMAGE)) }
        binding.buttonCopy.setOnClickListener { copyResultToClipboard() }
        binding.buttonClear.setOnClickListener { resetAll() }

        setBusy(false)
        setStatus(getString(R.string.status_ready), false)
        updateEngineUi()
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        pendingCaptureUri?.let { outState.putString(STATE_PENDING_CAPTURE, it.toString()) }
    }

    // NOTE: bitmaps are intentionally never recycled manually. ML Kit reads them
    // asynchronously and the ImageView can still hold a reference, so calling
    // Bitmap.recycle() here could crash with "trying to use a recycled bitmap".
    // Letting the garbage collector handle them is the safe choice.

    // ---------------------------------------------------------------- image input

    private fun launchCamera() {
        if (isBusy) return
        val dir = File(cacheDir, CAPTURE_DIR)
        if (!dir.exists() && !dir.mkdirs()) {
            setStatus(getString(R.string.status_capture_dir_failed), true)
            return
        }
        val photoFile = File(dir, "capture_" + System.currentTimeMillis() + ".jpg")
        val uri = try {
            FileProvider.getUriForFile(this, packageName + FILE_PROVIDER_SUFFIX, photoFile)
        } catch (e: Exception) {
            Log.e(TAG, "Cannot create a content Uri for the capture file", e)
            setStatus(getString(R.string.status_error, describe(e)), true)
            return
        }
        pendingCaptureUri = uri
        try {
            takePictureLauncher.launch(uri)
        } catch (e: Exception) {
            pendingCaptureUri = null
            Log.e(TAG, "No camera app available", e)
            setStatus(getString(R.string.status_camera_unavailable, describe(e)), true)
        }
    }

    private fun processImage(uri: Uri, source: String) {
        if (isBusy) return
        setBusy(true)
        setStatus(getString(R.string.status_loading), false)
        lifecycleScope.launch {
            try {
                val bitmap = withContext(Dispatchers.IO) { decodeBitmap(uri) }
                showPreview(bitmap)
                runOcr(bitmap, source)
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (error: Throwable) {
                handleFailure(error)
            } finally {
                setBusy(false)
            }
        }
    }

    private fun rescan() {
        val bitmap = currentBitmap ?: return
        if (isBusy) return
        setBusy(true)
        lifecycleScope.launch {
            try {
                runOcr(bitmap, getString(R.string.source_rescan))
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (error: Throwable) {
                handleFailure(error)
            } finally {
                setBusy(false)
            }
        }
    }

    // ---------------------------------------------------------------------- OCR

    private suspend fun runOcr(bitmap: Bitmap, source: String) {
        val engineIndex = binding.spinnerEngine.selectedItemPosition
        if (engineIndex != ENGINE_MLKIT && !ensurePaddleModels()) return

        setStatus(getString(R.string.status_recognizing), false)
        val scriptIndex = binding.spinnerScript.selectedItemPosition
        val result = withContext(Dispatchers.Default) {
            when (engineIndex) {
                ENGINE_MLKIT -> MlKitOcrEngine(scriptIndex).recognize(bitmap)
                ENGINE_PADDLE -> paddleEngine().recognize(bitmap)
                else -> recognizeAutomatically(bitmap, scriptIndex)
            }
        }
        showResult(result, source, bitmap)
    }

    /**
     * Downloads the ONNX models on first use (~10 MB). Returns false when OCR cannot run.
     * Must be called from the main dispatcher (touches views).
     */
    private suspend fun ensurePaddleModels(): Boolean {
        if (modelRepository.isReady()) return true
        setStatus(getString(R.string.status_downloading_models), false)
        return try {
            modelRepository.ensureModels { label, percent ->
                runOnUiThread {
                    setStatus(getString(R.string.status_downloading, label, percent), false)
                }
            }
            if (modelRepository.isReady()) {
                setStatus(getString(R.string.status_models_ready), false)
                true
            } else {
                setStatus(
                    getString(R.string.status_models_failed, getString(R.string.error_models_incomplete)),
                    true
                )
                false
            }
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (error: Throwable) {
            Log.e(TAG, "Model download failed", error)
            val message = if (error is UnknownHostException) {
                getString(R.string.status_need_network)
            } else {
                describe(error)
            }
            setStatus(getString(R.string.status_models_failed, message), true)
            false
        }
    }

    private fun paddleEngine(): PaddleOcrEngine = PaddleEngineProvider.get(this, modelRepository)

    /**
     * AUTO mode: PaddleOCR is the only engine that can return Thai, so keep its text when Thai
     * was found, otherwise prefer ML Kit (faster and better for Latin scripts).
     */
    private suspend fun recognizeAutomatically(bitmap: Bitmap, scriptIndex: Int): OcrResult {
        var paddleFailure: Throwable? = null
        val paddleResult = try {
            paddleEngine().recognize(bitmap)
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (error: Throwable) {
            Log.w(TAG, "PaddleOCR failed", error)
            paddleFailure = error
            null
        }

        if (paddleResult != null && containsThai(paddleResult.text)) {
            return paddleResult
        }

        val mlKitResult = try {
            MlKitOcrEngine(scriptIndex).recognize(bitmap)
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (error: Throwable) {
            Log.w(TAG, "ML Kit failed", error)
            null
        }

        if (mlKitResult != null && mlKitResult.text.isNotBlank()) return mlKitResult
        if (paddleResult != null) return paddleResult
        throw paddleFailure ?: IOException(getString(R.string.error_no_engine))
    }

    private fun containsThai(text: String): Boolean =
        text.any { character -> character.code in 0x0E00..0x0E7F }

    // ---------------------------------------------------------------- UI helpers

    private fun updateEngineUi() {
        val engineIndex = binding.spinnerEngine.selectedItemPosition
        val paddleOnly = engineIndex == ENGINE_PADDLE
        binding.spinnerScript.isEnabled = !isBusy && !paddleOnly
        binding.spinnerScript.alpha = if (paddleOnly) 0.4f else 1f
        if (paddleOnly && !isBusy && !modelRepository.isReady()) {
            setStatus(getString(R.string.status_models_needed), false)
        }
    }

    private fun showPreview(bitmap: Bitmap) {
        currentBitmap = bitmap
        binding.imagePreview.setImageBitmap(bitmap)
    }

    private fun showResult(result: OcrResult, source: String, bitmap: Bitmap) {
        if (result.text.isBlank()) {
            binding.resultText.text = ""
            setStatus(getString(R.string.status_no_text), true)
            return
        }
        binding.resultText.text = result.text
        setStatus(
            getString(
                R.string.status_done,
                source,
                result.engineLabel,
                bitmap.width,
                bitmap.height,
                result.lines.size
            ),
            false
        )
    }

    private fun handleFailure(error: Throwable) {
        Log.e(TAG, "Text recognition failed", error)
        binding.resultText.text = ""
        setStatus(getString(R.string.status_error, describe(error)), true)
    }

    private fun setStatus(message: String, isError: Boolean) {
        binding.statusText.text = message
        binding.statusText.setTextColor(
            if (isError) ContextCompat.getColor(this, R.color.status_error) else statusNormalColor
        )
    }

    private fun setBusy(busy: Boolean) {
        isBusy = busy
        binding.progressBar.visibility = if (busy) View.VISIBLE else View.GONE
        binding.buttonCamera.isEnabled = !busy
        binding.buttonGallery.isEnabled = !busy
        binding.buttonSaf.isEnabled = !busy
        binding.spinnerEngine.isEnabled = !busy
        binding.spinnerScript.isEnabled = !busy &&
            binding.spinnerEngine.selectedItemPosition != ENGINE_PADDLE
    }

    private fun copyResultToClipboard() {
        val text = binding.resultText.text?.toString().orEmpty()
        if (text.isBlank()) {
            Toast.makeText(this, R.string.toast_nothing_to_copy, Toast.LENGTH_SHORT).show()
            return
        }
        val clipboard = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
        clipboard.setPrimaryClip(ClipData.newPlainText(getString(R.string.app_name), text))
        Toast.makeText(this, R.string.toast_copied, Toast.LENGTH_SHORT).show()
    }

    private fun resetAll() {
        if (isBusy) return
        binding.imagePreview.setImageDrawable(null)
        binding.resultText.text = ""
        currentBitmap = null
        selectedScriptIndex = binding.spinnerScript.selectedItemPosition
        setStatus(getString(R.string.status_ready), false)
    }

    // ---------------------------------------------------------------- bitmap work

    private fun openStream(uri: Uri): InputStream? = try {
        contentResolver.openInputStream(uri)
    } catch (e: Exception) {
        Log.e(TAG, "Cannot open image stream", e)
        null
    }

    private fun decodeBitmap(uri: Uri): Bitmap {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        openStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }
        if (bounds.outWidth <= 0 || bounds.outHeight <= 0) {
            throw IOException(getString(R.string.error_decode_bounds))
        }

        val options = BitmapFactory.Options().apply {
            inSampleSize = calculateInSampleSize(bounds.outWidth, bounds.outHeight, MAX_IMAGE_DIMENSION)
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        val decoded = openStream(uri)?.use { BitmapFactory.decodeStream(it, null, options) }
            ?: throw IOException(getString(R.string.error_decode_image))

        return scaleDown(rotateAccordingToExif(decoded, uri), MAX_IMAGE_DIMENSION)
    }

    private fun rotateAccordingToExif(bitmap: Bitmap, uri: Uri): Bitmap {
        val degrees = try {
            openStream(uri)?.use { stream ->
                when (
                    ExifInterface(stream).getAttributeInt(
                        ExifInterface.TAG_ORIENTATION,
                        ExifInterface.ORIENTATION_NORMAL
                    )
                ) {
                    ExifInterface.ORIENTATION_ROTATE_90 -> 90
                    ExifInterface.ORIENTATION_ROTATE_180 -> 180
                    ExifInterface.ORIENTATION_ROTATE_270 -> 270
                    else -> 0
                }
            } ?: 0
        } catch (e: Exception) {
            Log.w(TAG, "Cannot read EXIF orientation, using the image as is", e)
            0
        }

        if (degrees == 0) return bitmap

        val matrix = Matrix().apply { postRotate(degrees.toFloat()) }
        val rotated = Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
        if (rotated !== bitmap) bitmap.recycle()
        return rotated
    }

    private fun scaleDown(bitmap: Bitmap, maxDimension: Int): Bitmap {
        val longestSide = maxOf(bitmap.width, bitmap.height)
        if (longestSide <= maxDimension) return bitmap
        val ratio = maxDimension.toFloat() / longestSide.toFloat()
        val width = (bitmap.width * ratio).toInt().coerceAtLeast(1)
        val height = (bitmap.height * ratio).toInt().coerceAtLeast(1)
        val scaled = Bitmap.createScaledBitmap(bitmap, width, height, true)
        if (scaled !== bitmap) bitmap.recycle()
        return scaled
    }

    private fun calculateInSampleSize(width: Int, height: Int, maxDimension: Int): Int {
        var sampleSize = 1
        var currentWidth = width
        var currentHeight = height
        while (maxOf(currentWidth, currentHeight) / 2 >= maxDimension) {
            currentWidth /= 2
            currentHeight /= 2
            sampleSize *= 2
        }
        return sampleSize
    }

    private fun describe(error: Throwable): String =
        error.message?.takeIf { it.isNotBlank() } ?: error.javaClass.simpleName

    companion object {
        private const val TAG = "MlKitOcr"
        private const val MIME_IMAGE = "image/*"
        private const val MAX_IMAGE_DIMENSION = 2048
        private const val CAPTURE_DIR = "captures"
        private const val FILE_PROVIDER_SUFFIX = ".fileprovider"
        private const val STATE_PENDING_CAPTURE = "state_pending_capture_uri"

        // Must match the order of res/values/arrays.xml -> engine_options
        private const val ENGINE_AUTO = 0
        private const val ENGINE_MLKIT = 1
        private const val ENGINE_PADDLE = 2
    }
}
