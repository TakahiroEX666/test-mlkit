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
import java.io.File
import java.io.IOException
import java.io.InputStream
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.tasks.await
import kotlinx.coroutines.withContext

/**
 * Small playground app for Google ML Kit Text Recognition v2.
 *
 * Three ways to get an image:
 *  - camera (system camera app through ACTION_IMAGE_CAPTURE / FileProvider)
 *  - gallery (ActivityResultContracts.GetContent -> photo picker / gallery)
 *  - SAF document picker (ActivityResultContracts.OpenDocument)
 *
 * The picked image is decoded, EXIF-rotated and downscaled on a background thread,
 * then handed to ML Kit. The selected script (Latin / Japanese / Korean / Chinese /
 * Devanagari) decides which bundled ML Kit model is used.
 */
class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding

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

        binding.spinnerScript.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(
                parent: AdapterView<*>?,
                view: View?,
                position: Int,
                id: Long
            ) {
                if (position == selectedScriptIndex) return
                selectedScriptIndex = position
                // Re-run OCR with the new model when an image is already loaded.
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

    // ---------------------------------------------------------------- ML Kit OCR

    private suspend fun runOcr(bitmap: Bitmap, source: String) {
        setStatus(getString(R.string.status_recognizing), false)
        val scriptIndex = binding.spinnerScript.selectedItemPosition
        val result = withContext(Dispatchers.Default) { recognize(bitmap, scriptIndex) }
        showResult(result, source, bitmap)
    }

    /**
     * Runs ML Kit Text Recognition for the selected script.
     * Index order must match res/values/arrays.xml.
     */
    private suspend fun recognize(bitmap: Bitmap, scriptIndex: Int): Text {
        val image = InputImage.fromBitmap(bitmap, 0)
        val options: TextRecognizerOptionsInterface = when (scriptIndex) {
            1 -> JapaneseTextRecognizerOptions.Builder().build()
            2 -> KoreanTextRecognizerOptions.Builder().build()
            3 -> ChineseTextRecognizerOptions.Builder().build()
            4 -> DevanagariTextRecognizerOptions.Builder().build()
            else -> TextRecognizerOptions.DEFAULT_OPTIONS
        }
        val recognizer: TextRecognizer = TextRecognition.getClient(options)
        return try {
            recognizer.process(image).await()
        } finally {
            recognizer.close()
        }
    }

    // ---------------------------------------------------------------- UI helpers

    private fun showPreview(bitmap: Bitmap) {
        currentBitmap = bitmap
        binding.imagePreview.setImageBitmap(bitmap)
    }

    private fun showResult(result: Text, source: String, bitmap: Bitmap) {
        val fullText = result.text
        if (fullText.isBlank()) {
            binding.resultText.text = ""
            setStatus(getString(R.string.status_no_text), true)
            return
        }
        binding.resultText.text = fullText
        val blocks = result.textBlocks
        val lineCount = blocks.sumOf { it.lines.size }
        val elementCount = blocks.sumOf { block -> block.lines.sumOf { line -> line.elements.size } }
        setStatus(
            getString(
                R.string.status_done,
                source,
                bitmap.width,
                bitmap.height,
                blocks.size,
                lineCount,
                elementCount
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
        binding.spinnerScript.isEnabled = !busy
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
    }
}
