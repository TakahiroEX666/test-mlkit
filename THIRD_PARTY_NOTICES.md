# Third-party notices

This app bundles or downloads the following third-party components.

## Google ML Kit Text Recognition v2

- Packages: `com.google.mlkit:text-recognition*` (16.0.1)
- License: Google APIs Terms of Service / ML Kit terms
- Usage: on-device OCR for Latin, Japanese, Korean, Chinese and Devanagari scripts.

## PaddleOCR models (Thai)

- Source: https://huggingface.co/monkt/paddleocr-onnx (pinned revision
  `7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65`)
- Files:
  - `detection/v3/det.onnx` — PP-OCRv3 mobile text detector (2,429,873 bytes,
    SHA-256 `ee40e80071ba3a320d4efda75f3e22047a7d049e9bf7bcaaf9daea23fc21b935`)
  - `languages/thai/rec.onnx` — th_PP-OCRv5_mobile_rec (7,873,480 bytes,
    SHA-256 `2b6e56b1872200349e227574c25aeb0e0f9af9b8356e9ff5f75ac543a535669a`)
  - `languages/thai/dict.txt` — 524 character dictionary, shipped in
    `app/src/main/assets/ocr/th_dict.txt`
- License: Apache License 2.0 (PaddleOCR — https://github.com/PaddlePaddle/PaddleOCR)
- Models are downloaded by the app on first use and stored in the app's private
  files directory; they are not redistributed inside the APK.

## ONNX Runtime for Android

- Package: `com.microsoft.onnxruntime:onnxruntime-android:1.32.0`
- License: MIT
- Usage: on-device inference for the PaddleOCR models.

---

Apache License 2.0 texts are available at https://www.apache.org/licenses/LICENSE-2.0
