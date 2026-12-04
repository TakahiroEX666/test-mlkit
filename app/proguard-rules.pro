# ML Kit ships as closed-source AARs; keep its classes if minification is ever enabled.
-keep class com.google.mlkit.** { *; }
-keep class com.google.android.gms.internal.mlkit_vision_text** { *; }
-dontwarn com.google.mlkit.**

# ONNX Runtime (native JNI bindings)
-keep class ai.onnxruntime.** { *; }
-dontwarn ai.onnxruntime.**
