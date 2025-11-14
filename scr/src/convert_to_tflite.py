# src/convert_to_tflite.py
import tensorflow as tf
import sys
import os

def convert(saved_model_dir, tflite_path, quantize="dynamic"):
    converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
    if quantize == "dynamic":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]  # dynamic range quantization
    elif quantize == "float16":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
    elif quantize == "int8":
        # INT8 requires representative dataset. Provide path to small images and create rep_dataset function.
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        # NOTE: user must supply a representative_dataset_gen function here
        raise NotImplementedError("For int8, supply representative_dataset_gen.")
    tflite_model = converter.convert()
    with open(tflite_path, "wb") as f:
        f.write(tflite_model)
    print("Saved TFLite model to:", tflite_path)

if __name__ == "__main__":
    saved = sys.argv[1]
    out = sys.argv[2]
    q = sys.argv[3] if len(sys.argv) > 3 else "dynamic"
    convert(saved, out, quantize=q)
