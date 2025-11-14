# src/tflite_test.py
"""
Run inference with a TFLite model on a sample image.
Install on RPi: pip install tflite-runtime pillow numpy
"""
import tflite_runtime.interpreter as tflite
import numpy as np
from PIL import Image
import sys

def load_image(path, size=(160,160)):
    img = Image.open(path).convert('RGB').resize(size)
    arr = np.array(img).astype(np.float32)
    # For MobileNetV2 preprocessing: scale to [-1,1]
    arr = (arr / 127.5) - 1.0
    return np.expand_dims(arr, axis=0)

def run_tflite(model_path, img_path, classes_file):
    interpreter = tflite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    input_data = load_image(img_path, size=tuple(input_details[0]['shape'][1:3]))
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])
    pred = np.argmax(output, axis=1)[0]
    with open(classes_file) as f:
        classes = [l.strip() for l in f.readlines()]
    print("Predicted:", classes[pred], "scores:", output[0])

if __name__ == "__main__":
    # Usage: python tflite_test.py model.tflite sample.jpg model_output/classes.txt
    run_tflite(sys.argv[1], sys.argv[2], sys.argv[3])
