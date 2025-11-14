edge-recycling-classifier/
├─ notebooks/
│  └─ train_mobilenetv2_colab.ipynb
├─ src/
│  ├─ train.py                 # training script (tf.keras)
│  ├─ convert_to_tflite.py     # conversion & quantization
│  └─ tflite_test.py           # run .tflite inference locally/RPi
├─ data/
│  └─ README.md                # where to place dataset (Kaggle link)
├─ docs/
│  └─ deployment_steps.md
├─ README.md
└─ LICENSE
#Short deployment report 

Deployment steps (summary)

Train in Colab or local with src/train.py --data_dir /path/to/dataset --output_dir model_output --epochs 10.

Convert to TFLite: python src/convert_to_tflite.py model_output/saved_model model_output/recycle_model.tflite dynamic.

Transfer recycle_model.tflite + classes.txt to the edge device.

Install tflite-runtime or tensorflow and Pillow, then run src/tflite_test.py to verify.

For real-time camera: adapt tflite_test.py to capture frames from OpenCV, preprocess and call the interpreter per frame; add frame-skipping and batching for performance.

Optionally accelerate with Edge TPU (Coral) or NVIDIA Jetson and use respective runtimes.

How this benefits real-time apps

On-device inference yields deterministic, low-latency responses suitable for automation (sorting lines, robotic arms), preserves consumer privacy (images stay local), and reduces cloud costs.# AI_Future_Directions
