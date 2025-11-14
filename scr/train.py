# src/train.py
"""
Lightweight recyclable item classifier using transfer learning (MobileNetV2).
Intended for Colab. Outputs saved_model and a TFLite conversion script follows.
"""

import tensorflow as tf
from tensorflow.keras import layers, models
import os
import argparse

def build_and_train(data_dir, output_dir, img_size=(160,160), batch_size=32, epochs=10):
    AUTOTUNE = tf.data.experimental.AUTOTUNE

    train_ds = tf.keras.preprocessing.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="training",
        seed=123,
        image_size=img_size,
        batch_size=batch_size
    )
    val_ds = tf.keras.preprocessing.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="validation",
        seed=123,
        image_size=img_size,
        batch_size=batch_size
    )

    class_names = train_ds.class_names
    num_classes = len(class_names)
    print("Classes:", class_names)

    train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)

    base_model = tf.keras.applications.MobileNetV2(input_shape=img_size + (3,),
                                                   include_top=False,
                                                   weights='imagenet')
    base_model.trainable = False

    inputs = tf.keras.Input(shape=img_size + (3,))
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    model = models.Model(inputs, outputs)

    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
    ]

    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks)

    os.makedirs(output_dir, exist_ok=True)
    model.save(os.path.join(output_dir, "saved_model"))

    # Save class names
    with open(os.path.join(output_dir, "classes.txt"), "w") as f:
        f.write("\n".join(class_names))

    return model, history

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--output_dir", default="model_output")
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()

    build_and_train(args.data_dir, args.output_dir, epochs=args.epochs)
