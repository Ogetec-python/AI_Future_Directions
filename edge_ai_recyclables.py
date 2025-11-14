
"""
Edge AI Recyclable Items Classification
Train lightweight model and convert to TensorFlow Lite for edge deployment
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import os

# Configuration
IMG_SIZE = 96  # Smaller size for edge devices
BATCH_SIZE = 32
EPOCHS = 15
NUM_CLASSES = 6  # plastic, glass, metal, paper, cardboard, trash

class RecyclablesClassifier:
    def __init__(self):
        self.model = None
        self.history = None
        
    def create_lightweight_model(self):
        """
        Create MobileNetV2-based lightweight model optimized for edge
        MobileNetV2 uses depthwise separable convolutions for efficiency
        """
        # Use MobileNetV2 as base with pre-trained weights
        base_model = keras.applications.MobileNetV2(
            input_shape=(IMG_SIZE, IMG_SIZE, 3),
            include_top=False,
            weights='imagenet',
            alpha=0.5  # Width multiplier for smaller model
        )
        
        # Freeze base model initially
        base_model.trainable = False
        
        # Build model
        inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
        
        # Preprocessing for MobileNetV2
        x = keras.applications.mobilenet_v2.preprocess_input(inputs)
        
        # Base model
        x = base_model(x, training=False)
        
        # Custom top layers
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.3)(x)
        x = layers.Dense(128, activation='relu')(x)
        x = layers.Dropout(0.2)(x)
        outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)
        
        self.model = keras.Model(inputs, outputs)
        
        # Compile
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return self.model
    
    def prepare_sample_data(self):
        """
        Generate synthetic dataset for demonstration
        In production, use real images from Kaggle or custom collection
        """
        print("Generating sample dataset...")
        
        # Simulate 1000 training images and 200 test images
        X_train = np.random.rand(1000, IMG_SIZE, IMG_SIZE, 3) * 255
        y_train = np.random.randint(0, NUM_CLASSES, 1000)
        
        X_test = np.random.rand(200, IMG_SIZE, IMG_SIZE, 3) * 255
        y_test = np.random.randint(0, NUM_CLASSES, 200)
        
        # Add some pattern to make it learnable
        for i in range(len(X_train)):
            X_train[i] = X_train[i] * (y_train[i] + 1) / NUM_CLASSES
        
        for i in range(len(X_test)):
            X_test[i] = X_test[i] * (y_test[i] + 1) / NUM_CLASSES
        
        return X_train, y_train, X_test, y_test
    
    def train(self, X_train, y_train, X_val, y_val):
        """Train the model"""
        print("\nTraining model...")
        
        # Data augmentation for better generalization
        data_augmentation = keras.Sequential([
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
        ])
        
        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=3,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=2
            )
        ]
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            batch_size=BATCH_SIZE,
            epochs=EPOCHS,
            callbacks=callbacks,
            verbose=1
        )
        
        return self.history
    
    def evaluate(self, X_test, y_test):
        """Evaluate model performance"""
        print("\nEvaluating model...")
        
        test_loss, test_acc = self.model.evaluate(X_test, y_test, verbose=0)
        
        print(f"Test Accuracy: {test_acc:.4f}")
        print(f"Test Loss: {test_loss:.4f}")
        
        # Get predictions for confusion analysis
        predictions = self.model.predict(X_test)
        predicted_classes = np.argmax(predictions, axis=1)
        
        return test_acc, test_loss, predicted_classes
    
    def convert_to_tflite(self, model_name='recyclables_model'):
        """
        Convert Keras model to TensorFlow Lite format
        Apply optimizations for edge deployment
        """
        print("\nConverting to TensorFlow Lite...")
        
        # Create converter
        converter = tf.lite.TFLiteConverter.from_keras_model(self.model)
        
        # Apply optimizations
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        
        # Quantization for smaller model size and faster inference
        # Post-training quantization reduces model size by 4x
        converter.target_spec.supported_types = [tf.float16]
        
        # Convert
        tflite_model = converter.convert()
        
        # Save the model
        tflite_filename = f'{model_name}.tflite'
        with open(tflite_filename, 'wb') as f:
            f.write(tflite_model)
        
        # Get model sizes
        keras_size = os.path.getsize(f'{model_name}_temp.h5') if os.path.exists(f'{model_name}_temp.h5') else 0
        self.model.save(f'{model_name}_temp.h5')
        keras_size = os.path.getsize(f'{model_name}_temp.h5')
        tflite_size = os.path.getsize(tflite_filename)
        
        print(f"Original Keras model size: {keras_size / 1024:.2f} KB")
        print(f"TFLite model size: {tflite_size / 1024:.2f} KB")
        print(f"Size reduction: {(1 - tflite_size/keras_size) * 100:.1f}%")
        
        return tflite_filename, tflite_model
    
    def test_tflite_inference(self, tflite_model, X_test):
        """
        Test TFLite model inference speed and accuracy
        """
        print("\nTesting TFLite model inference...")
        
        # Load TFLite model
        interpreter = tf.lite.Interpreter(model_content=tflite_model)
        interpreter.allocate_tensors()
        
        # Get input and output details
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        
        # Test on a few samples
        num_test_samples = min(50, len(X_test))
        inference_times = []
        
        for i in range(num_test_samples):
            # Prepare input
            input_data = np.expand_dims(X_test[i], axis=0).astype(np.float32)
            
            # Set input tensor
            interpreter.set_tensor(input_details[0]['index'], input_data)
            
            # Run inference and measure time
            import time
            start_time = time.time()
            interpreter.invoke()
            inference_time = (time.time() - start_time) * 1000  # Convert to ms
            inference_times.append(inference_time)
            
            # Get output
            output_data = interpreter.get_tensor(output_details[0]['index'])
        
        avg_inference_time = np.mean(inference_times)
        print(f"Average inference time: {avg_inference_time:.2f} ms")
        print(f"Inference FPS: {1000/avg_inference_time:.1f}")
        
        return avg_inference_time
    
    def plot_training_history(self):
        """Visualize training progress"""
        if self.history is None:
            print("No training history available")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Accuracy plot
        ax1.plot(self.history.history['accuracy'], label='Training Accuracy')
        ax1.plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        ax1.set_title('Model Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True)
        
        # Loss plot
        ax2.plot(self.history.history['loss'], label='Training Loss')
        ax2.plot(self.history.history['val_loss'], label='Validation Loss')
        ax2.set_title('Model Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig('training_history.png', dpi=150)
        print("Training history saved to training_history.png")


def main():
    """Main execution pipeline"""
    
    # Initialize classifier
    classifier = RecyclablesClassifier()
    
    # Create model
    print("=" * 60)
    print("EDGE AI RECYCLABLES CLASSIFICATION PIPELINE")
    print("=" * 60)
    
    model = classifier.create_lightweight_model()
    print(f"\nModel created with {model.count_params():,} parameters")
    
    # Prepare data
    X_train, y_train, X_test, y_test = classifier.prepare_sample_data()
    
    # Split training data for validation
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42
    )
    
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Test samples: {len(X_test)}")
    
    # Train model
    classifier.train(X_train, y_train, X_val, y_val)
    
    # Evaluate
    test_acc, test_loss, predictions = classifier.evaluate(X_test, y_test)
    
    # Convert to TFLite
    tflite_filename, tflite_model = classifier.convert_to_tflite()
    
    # Test TFLite inference
    avg_time = classifier.test_tflite_inference(tflite_model, X_test)
    
    # Plot training history
    classifier.plot_training_history()
    
    # Summary report
    print("\n" + "=" * 60)
    print("DEPLOYMENT SUMMARY")
    print("=" * 60)
    print(f"✓ Model trained successfully")
    print(f"✓ Test Accuracy: {test_acc:.4f}")
    print(f"✓ Model converted to TFLite: {tflite_filename}")
    print(f"✓ Average inference time: {avg_time:.2f} ms")
    print(f"✓ Real-time capable: {'Yes' if avg_time < 100 else 'No'}")
    
    print("\n📱 EDGE DEPLOYMENT BENEFITS:")
    print("  • Sub-100ms inference enables real-time classification")
    print("  • No internet required - works offline")
    print("  • Privacy preserved - images never leave device")
    print("  • Low power consumption suitable for battery devices")
    print("  • Reduced bandwidth and cloud costs")
    
    return classifier, tflite_filename


if __name__ == "__main__":
    classifier, model_path = main()
    
    print(f"\n✅ TFLite model ready for deployment: {model_path}")
    print("   Deploy to: Raspberry Pi, Android, iOS, Microcontrollers")
