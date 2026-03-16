import tensorflow as tf

# Load the trained model
model = tf.keras.models.load_model(r'C:\Users\hithe\FER_Project\model\best_model.h5')

print("Model loaded successfully!")

# Convert to TFLite
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]

tflite_model = converter.convert()

# Save the TFLite model
with open(r'C:\Users\hithe\FER_Project\model\emotion_model.tflite', 'wb') as f:
    f.write(tflite_model)

print("TFLite model saved as emotion_model.tflite")
print(f"Model size: {len(tflite_model) / 1024:.1f} KB")