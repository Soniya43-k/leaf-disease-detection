from flask import Flask, request, jsonify, render_template
import tensorflow as tf
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np
import json
import os

app = Flask(__name__)

# Load the trained model
MODEL_PATH = "leaf_disease_model.h5"
model = tf.keras.models.load_model(MODEL_PATH)

# Load class indices
with open("class_indices.json", "r") as f:
    class_indices = json.load(f)
class_labels = list(class_indices.keys())

def process_image(image_path):
    """Preprocess the image for model prediction."""
    img = load_img(image_path, target_size=(224, 224))
    img = img_to_array(img) / 255.0
    img = np.expand_dims(img, axis=0)
    return img

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"})
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"})
    
    file_path = "temp.jpg"
    file.save(file_path)
    
    # Process and predict
    img = process_image(file_path)
    preds = model.predict(img)
    predicted_class = class_labels[np.argmax(preds)]
    confidence = np.max(preds)
    
    response = {
        "disease": predicted_class,
        "confidence": float(confidence)
    }
    return jsonify(response)

if __name__ == '__main__':
    app.run(debug=True)
