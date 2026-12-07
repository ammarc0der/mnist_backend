from pathlib import Path
from io import BytesIO

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps, UnidentifiedImageError
from flask import Flask, request, jsonify
from flask_cors import CORS


app = Flask(__name__)

CORS(app, resources={
    r"/predict": {"origins": [r"http://localhost:\d+", r"http://127\.0\.0\.1:\d+"]},
    r"/health": {"origins": [r"http://localhost:\d+", r"http://127\.0\.0\.1:\d+"]},
})

MODEL_PATH = Path(__file__).with_name("mnist_digit_cnn.keras")
model = tf.keras.models.load_model(MODEL_PATH)


def prepare_image(image_bytes):
    image = Image.open(BytesIO(image_bytes)).convert("L")

    # صورة الورقة عادةً خلفيتها بيضاء والرقم داكن؛ نعكس الألوان لتشبه MNIST
    if np.asarray(image).mean() > 127:
        image = ImageOps.invert(image)

    image = ImageOps.autocontrast(image)
    mask = image.point(lambda pixel: 255 if pixel > 40 else 0)
    bounds = mask.getbbox()

    if bounds is None:
        raise ValueError("لم أجد رقمًا واضحًا في الصورة.")

    image = image.crop(bounds)
    image.thumbnail((20, 20), Image.Resampling.LANCZOS)

    canvas = Image.new("L", (28, 28), 0)
    position = ((28 - image.width) // 2, (28 - image.height) // 2)
    canvas.paste(image, position)

    pixels = np.asarray(canvas, dtype=np.float32) / 255.0
    return pixels.reshape(1, 28, 28, 1)


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.post("/predict")
def predict():
    uploaded_image = request.files.get("image")

    if uploaded_image is None:
        return jsonify({"error": "أرسل الصورة في حقل اسمه image"}), 400

    try:
        image_input = prepare_image(uploaded_image.read())
        probabilities = model.predict(image_input, verbose=0)[0]
        digit = int(np.argmax(probabilities))
        confidence = float(probabilities[digit])

        return jsonify({
            "digit": digit,
            "confidence": round(confidence, 4),
            "probabilities": [round(float(p), 4) for p in probabilities],
        })

    except (UnidentifiedImageError, ValueError) as error:
        return jsonify({"error": str(error)}), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=False)