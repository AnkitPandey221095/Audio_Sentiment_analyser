from flask import Flask, render_template, jsonify, request, send_from_directory
import tensorflow as tf
import numpy as np
import librosa
import soundfile as sf
import os
import pickle
# from pydub import AudioSegment

from utils.stream_handler import record_audio
from utils.preprocess import extract_features

app = Flask(__name__)

# ===== Load model + LabelEncoder =====
model = tf.keras.models.load_model(
    "model/sentiment_model.keras",
    compile=False
)
le = pickle.load(open("model/le.pkl", "rb"))  # <-- load encoder
# Now labels will match EXACT training order automatically

UPLOAD_FOLDER = "uploads"
RECORDINGS_FOLDER = "recordings"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RECORDINGS_FOLDER, exist_ok=True)


@app.route("/")
def index():
    return render_template("index.html")


# 🎤 1) Live Recording route
@app.route("/predict", methods=["GET"])
def predict():
    audio = record_audio(duration=3)  # np array
    file_path = f"{RECORDINGS_FOLDER}/latest_recording.wav"
    sf.write(file_path, audio, 16000)

    # Feature extraction
    feat = extract_features(file_path)
    feat = np.array(feat).reshape(1,200,248)  # MATCH MODEL INPUT

    pred = model.predict(feat)
    class_index = np.argmax(pred)
    pred_label = le.inverse_transform([class_index])[0]  # <-- CORRECT MAPPING
    confidence = float(np.max(pred))

    return jsonify({
        "sentiment": pred_label,
        "confidence": round(confidence * 100, 2),
        "audio_url": "/recordings/latest_recording.wav"
    })


#File type conversion

# def convert_to_wav(input_path):
#     wav_path = os.path.splitext(input_path)[0] + ".wav"

#     audio = AudioSegment.from_file(input_path)
#     audio.export(wav_path, format="wav")

#     return wav_path


# 📁 2) File Upload route
@app.route("/upload", methods=["POST"])
def upload():
    
    file = request.files.get("audio")

    if file is None:
        return jsonify({"error": "No audio file detected"}), 400

    path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(path)

    try:
        feat = extract_features(path)
        feat = np.array(feat).reshape(1, 200, 248)

        pred = model.predict(feat)
        class_index = np.argmax(pred)
        pred_label = le.inverse_transform([class_index])[0]
        confidence = float(np.max(pred))

        return jsonify({
            "sentiment": pred_label,
            "confidence": round(confidence * 100, 2)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# Serve audio files
@app.route("/uploads/<filename>")
def serve_uploaded(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)

@app.route("/recordings/<filename>")
def serve_recording(filename):
    return send_from_directory(RECORDINGS_FOLDER, filename)


if __name__ == "__main__":
    app.run(debug=True)
