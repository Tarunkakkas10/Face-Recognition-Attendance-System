from flask import Flask, jsonify
from flask_cors import CORS
import subprocess
import os

app = Flask(__name__)

# Allow requests from frontend
CORS(app)

# Project root directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def run_script(script_name):
    try:
        script_path = os.path.join(BASE_DIR, script_name)

        print(f"\n[INFO] Running: {script_path}")

        subprocess.Popen(
            ["python", script_path],
            cwd=BASE_DIR,
            creationflags=subprocess.CREATE_NEW_CONSOLE
        )

        return True

    except Exception as e:
        print(f"[ERROR] {e}")
        return False


@app.route("/")
def home():
    return jsonify({
        "status": "Backend Running",
        "message": "Face Recognition Attendance System"
    })


@app.route("/collect")
def collect():
    return jsonify({
        "success": run_script("collect_faces.py")
    })


@app.route("/train")
def train():
    return jsonify({
        "success": run_script("train_model.py")
    })


@app.route("/attendance")
def attendance():
    return jsonify({
        "success": run_script("main.py")
    })


@app.route("/recognize")
def recognize():
    return jsonify({
        "success": run_script("recognize.py")
    })


@app.route("/export")
def export():
    return jsonify({
        "success": run_script("export_to_excel.py")
    })


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )