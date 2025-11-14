import os
import shutil
import tempfile
from contextlib import suppress
from pathlib import Path

import torch
import whisper
from flask import Flask, request, jsonify
from flask_cors import CORS  # Enable frontend-backend communication

app = Flask(__name__)
CORS(app)

@app.route("/")
def index():
    return "Flask backend is running. Use the React frontend at http://localhost:3000"

def ensure_ffmpeg_on_path() -> bool:
    """Ensure ffmpeg is available to Whisper; try common install locations on Windows."""
    if shutil.which("ffmpeg"):
        return True

    candidate_dirs = []

    manual_hint = os.environ.get("FFMPEG_DIR")
    if manual_hint:
        candidate_dirs.append(Path(manual_hint))

    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        winget_root = Path(local_app_data) / "Microsoft" / "WinGet" / "Packages"
        if winget_root.exists():
            candidate_dirs.extend(winget_root.glob("**/ffmpeg*/bin"))

    program_files = os.environ.get("ProgramFiles")
    if program_files:
        candidate_dirs.append(Path(program_files) / "ffmpeg" / "bin")

    for folder in candidate_dirs:
        ffmpeg_executable = folder / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
        if ffmpeg_executable.exists():
            os.environ["PATH"] = f"{str(folder)}{os.pathsep}{os.environ.get('PATH', '')}"
            return True

    return False


FFMPEG_READY = ensure_ffmpeg_on_path()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Load ASR model once (medium model provides higher accuracy; prefers GPU when available)
model = whisper.load_model("medium", device=DEVICE)

@app.route("/transcribe", methods=["POST"])
def transcribe_audio():
    if "audio" not in request.files:
        return jsonify({"error": "No audio file provided"}), 400

    if not FFMPEG_READY and shutil.which("ffmpeg") is None:
        return (
            jsonify(
                {
                    "error": (
                        "FFmpeg binary is missing. Install FFmpeg and ensure it is on PATH, "
                        "then restart the Flask server."
                    )
                }
            ),
            500,
        )

    file = request.files["audio"]
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp:
        file.save(temp.name)
        temp_path = temp.name
        try:
            res = model.transcribe(temp_path)
            text = res.get("text", "")
            return jsonify({"transcript": text})
        except Exception as e:
            return jsonify({"error": str(e)}), 500
        finally:
            with suppress(FileNotFoundError, PermissionError):
                os.remove(temp_path)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
