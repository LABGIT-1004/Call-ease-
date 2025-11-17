import os
import shutil
import tempfile
from contextlib import suppress
from pathlib import Path

import torch
import whisper
from io import BytesIO
from typing import Optional

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS  # Enable frontend-backend communication
from fpdf import FPDF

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


def build_pdf(transcript: str, metadata: Optional[dict] = None) -> BytesIO:
    """Render a simple call-report PDF in memory."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    title = (metadata or {}).get("callTitle") or "Call Transcript"
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 12, title, ln=True)
    pdf.ln(4)

    details = []
    if metadata:
        for label, key in (
            ("Call Date", "callDate"),
            ("Agent", "agentName"),
            ("Customer", "customerName"),
            ("Reference", "referenceId"),
        ):
            value = metadata.get(key)
            if value:
                details.append((label, value))

        notes = metadata.get("notes") or ""
    else:
        notes = ""

    pdf.set_font("Helvetica", size=12)
    for label, value in details:
        pdf.set_font("Helvetica", "B", 12)
        pdf.write(8, f"{label}: ")
        pdf.set_font("Helvetica", size=12)
        pdf.multi_cell(0, 8, str(value))
    if details:
        pdf.ln(2)

    if notes:
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, "Notes:", ln=True)
        pdf.set_font("Helvetica", size=12)
        pdf.multi_cell(0, 8, notes)
        pdf.ln(2)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Transcript:", ln=True)
    pdf.set_font("Helvetica", size=12)
    for paragraph in transcript.splitlines() or [transcript]:
        text = paragraph.strip() or "—"
        pdf.multi_cell(0, 8, text)
        pdf.ln(1)

    # FPDF returns latin-1 encoded str; convert to bytes buffer the client can download.
    output = pdf.output(dest="S")
    if isinstance(output, str):
        output_bytes = output.encode("latin-1")
    else:
        output_bytes = bytes(output)

    pdf_bytes = BytesIO(output_bytes)
    pdf_bytes.seek(0)
    return pdf_bytes


@app.route("/generate-pdf", methods=["POST"])
def generate_pdf():
    payload = request.get_json(silent=True) or {}
    transcript = (payload.get("transcript") or "").strip()
    if not transcript:
        return jsonify({"error": "Transcript text is required to build the PDF."}), 400

    metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
    pdf_buffer = build_pdf(transcript, metadata)

    filename_hint = metadata.get("referenceId") or metadata.get("callTitle") or "call-transcript"
    sanitized = [
        ch.lower() if ch.isalnum() else "-"
        for ch in filename_hint.strip()
    ]
    safe_name = "".join(sanitized).strip("-") or "call-transcript"
    download_name = f"{safe_name}.pdf"

    return send_file(
        pdf_buffer,
        mimetype="application/pdf",
        as_attachment=True,
        download_name=download_name,
    )

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
