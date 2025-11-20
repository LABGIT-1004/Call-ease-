import json
import logging
import os
import re
import shutil
import tempfile
from contextlib import suppress
from pathlib import Path

import torch
import whisper
from io import BytesIO
from typing import Any, Dict, List, Optional

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS  # Enable frontend-backend communication
from fpdf import FPDF
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

try:
    from dotenv import load_dotenv  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    load_dotenv = None

if load_dotenv:
    load_dotenv()

try:
    import google.generativeai as genai  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    genai = None

app = Flask(__name__)
CORS(app)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    logger.addHandler(handler)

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

GEMINI_MODEL_NAME = os.environ.get("GEMINI_MODEL_NAME", "gemini-1.5-flash")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
_gemini_model = None

if genai and GEMINI_API_KEY:
    try:
        genai.configure(api_key=GEMINI_API_KEY)
        _gemini_model = genai.GenerativeModel(GEMINI_MODEL_NAME)
        logger.info("Gemini generative model ready: %s", GEMINI_MODEL_NAME)
    except Exception as exc:  # pragma: no cover - runtime config issue
        logger.warning("Gemini setup failed: %s", exc)
elif not GEMINI_API_KEY:
    logger.info("Gemini API key not set; falling back to heuristic analysis.")

# Load ASR model once (medium model provides higher accuracy; prefers GPU when available)
model = whisper.load_model("medium", device=DEVICE)

sentiment_analyzer = SentimentIntensityAnalyzer()

SPEAKER_SEQUENCE = ("agent", "customer")


def split_into_sentences(text: str) -> List[str]:
    """Lightweight sentence splitter based on punctuation boundaries."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    sentences = [segment.strip() for segment in parts if segment and segment.strip()]
    return sentences or ([text.strip()] if text.strip() else [])


def generate_heuristic_summary(text: str) -> str:
    """Generate a simple summary by extracting the first few sentences."""
    if not text:
        return ""
    sentences = split_into_sentences(text)
    if len(sentences) <= 2:
        return " ".join(sentences)
    return " ".join(sentences[:2]) + "..."


def build_dialogue_segments(text: str) -> List[Dict[str, str]]:
    """Generate alternating speaker dialogue segments from plain text."""
    sentences = split_into_sentences(text)
    segments: List[Dict[str, str]] = []
    for idx, sentence in enumerate(sentences):
        speaker_key = SPEAKER_SEQUENCE[idx % len(SPEAKER_SEQUENCE)]
        segments.append({"speaker": speaker_key, "text": sentence})
    return segments


def sentiment_label_from_score(score: float) -> str:
    if score >= 0.2:
        return "Polite"
    if score <= -0.2:
        return "Rude"
    return "Neutral"


def to_percentage(score: float) -> float:
    return round((score + 1) * 50, 1)


def summarize_sentiment(segments: List[Dict[str, str]]) -> Dict[str, Dict[str, float | str]]:
    """Compute overall and per-speaker sentiment summary."""
    if not segments:
        empty = {"score": 0.0, "scorePct": 50.0, "label": "Neutral"}
        return {"overall": empty, "agent": empty, "customer": empty}

    overall_scores: List[float] = []
    per_speaker_scores: Dict[str, List[float]] = {speaker: [] for speaker in SPEAKER_SEQUENCE}

    for segment in segments:
        raw_score = sentiment_analyzer.polarity_scores(segment["text"])['compound']
        overall_scores.append(raw_score)
        per_speaker_scores.setdefault(segment["speaker"], []).append(raw_score)

    def wrap(scores: List[float]) -> Dict[str, float | str]:
        if not scores:
            return {"score": 0.0, "scorePct": 50.0, "label": "Neutral"}
        avg = sum(scores) / len(scores)
        return {"score": round(avg, 4), "scorePct": to_percentage(avg), "label": sentiment_label_from_score(avg)}

    return {
        "overall": wrap(overall_scores),
        "agent": wrap(per_speaker_scores.get("agent", [])),
        "customer": wrap(per_speaker_scores.get("customer", [])),
    }


def _normalize_speaker_label(raw: Any, index: int) -> str:
    text = str(raw or "").strip().lower()
    if any(keyword in text for keyword in ("agent", "support", "representative", "advisor")):
        return "agent"
    if any(keyword in text for keyword in ("customer", "client", "caller", "guest", "user")):
        return "customer"
    return SPEAKER_SEQUENCE[index % len(SPEAKER_SEQUENCE)]


def _extract_json_block(raw_text: str) -> Optional[str]:
    if not raw_text:
        return None
    match = re.search(r"\{.*\}", raw_text, re.DOTALL)
    return match.group(0) if match else None


def analyze_with_gemini(transcript: str) -> Optional[Dict[str, Any]]:
    if not transcript or not transcript.strip():
        return None
    if _gemini_model is None:
        return None

    prompt = (
        "You analyze call transcripts for sentiment and behavior. "
        "Pay special attention to rude language, profanity, cuss words, aggressive tone, or disrespectful behavior - these should result in 'Rude' classification and negative scores. "
        "Polite language, professional tone, and courteous behavior should be 'Polite' with positive scores. "
        "Neutral for balanced or indifferent interactions. "
        "Return a STRICT JSON object with keys: segments, sentiment, speakerLabels, summary, agentScore. "
        "segments is an array of objects with speaker (\"agent\" or \"customer\") and text fields. "
        "sentiment has overall, agent, customer entries each with score (number between -1 and 1), scorePct (0-100), label (Polite, Neutral, Rude). "
        "speakerLabels maps the canonical keys agent/customer to human friendly display names. "
        "summary is a concise 1-2 sentence recap. "
        "agentScore is an integer 0-100 reflecting how polite/professional the agent behaved. "
        "Use exact lowercase keys agent and customer for segments.speaker values. "
        "Transcript follows:\n\n"
        f"{transcript.strip()}"
    )

    generation_config = {
        "temperature": 0.2,
        "top_p": 0.95,
        "response_mime_type": "application/json",
    }

    try:
        response = _gemini_model.generate_content(prompt, generation_config=generation_config)
    except Exception as exc:  # pragma: no cover - remote API failure
        logger.warning("Gemini request failed: %s", exc)
        return None

    raw_payload: Optional[str] = None
    if hasattr(response, "text") and response.text:
        raw_payload = response.text
    elif getattr(response, "candidates", None):
        try:
            raw_payload = response.candidates[0].content.parts[0].text  # type: ignore[index]
        except (IndexError, AttributeError, TypeError):  # pragma: no cover - inconsistent SDK response
            raw_payload = None

    if not raw_payload:
        logger.warning("Gemini response was empty")
        return None

    try:
        return json.loads(raw_payload)
    except json.JSONDecodeError:
        json_blob = _extract_json_block(raw_payload)
        if not json_blob:
            logger.warning("Gemini response missing JSON block")
            return None
        try:
            return json.loads(json_blob)
        except json.JSONDecodeError as exc:  # pragma: no cover - malformed response
            logger.warning("Failed to parse Gemini JSON: %s", exc)
            return None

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
            text = (res.get("text", "") or "").strip()

            speaker_labels: Dict[str, str] = {"agent": "Agent 1", "customer": "Agent 2"}
            segments: List[Dict[str, str]] = build_dialogue_segments(text) if text else []
            sentiment = summarize_sentiment(segments)
            analysis_meta: Dict[str, Any] = {"source": "heuristic", "summary": "", "agentScore": None}

            if text:
                gemini_payload = analyze_with_gemini(text)
                if gemini_payload:
                    raw_segments = gemini_payload.get("segments")
                    parsed_segments: List[Dict[str, str]] = []
                    if isinstance(raw_segments, list):
                        for idx, segment in enumerate(raw_segments):
                            if not isinstance(segment, dict):
                                continue
                            normalized_speaker = _normalize_speaker_label(segment.get("speaker"), idx)
                            parsed_segments.append(
                                {
                                    "speaker": normalized_speaker,
                                    "text": str(segment.get("text", "")).strip(),
                                }
                            )
                    if parsed_segments:
                        segments = parsed_segments

                    raw_sentiment = gemini_payload.get("sentiment")
                    if isinstance(raw_sentiment, dict) and raw_sentiment:
                        sentiment = raw_sentiment
                    else:
                        sentiment = summarize_sentiment(segments)

                    raw_labels = gemini_payload.get("speakerLabels")
                    if isinstance(raw_labels, dict):
                        for key, value in raw_labels.items():
                            speaker_key = str(key).strip().lower()
                            if speaker_key in speaker_labels and value:
                                speaker_labels[speaker_key] = str(value)

                    agent_score_val: Optional[float] = None
                    try:
                        agent_score_val = float(gemini_payload.get("agentScore"))
                    except (TypeError, ValueError):
                        agent_score_val = None

                    analysis_meta = {
                        "source": "gemini",
                        "summary": str(gemini_payload.get("summary", "")),
                        "agentScore": round(agent_score_val, 1) if agent_score_val is not None else None,
                    }
                else:
                    # Fallback to heuristic analysis
                    analysis_meta = {
                        "source": "heuristic",
                        "summary": generate_heuristic_summary(text),
                        "agentScore": sentiment.get("agent", {}).get("scorePct"),
                    }
            else:
                analysis_meta["agentScore"] = sentiment.get("agent", {}).get("scorePct")

            analysis_meta.setdefault("agentScore", sentiment.get("agent", {}).get("scorePct"))
            analysis_meta["agentBehavior"] = sentiment.get("agent", {}).get("label", "Neutral")

            return jsonify(
                {
                    "transcript": text,
                    "segments": segments,
                    "sentiment": sentiment,
                    "speakerLabels": speaker_labels,
                    "analysis": analysis_meta,
                }
            )
        except Exception as e:
            return jsonify({"error": str(e)}), 500
        finally:
            with suppress(FileNotFoundError, PermissionError):
                os.remove(temp_path)


def build_pdf(
    transcript: str,
    metadata: Optional[dict] = None,
    segments: Optional[List[Dict[str, str]]] = None,
    sentiment: Optional[dict] = None,
    speaker_labels: Optional[Dict[str, str]] = None,
    analysis: Optional[dict] = None,
) -> BytesIO:
    """Render a call-report PDF with optional metadata, sentiment, and dialogue."""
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

    active_speaker_labels = speaker_labels or (metadata or {}).get("speakerLabels") or {}
    analysis_data = analysis or {}
    summary_text = str(analysis_data.get("summary", "")).strip()
    analysis_source = analysis_data.get("source")
    agent_score_value = analysis_data.get("agentScore")
    agent_behavior = analysis_data.get("agentBehavior")

    if isinstance(agent_score_value, str) and agent_score_value.strip():
        try:
            agent_score_value = float(agent_score_value)
        except ValueError:
            agent_score_value = None

    pdf.set_font("Helvetica", size=12)
    for label, value in details:
        pdf.set_font("Helvetica", "B", 12)
        pdf.write(8, f"{label}: ")
        pdf.set_font("Helvetica", size=12)
        pdf.multi_cell(0, 8, str(value))
    if details:
        pdf.ln(2)

    if summary_text or agent_score_value is not None or analysis_source:
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, "Analysis Summary:", ln=True)
        pdf.set_font("Helvetica", size=12)
        if summary_text:
            pdf.multi_cell(0, 8, summary_text)
            pdf.ln(1)
        if agent_score_value is not None:
            pdf.multi_cell(0, 8, f"Agent Score: {agent_score_value:.1f}/100")
        if agent_behavior:
            pdf.multi_cell(0, 8, f"Agent Behaviour: {agent_behavior}")
        if analysis_source:
            pdf.set_text_color(120, 120, 120)
            pdf.multi_cell(0, 6, f"Analysis source: {analysis_source}")
            pdf.set_text_color(0, 0, 0)
        pdf.ln(2)

    if sentiment:
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, "Sentiment Summary:", ln=True)
        pdf.set_font("Helvetica", size=12)
        labels_map = {
            "overall": "Overall",
            "agent": active_speaker_labels.get("agent", "Agent"),
            "customer": active_speaker_labels.get("customer", "Customer"),
        }
        for key, display in labels_map.items():
            info = sentiment.get(key) if isinstance(sentiment, dict) else None
            if not info:
                continue
            label = info.get("label", "Unknown")
            score = info.get("score", 0)
            pct = info.get("scorePct", 0)
            try:
                score_display = f"{float(score):.2f}"
            except (TypeError, ValueError):
                score_display = str(score)
            try:
                pct_display = f"{float(pct):.1f}"
            except (TypeError, ValueError):
                pct_display = str(pct)
            desc = f"{display}: {label} (score: {score_display}, {pct_display}%)"
            pdf.multi_cell(0, 8, desc)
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

    if segments:
        pdf.ln(2)
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, "Dialogue Breakdown:", ln=True)
        pdf.set_font("Helvetica", size=12)
        for segment in segments:
            speaker_key = segment.get("speaker", "")
            speaker_name = active_speaker_labels.get(speaker_key, speaker_key.title())
            line = f"{speaker_name}: {segment.get('text', '')}".strip()
            pdf.multi_cell(0, 8, line or "—")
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

    raw_segments = payload.get("segments")
    segments: Optional[List[Dict[str, str]]] = None
    if isinstance(raw_segments, list):
        cleaned: List[Dict[str, str]] = []
        for segment in raw_segments:
            if isinstance(segment, dict):
                cleaned.append(
                    {
                        "speaker": str(segment.get("speaker", "")).strip() or SPEAKER_SEQUENCE[0],
                        "text": str(segment.get("text", "")).strip(),
                    }
                )
        segments = cleaned

    sentiment = payload.get("sentiment") if isinstance(payload.get("sentiment"), dict) else None
    speaker_labels = payload.get("speakerLabels") if isinstance(payload.get("speakerLabels"), dict) else None
    if metadata is not None and speaker_labels:
        metadata["speakerLabels"] = speaker_labels

        analysis = payload.get("analysis") if isinstance(payload.get("analysis"), dict) else None
        pdf_buffer = build_pdf(transcript, metadata, segments, sentiment, speaker_labels, analysis)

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
