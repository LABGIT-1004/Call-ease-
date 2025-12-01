import json
import logging
import os
import re
import shutil
import tempfile
import uuid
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
    import boto3
    from botocore.exceptions import NoCredentialsError, PartialCredentialsError
except ImportError:
    boto3 = None

try:
    from dotenv import load_dotenv  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    load_dotenv = None

if load_dotenv:
    load_dotenv()

# import google.generativeai as genai  # type: ignore

genai = None

app = Flask(__name__)
CORS(app)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    logger.addHandler(handler)

# S3 Configuration
AWS_ACCESS_KEY_ID = os.environ.get("AWS_ACCESS_KEY_ID")
AWS_SECRET_ACCESS_KEY = os.environ.get("AWS_SECRET_ACCESS_KEY")
AWS_REGION = os.environ.get("AWS_REGION", "ap-south-1")
S3_BUCKET_NAME = os.environ.get("S3_BUCKET_NAME")

logger.info(f"Environment check - AWS_ACCESS_KEY_ID: {bool(AWS_ACCESS_KEY_ID)}")
logger.info(f"Environment check - AWS_SECRET_ACCESS_KEY: {bool(AWS_SECRET_ACCESS_KEY)}")
logger.info(f"Environment check - S3_BUCKET_NAME: {S3_BUCKET_NAME}")

# Initialize S3 client
s3_client = None
if boto3 and AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY and S3_BUCKET_NAME:
    try:
        s3_client = boto3.client(
            's3',
            aws_access_key_id=AWS_ACCESS_KEY_ID,
            aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
            region_name=AWS_REGION
        )
        logger.info("S3 client initialized successfully")
    except Exception as exc:
        logger.warning("S3 client initialization failed: %s", exc)
        s3_client = None
else:
    logger.warning("S3 client not initialized - missing environment variables")
    logger.warning(f"boto3 available: {boto3 is not None}")
    logger.warning(f"AWS_ACCESS_KEY_ID: {bool(AWS_ACCESS_KEY_ID)}")
    logger.warning(f"AWS_SECRET_ACCESS_KEY: {bool(AWS_SECRET_ACCESS_KEY)}")
    logger.warning(f"S3_BUCKET_NAME: {bool(S3_BUCKET_NAME)}")

# In-memory status store (use database for production)
processing_status = {}

@app.route("/")
def index():
    return "Flask backend is running. Use the React frontend at http://localhost:3000"

@app.route("/status/<request_id>", methods=["GET"])
def get_status(request_id):
    """Check the status of a processing request."""
    if request_id not in processing_status:
        return jsonify({"error": "Request ID not found"}), 404
    
    return jsonify(processing_status[request_id])

def upload_to_s3(file_obj, s3_key):
    """Upload a file or BytesIO object to S3 and return the URL."""
    # Create S3 client locally to avoid global variable issues
    if not boto3:
        raise Exception("boto3 not available")
    
    if not AWS_ACCESS_KEY_ID or not AWS_SECRET_ACCESS_KEY or not S3_BUCKET_NAME:
        raise Exception("AWS credentials not configured")
    
    try:
        s3_client = boto3.client(
            's3',
            aws_access_key_id=AWS_ACCESS_KEY_ID,
            aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
            region_name=AWS_REGION
        )
    except Exception as e:
        logger.error(f"Failed to create S3 client: {e}")
        raise Exception("S3 client creation failed")
    
    try:
        if hasattr(file_obj, 'read'):  # BytesIO object
            s3_client.put_object(
                Bucket=S3_BUCKET_NAME,
                Key=s3_key,
                Body=file_obj.getvalue()
            )
        else:  # File path
            s3_client.upload_file(file_obj, S3_BUCKET_NAME, s3_key)
        
        url = f"https://{S3_BUCKET_NAME}.s3.{AWS_REGION}.amazonaws.com/{s3_key}"
        logger.info(f"S3 upload successful: {url}")
        return url
    except Exception as e:
        logger.error("S3 upload failed: %s", e)
        raise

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


def build_intelligent_dialogue_segments(text: str) -> List[Dict[str, str]]:
    """Build dialogue segments using content analysis and contextual clues."""
    sentences = split_into_sentences(text)
    if not sentences:
        return []

    segments: List[Dict[str, str]] = []

    # Keywords that strongly indicate agent vs customer
    agent_keywords = {
        'greeting': ['hello', 'hi', 'thank you for calling', 'how can i help', 'how may i assist'],
        'professional': ['i understand', 'let me check', 'i\'ll help', 'certainly', 'absolutely', 'i apologize', 'we can', 'our policy', 'i\'ll transfer', 'please hold'],
        'questions': ['may i have', 'can you provide', 'what is your', 'could you tell me'],
        'solutions': ['you can try', 'the solution is', 'you should', 'please try', 'let me guide']
    }

    customer_keywords = {
        'problems': ['the problem is', 'it doesn\'t work', 'i can\'t', 'it\'s not working', 'i need help', 'this is broken'],
        'requests': ['can you help', 'please help', 'i want to', 'i need to', 'could you'],
        'complaints': ['this is unacceptable', 'i\'m frustrated', 'this is terrible', 'why can\'t you'],
        'information': ['my name is', 'my account', 'my order', 'my phone number', 'my email']
    }

    def score_sentence_for_speaker(sentence: str, speaker_type: str) -> float:
        """Score how likely a sentence is from a particular speaker type."""
        sentence_lower = sentence.lower()
        score = 0.0

        keywords = agent_keywords if speaker_type == 'agent' else customer_keywords

        for category, words in keywords.items():
            for word in words:
                if word in sentence_lower:
                    # Weight different categories differently
                    weights = {'greeting': 2.0, 'professional': 1.5, 'solutions': 1.5, 'problems': 1.5, 'complaints': 2.0}
                    score += weights.get(category, 1.0)

        return score

    def determine_speaker(sentence: str, context_history: List[str]) -> str:
        """Determine the most likely speaker for a sentence."""
        agent_score = score_sentence_for_speaker(sentence, 'agent')
        customer_score = score_sentence_for_speaker(sentence, 'customer')

        # If one speaker has a clear advantage, use that
        if agent_score > customer_score + 1.0:
            return 'agent'
        elif customer_score > agent_score + 1.0:
            return 'customer'

        # Use context from previous speakers (calls typically alternate)
        if context_history and len(context_history) >= 2:
            # Look at the last 2 speakers to detect pattern
            recent_speakers = context_history[-2:]
            if len(set(recent_speakers)) == 1:  # Same speaker twice, probably should switch
                return 'customer' if recent_speakers[-1] == 'agent' else 'agent'

        # Default to alternating pattern
        return SPEAKER_SEQUENCE[len(context_history) % len(SPEAKER_SEQUENCE)]

    context_history = []
    current_speaker = None
    current_text = []

    for sentence in sentences:
        predicted_speaker = determine_speaker(sentence, context_history)

        # If speaker changed, save the previous segment
        if current_speaker and predicted_speaker != current_speaker and current_text:
            segments.append({
                "speaker": current_speaker,
                "text": " ".join(current_text)
            })
            current_text = []

        current_speaker = predicted_speaker
        current_text.append(sentence)
        context_history.append(predicted_speaker)

    # Add the last segment
    if current_speaker and current_text:
        segments.append({
            "speaker": current_speaker,
            "text": " ".join(current_text)
        })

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


def analyze_with_gemini(transcript: str, context_info: str = "") -> Optional[Dict[str, Any]]:
    if not transcript or not transcript.strip():
        return None
    if _gemini_model is None:
        return None

    prompt = (
        "You are an expert at analyzing customer service call transcripts and identifying speakers. "
        "In a typical customer service call, there are usually only 2 speakers: the AGENT (support representative) and the CUSTOMER (caller). "
        "\n\nSPEAKER IDENTIFICATION RULES:"
        "\n- AGENT: Uses professional language, provides solutions, asks clarifying questions, uses phrases like 'I can help you', 'Let me check that', 'I'll transfer you', 'Thank you for calling'"
        "\n- CUSTOMER: Asks questions, expresses problems, provides information about their issue, uses phrases like 'I need help', 'The problem is', 'Can you help me'"
        "\n- Look for contextual clues: agents often greet, apologize, offer solutions; customers often complain, explain issues, ask for help"
        "\n- If uncertain, consider the flow: calls typically start with agent greeting, then customer explains problem, then back-and-forth dialogue"
        "\n\nIMPORTANT: Break the conversation into logical segments where speakers change. Don't just alternate sentences - use content and context to determine who is speaking."
        f"{context_info}"
        "\n\nReturn a STRICT JSON object with keys: segments, sentiment, speakerLabels, summary, agentScore. "
        "\nsegments is an array of objects with speaker (\"agent\" or \"customer\") and text fields. Each segment should be a complete thought or response from one speaker."
        "\nsentiment has overall, agent, customer entries each with score (number between -1 and 1), scorePct (0-100), label (Polite, Neutral, Rude). "
        "\nspeakerLabels maps the canonical keys agent/customer to human friendly display names. "
        "\nsummary is a concise 1-2 sentence recap. "
        "\nagentScore is an integer 0-100 reflecting how polite/professional the agent behaved. "
        "\nUse exact lowercase keys agent and customer for segments.speaker values. "
        "\n\nTranscript follows:\n\n"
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
    logger.info(f"Transcribe called - S3 client available: {s3_client is not None}")
    request_id = str(uuid.uuid4())
    
    # Initialize status
    processing_status[request_id] = {
        "status": "uploading",
        "message": "Uploading audio to storage",
        "request_id": request_id
    }
    
    if "audio" not in request.files:
        processing_status[request_id] = {
            "status": "failed",
            "message": "No audio file provided",
            "request_id": request_id
        }
        return jsonify({"error": "No audio file provided", "request_id": request_id}), 400

    if not FFMPEG_READY and shutil.which("ffmpeg") is None:
        processing_status[request_id] = {
            "status": "failed",
            "message": "FFmpeg binary is missing. Install FFmpeg and ensure it is on PATH, then restart the Flask server.",
            "request_id": request_id
        }
        return (
            jsonify(
                {
                    "error": (
                        "FFmpeg binary is missing. Install FFmpeg and ensure it is on PATH, "
                        "then restart the Flask server."
                    ),
                    "request_id": request_id
                }
            ),
            500,
        )

    file = request.files["audio"]
    filename = file.filename or "audio.wav"
    
    # Save file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp:
        file.save(temp.name)
        temp_path = temp.name
        
        try:
            # Upload to S3
            s3_key = f"audio/{request_id}/{filename}"
            audio_url = upload_to_s3(temp_path, s3_key)
            
            processing_status[request_id] = {
                "status": "processing",
                "message": "Transcribing audio",
                "audio_url": audio_url,
                "request_id": request_id
            }
            
            res = model.transcribe(temp_path, word_timestamps=True)
            text = (res.get("text", "") or "").strip()

            # Extract word-level timestamps for pause detection
            word_segments = res.get("segments", [])
            pause_threshold = 1.5  # seconds - typical pause between speakers

            # Analyze pauses to detect potential speaker changes
            pause_positions = []
            if word_segments:
                for i, segment in enumerate(word_segments):
                    words = segment.get("words", [])
                    for j, word in enumerate(words[:-1]):  # Don't check last word
                        current_end = word.get("end", 0)
                        next_start = words[j + 1].get("start", 0)
                        pause_duration = next_start - current_end
                        if pause_duration > pause_threshold:
                            # Found a significant pause - might indicate speaker change
                            pause_positions.append((segment.get("start", 0) + word.get("start", 0)) / 2)

            speaker_labels: Dict[str, str] = {"agent": "Agent 1", "customer": "Agent 2"}
            segments: List[Dict[str, str]] = build_dialogue_segments(text) if text else []
            sentiment = summarize_sentiment(segments)
            analysis_meta: Dict[str, Any] = {"source": "heuristic", "summary": "", "agentScore": None}

            if text:
                # Prepare context for Gemini including pause information
                context_info = ""
                if pause_positions:
                    context_info = f"\n\nAUDIO ANALYSIS: Detected {len(pause_positions)} significant pauses (>1.5s) that may indicate speaker changes at these time positions: {pause_positions[:5]}... "  # Limit to first 5 pauses

                gemini_payload = analyze_with_gemini(text, context_info)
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
                    # Enhanced fallback: Use intelligent dialogue segmentation
                    segments = build_intelligent_dialogue_segments(text)
                    sentiment = summarize_sentiment(segments)
                    analysis_meta = {
                        "source": "intelligent-heuristic",
                        "summary": generate_heuristic_summary(text),
                        "agentScore": sentiment.get("agent", {}).get("scorePct"),
                    }
            else:
                analysis_meta["agentScore"] = sentiment.get("agent", {}).get("scorePct")

            analysis_meta.setdefault("agentScore", sentiment.get("agent", {}).get("scorePct"))
            analysis_meta["agentBehavior"] = sentiment.get("agent", {}).get("label", "Neutral")

            # Generate PDF
            processing_status[request_id] = {
                "status": "generating_pdf",
                "message": "Generating PDF report",
                "request_id": request_id
            }
            
            pdf_buffer = build_pdf(text, {}, segments, sentiment, speaker_labels, analysis_meta)
            
            # Upload PDF to S3
            pdf_s3_key = f"pdfs/{request_id}/call-report.pdf"
            pdf_url = upload_to_s3(pdf_buffer, pdf_s3_key)
            
            processing_status[request_id] = {
                "status": "completed",
                "message": "Analysis complete",
                "transcript": text,
                "segments": segments,
                "sentiment": sentiment,
                "speakerLabels": speaker_labels,
                "analysis": analysis_meta,
                "audio_url": audio_url,
                "pdf_url": pdf_url,
                "request_id": request_id
            }
            
            return jsonify(processing_status[request_id])
            
        except Exception as e:
            processing_status[request_id] = {
                "status": "failed",
                "message": str(e),
                "request_id": request_id
            }
            return jsonify({"error": str(e), "request_id": request_id}), 500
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

    def safe_text(value: Any, chunk: int = 60) -> str:
        """Convert text to latin-1 and break up extremely long tokens to avoid layout errors."""
        raw = str(value or "")
        parts = re.split(r"(\s+)", raw)
        buffered: List[str] = []
        for part in parts:
            if not part:
                continue
            if part.isspace():
                buffered.append(part)
                continue
            slices = [part[i : i + chunk] for i in range(0, len(part), chunk)]
            buffered.append(" ".join(slices))
        normalized = "".join(buffered)
        normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
        normalized = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", normalized)
        normalized = re.sub(r"[\t\f\v]+", " ", normalized)
        return normalized.encode("latin-1", "replace").decode("latin-1")

    metadata = dict(metadata or {})
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    full_width = pdf.w - pdf.l_margin - pdf.r_margin

    title = safe_text(metadata.get("callTitle") or "Call Transcript")
    pdf.set_font("Times", "B", 16)
    pdf.cell(full_width, 12, title, ln=True)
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
                details.append((label, safe_text(value)))

        notes = safe_text(metadata.get("notes") or "")
    else:
        notes = ""

    active_speaker_labels = speaker_labels or (metadata or {}).get("speakerLabels") or {}
    analysis_data = analysis or {}
    summary_text = safe_text(str(analysis_data.get("summary", "")).strip())
    analysis_source = analysis_data.get("source")
    agent_score_value = analysis_data.get("agentScore")
    agent_behavior = analysis_data.get("agentBehavior")

    if isinstance(agent_score_value, str) and agent_score_value.strip():
        try:
            agent_score_value = float(agent_score_value)
        except ValueError:
            agent_score_value = None

    pdf.set_font("Times", size=12)
    for label, value in details:
        pdf.set_font("Times", "B", 12)
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(full_width, 8, safe_text(f"{label}:"))
        pdf.set_font("Times", size=12)
        pdf.set_x(pdf.l_margin)
        safe_value = safe_text(value)
        pdf.multi_cell(full_width, 8, safe_value or "—")
    if details:
        pdf.ln(2)

    if summary_text or agent_score_value is not None or analysis_source:
        pdf.set_font("Times", "B", 12)
        pdf.cell(full_width, 8, "Analysis Summary:", ln=True)
        pdf.set_font("Times", size=12)
        if summary_text:
            pdf.multi_cell(full_width, 8, summary_text)
            pdf.ln(1)
        if agent_score_value is not None:
            pdf.multi_cell(full_width, 8, f"Agent Score: {agent_score_value:.1f}/100")
        if agent_behavior:
            pdf.multi_cell(full_width, 8, safe_text(f"Agent Behaviour: {agent_behavior}"))
        if analysis_source:
            pdf.set_text_color(120, 120, 120)
            pdf.multi_cell(full_width, 6, safe_text(f"Analysis source: {analysis_source}"))
            pdf.set_text_color(0, 0, 0)
        pdf.ln(2)

    if sentiment:
        pdf.set_font("Times", "B", 12)
        pdf.cell(full_width, 8, "Sentiment Summary:", ln=True)
        pdf.set_font("Times", size=9)  # Smaller font to fit content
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
            # Use narrower label cell and smaller line height
            pdf.cell(30, 6, safe_text(f"{display}:"), ln=False)
            pdf.multi_cell(0, 6, safe_text(f"{label} (score: {score_display}, {pct_display}%)"), ln=True)
        pdf.ln(2)

    if notes:
        pdf.set_font("Times", "B", 12)
        pdf.cell(full_width, 8, "Notes:", ln=True)
        pdf.set_font("Times", size=12)
        pdf.multi_cell(full_width, 8, notes)
        pdf.ln(2)

    pdf.set_font("Times", "B", 12)
    pdf.cell(full_width, 8, "Transcript:", ln=True)
    pdf.set_font("Times", size=12)
    for paragraph in transcript.splitlines() or [transcript]:
        text = safe_text(paragraph.strip() or "—")
        pdf.multi_cell(full_width, 8, text)
        pdf.ln(1)

    if segments:
        pdf.ln(2)
        pdf.set_font("Times", "B", 12)
        pdf.cell(full_width, 8, "Dialogue Breakdown:", ln=True)
        pdf.set_font("Times", size=12)
        for segment in segments:
            speaker_key = segment.get("speaker", "")
            speaker_name = active_speaker_labels.get(speaker_key, speaker_key.title())
            line = safe_text(f"{speaker_name}: {segment.get('text', '')}".strip() or "—")
            pdf.multi_cell(full_width, 8, line)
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
    try:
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
    except Exception as e:
        logger.exception("Error generating PDF")
        return jsonify({"error": f"Failed to generate PDF: {str(e)}"}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
