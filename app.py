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

try:
    from dotenv import load_dotenv
    load_dotenv()  # Load environment variables from .env file
except ImportError:
    pass

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS  # Enable frontend-backend communication
from fpdf import FPDF, XPos, YPos
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

try:
    import boto3
    from botocore.exceptions import NoCredentialsError, PartialCredentialsError
except ImportError:
    boto3 = None

try:
    import anthropic
except ImportError:
    anthropic = None

try:
    import google.generativeai as genai  # type: ignore
except ImportError:
    genai = None
except Exception as e:
    print(f"Warning: Failed to import google.generativeai: {e}")
    genai = None

try:
    from indic_transliteration import sanscript
    from indic_transliteration.sanscript import transliterate
    transliteration_available = True
except ImportError:
    transliteration_available = False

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

GEMINI_MODEL_NAME = os.environ.get("GEMINI_MODEL_NAME", "gemini-1.5-pro")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
CLAUDE_API_KEY = os.environ.get("CLAUDE_API_KEY")
_gemini_model = None
_claude_client = None

if genai and GEMINI_API_KEY:
    try:
        genai.configure(api_key=GEMINI_API_KEY)
        _gemini_model = genai.GenerativeModel(GEMINI_MODEL_NAME)
        logger.info("Gemini generative model ready: %s", GEMINI_MODEL_NAME)
    except Exception as exc:  # pragma: no cover - runtime config issue
        logger.warning("Gemini setup failed: %s", exc)
elif not GEMINI_API_KEY:
    logger.info("Gemini API key not set; falling back to heuristic analysis.")

if anthropic and CLAUDE_API_KEY:
    try:
        _claude_client = anthropic.Anthropic(api_key=CLAUDE_API_KEY)
        logger.info("Claude client ready with Haiku model")
    except Exception as exc:
        logger.warning("Claude setup failed: %s", exc)
elif not CLAUDE_API_KEY:
    logger.info("Claude API key not set; will use Gemini or fallback.")

# Load ASR model once (medium model provides higher accuracy; prefers GPU when available)
model = whisper.load_model("medium", device=DEVICE)

sentiment_analyzer = SentimentIntensityAnalyzer()

SPEAKER_SEQUENCE = ("agent", "customer")


def translate_to_english(text: str) -> str:
    """Translate non-English text to English for summaries."""
    if not text or not text.strip():
        return text

    # Check if text contains non-Latin characters (likely needs translation)
    if not re.match(r'^[\x00-\x7F]*$', text):
        try:
            if _claude_client:
                response = _claude_client.messages.create(
                    model="claude-3-5-haiku-20241022",
                    max_tokens=1000,
                    temperature=0.1,
                    messages=[{
                        "role": "user",
                        "content": f"Translate this text to English. Keep technical terms and proper names as they are, but translate the natural language content. If the text is already in English, return it unchanged. Text: {text}"
                    }]
                )
                translated = response.content[0].text.strip()
                if translated and len(translated) > 10:  # Ensure we got a meaningful translation
                    return translated
        except Exception as e:
            logger.warning(f"Translation failed: {e}")

    return text


def transliterate_for_pdf(text: str) -> str:
    """Transliterate Hindi/Marathi text to Latin script for PDF compatibility."""
    if not text or not transliteration_available:
        return text

    try:
        # Check if text contains Devanagari characters
        if re.search(r'[\u0900-\u097F]', text):
            # Transliterate from Devanagari to ITRANS (Latin script)
            return transliterate(text, sanscript.DEVANAGARI, sanscript.ITRANS)
    except Exception as e:
        logger.warning(f"Transliteration failed: {e}")

    return text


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
        'greeting': ['hello', 'hi', 'thank you for calling', 'how can i help', 'how may i assist', 'welcome to'],
        'professional': ['i understand', 'let me check', 'i\'ll help', 'certainly', 'absolutely', 'i apologize', 'we can', 'our policy', 'i\'ll transfer', 'please hold', 'as per our policy', 'on behalf of'],
        'questions': ['may i have', 'can you provide', 'what is your', 'could you tell me'],
        'solutions': ['you can try', 'the solution is', 'you should', 'please try', 'let me guide']
    }

    customer_keywords = {
        'problems': ['the problem is', 'it doesn\'t work', 'i can\'t', 'it\'s not working', 'i need help', 'this is broken', 'still not'],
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

        # Additional cues
        if speaker_type == 'agent':
            if any(p in sentence_lower for p in ["sir", "ma'am", "welcome to", "as per our policy", "on behalf of"]):
                score += 1.5
            if "we " in sentence_lower or "our " in sentence_lower:
                score += 0.5
        else:  # customer
            if any(p in sentence_lower for p in ["why ", "when will", "still not"]):
                score += 1.0
        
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


def split_text_by_pauses(text: str, word_segments, pause_threshold=1.5):
    """Split text into chunks based on significant pauses."""
    if not word_segments:
        return [text]
    
    # Build a simple mapping of time to character index
    char_index = 0
    time_to_char = {}
    for segment in word_segments:
        words = segment.get("words", [])
        for word in words:
            start_time = word.get("start") or 0
            word_text = word.get("word", "").strip()
            if word_text:
                time_to_char[start_time] = char_index
                char_index += len(word_text) + 1  # +1 for space
    
    # Find pause positions and map to char indices
    pieces = []
    last_char = 0
    for i, segment in enumerate(word_segments):
        words = segment.get("words", [])
        for j, word in enumerate(words[:-1]):
            current_end = word.get("end") or 0
            next_start = words[j + 1].get("start") or 0
            pause_duration = next_start - current_end
            if pause_duration > pause_threshold:
                # Find char index for this pause
                pause_time = (current_end + next_start) / 2
                # Find nearest time in time_to_char
                nearest_time = min(time_to_char.keys(), key=lambda t: abs(t - pause_time))
                split_index = time_to_char[nearest_time]
                if split_index > last_char:
                    pieces.append(text[last_char:split_index].strip())
                    last_char = split_index
    # Add remaining text
    if last_char < len(text):
        pieces.append(text[last_char:].strip())
    return pieces if pieces else [text]


def _normalize_speaker_label(raw: Any, index: int) -> str:
    """Normalize speaker label to canonical form (agent/customer)."""
    if not raw:
        return SPEAKER_SEQUENCE[index % len(SPEAKER_SEQUENCE)]
    text = str(raw).strip().lower()
    if "agent" in text or "support" in text or "representative" in text:
        return "agent"
    if "customer" in text or "client" in text or "caller" in text:
        return "customer"
    return SPEAKER_SEQUENCE[index % len(SPEAKER_SEQUENCE)]


def _extract_json_block(raw_text: str) -> Optional[str]:
    """Extract JSON block from text."""
    if not raw_text:
        return None
    match = re.search(r"\{.*\}", raw_text, re.DOTALL)
    return match.group(0) if match else None


def _validate_llm_payload(payload: Dict[str, Any]) -> bool:
    """Validate LLM response payload for required keys and types."""
    if not isinstance(payload.get("segments"), list):
        return False
    if "summary" not in payload or not isinstance(payload["summary"], str):
        return False
    if not isinstance(payload.get("sentiment"), dict):
        return False
    if not isinstance(payload.get("speakerLabels"), dict):
        return False
    if "agentScore" not in payload:
        return False
    return True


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
        "\n\nDIALOGUE SEPARATION INSTRUCTIONS:"
        "\n- Analyze the entire transcript and identify natural breaks where the speaker changes."
        "\n- Each segment should contain consecutive text from ONE speaker until the other speaker starts."
        "\n- Do NOT alternate sentences arbitrarily; group related statements from the same speaker together."
        "\n- For short transcripts, still separate into segments if there are clear speaker changes."
        "\n- If the transcript is incomplete, still provide segments for the available content."
        f"{context_info}"
        "\n\nReturn a STRICT JSON object with keys: segments, sentiment, speakerLabels, summary, agentScore. "
        "\nsegments is an array of objects with speaker (\"agent\" or \"customer\") and text fields. Each segment should be a complete thought or response from one speaker."
        "\nsentiment has overall, agent, customer entries each with score (number between -1 and 1), scorePct (0-100), label (Polite, Neutral, Rude). "
        "\nspeakerLabels maps the canonical keys agent/customer to human friendly display names. "
        "\nsummary is a comprehensive summary in 4-6 sentences that captures: the full customer request/issue, all agent actions and responses, key details exchanged (names, addresses, products, etc.), the resolution/outcome, and any follow-up. Make it detailed and accurate, covering the entire transcript. If the transcript is partial, summarize what's available and note it's incomplete."
        "\nagentScore is an integer 0-100 reflecting how polite/professional the agent behaved, based on language, helpfulness, and resolution."
        "\nUse exact lowercase keys agent and customer for segments.speaker values. "
        "\n\nExample segments for a call:"
        "\n[{\"speaker\": \"agent\", \"text\": \"Thank you for calling Martha's Flowers. How can I help you today?\"}, {\"speaker\": \"customer\", \"text\": \"I'd like to order flowers for my mother's birthday.\"}, {\"speaker\": \"agent\", \"text\": \"That sounds wonderful. What type of flowers are you interested in?\"}]"
        "\n\nExample of a good summary: 'The customer called Martha's Flowers to order flowers. The agent greeted and asked for details. The customer requested red roses and provided personal information including name, phone, email, and shipping address. The agent confirmed the order for one dozen long stem red roses totaling $40, to be shipped within 24 hours. The customer confirmed delivery time and ended the call. The agent thanked the customer and wished a nice day.'"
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

def analyze_with_claude(transcript: str, context_info: str = "") -> Optional[Dict[str, Any]]:
    """Analyze transcript using Claude Haiku 3.5 for improved accuracy."""
    if not transcript or not transcript.strip():
        return None
    if _claude_client is None:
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
        "\nsummary is a comprehensive summary in 4-6 sentences that captures: the full customer request/issue, all agent actions and responses, key details exchanged (names, addresses, products, etc.), the resolution/outcome, and any follow-up. If the transcript is partial, summarize what's available and note it's incomplete."
        "\nagentScore is an integer 0-100 reflecting how polite/professional the agent behaved. "
        "\nUse exact lowercase keys agent and customer for segments.speaker values. "
        "\n\nExample of a good summary: 'The customer called about billing issues with their recent purchase. The agent apologized for the inconvenience, verified the account details, and issued a refund. The call ended with the customer satisfied and the agent offering to follow up in 24 hours.'"
        "\n\nTranscript follows:\n\n"
        f"{transcript.strip()}"
    )

    try:
        response = _claude_client.messages.create(
            model="claude-3-5-haiku-20241022",
            max_tokens=4000,
            temperature=0.2,
            system="You are a helpful assistant that analyzes customer service call transcripts. Always respond with valid JSON.",
            messages=[
                {"role": "user", "content": prompt}
            ]
        )
        
        raw_payload = response.content[0].text.strip()
        logger.info(f"Claude response received, length: {len(raw_payload)}")
        
        # Extract JSON from response
        try:
            return json.loads(raw_payload)
        except json.JSONDecodeError:
            # Try to extract JSON block
            json_match = re.search(r'\{.*\}', raw_payload, re.DOTALL)
            if json_match:
                try:
                    return json.loads(json_match.group())
                except json.JSONDecodeError:
                    pass
            logger.warning("Failed to parse Claude JSON response")
            return None
            
    except Exception as exc:
        logger.warning("Claude request failed: %s", exc)
        return None

@app.route("/transcribe", methods=["POST"])
def transcribe_audio():
    logger.info(f"Transcribe called - S3 client available: {s3_client is not None} - Remote addr: {request.remote_addr}")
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
            file_size = os.path.getsize(temp_path)
        except Exception:
            file_size = None
        logger.info(f"Saved upload to temporary path: {temp_path} (size={file_size})")
        
        try:
            # Upload to S3
            s3_key = f"audio/{request_id}/{filename}"
            try:
                audio_url = upload_to_s3(temp_path, s3_key)
            except Exception as s3_err:
                logger.error(f"S3 upload failed: {s3_err}")
                # Don't let S3 failure break transcription flow; continue but clear audio_url
                audio_url = None
            
            # Validate audio file before transcription
            try:
                import subprocess
                # Check if file is valid audio using ffprobe
                result = subprocess.run([
                    'ffprobe', '-v', 'quiet', '-print_format', 'json', '-show_format', '-show_streams', temp_path
                ], capture_output=True, text=True, timeout=10)
                
                if result.returncode != 0:
                    raise Exception(f"Invalid audio file: ffprobe failed with {result.stderr}")
                
                import json
                probe_data = json.loads(result.stdout)
                duration = float(probe_data.get('format', {}).get('duration', 0))
                
                if duration == 0:
                    raise Exception("Audio file appears to be empty or invalid")
                if duration > 3600:  # 1 hour limit
                    raise Exception(f"Audio file too long: {duration:.1f}s (max 1 hour)")
                    
                logger.info(f"Audio validation passed: duration={duration:.1f}s")
                
            except subprocess.TimeoutExpired:
                raise Exception("Audio validation timed out")
            except json.JSONDecodeError:
                raise Exception("Failed to parse audio file information")
            except Exception as validation_error:
                logger.error(f"Audio validation failed: {validation_error}")
                raise
            
            try:
                res = model.transcribe(temp_path, language="en", word_timestamps=True)
                text = (res.get("text", "") or "").strip()
                # No transliteration needed as Whisper outputs in English script
            except Exception as transcribe_error:
                logger.error(f"Whisper transcription failed: {transcribe_error}")
                # Try with basic transcription if word_timestamps fails
                try:
                    res = model.transcribe(temp_path, language="en")
                    text = (res.get("text", "") or "").strip()
                    logger.info("Fallback transcription successful")
                except Exception as fallback_error:
                    logger.error(f"Fallback transcription also failed: {fallback_error}")
                    raise Exception(f"Transcription failed: {str(transcribe_error)} (fallback also failed: {str(fallback_error)})")

            # Extract word-level timestamps for pause detection
            word_segments = res.get("segments", [])
            pause_threshold = 1.5  # seconds - typical pause between speakers

            # Analyze pauses to detect potential speaker changes
            pause_positions = []
            if word_segments:
                for i, segment in enumerate(word_segments):
                    words = segment.get("words", [])
                    for j, word in enumerate(words[:-1]):  # Don't check last word
                        current_end = word.get("end") or 0
                        next_start = words[j + 1].get("start") or 0
                        pause_duration = next_start - current_end
                        if pause_duration > pause_threshold:
                            # Found a significant pause - might indicate speaker change
                            pause_positions.append(((segment.get("start") or 0) + (word.get("start") or 0)) / 2)

            # Split text by pauses for better segmentation
            chunks = split_text_by_pauses(text, word_segments, pause_threshold)
            heuristic_segments = []
            for chunk in chunks:
                heuristic_segments.extend(build_intelligent_dialogue_segments(chunk))

            speaker_labels: Dict[str, str] = {"agent": "Agent 1", "customer": "Agent 2"}
            segments: List[Dict[str, str]] = heuristic_segments if heuristic_segments else build_dialogue_segments(text) if text else []
            sentiment = summarize_sentiment(segments)
            analysis_meta: Dict[str, Any] = {"source": "heuristic", "summary": "", "agentScore": None}

            if text:
                # Prepare context for LLM including pause information and heuristic segments
                context_info = ""
                if pause_positions:
                    context_info += (
                        f"\n\nAUDIO ANALYSIS: Detected {len(pause_positions)} pauses >1.5s "
                        f"which may indicate speaker changes at seconds: {pause_positions[:5]} ..."
                    )
                if heuristic_segments:
                    context_info += (
                        "\n\nINITIAL SEGMENTATION (may contain errors):\n"
                        + json.dumps(heuristic_segments[:20], ensure_ascii=False)
                    )

                # Try Claude first, then Gemini
                llm_payload = analyze_with_claude(text, context_info) or analyze_with_gemini(text, context_info)
                if llm_payload and _validate_llm_payload(llm_payload):
                    raw_segments = llm_payload.get("segments")
                    parsed_segments: List[Dict[str, str]] = []
                    if isinstance(raw_segments, list):
                        for idx, segment in enumerate(raw_segments):
                            if not isinstance(segment, dict):
                                continue
                            normalized_speaker = _normalize_speaker_label(segment.get("speaker"), idx)
                            segment_text = str(segment.get("text", "")).strip()
                            if segment_text:  # Filter out empty segments
                                parsed_segments.append(
                                    {
                                        "speaker": normalized_speaker,
                                        "text": segment_text,
                                    }
                                )
                    if parsed_segments:
                        segments = parsed_segments

                    raw_sentiment = llm_payload.get("sentiment")
                    if isinstance(raw_sentiment, dict) and raw_sentiment:
                        sentiment = raw_sentiment
                    else:
                        sentiment = summarize_sentiment(segments)

                    raw_labels = llm_payload.get("speakerLabels")
                    if isinstance(raw_labels, dict):
                        for key, value in raw_labels.items():
                            speaker_key = str(key).strip().lower()
                            if speaker_key in speaker_labels and value:
                                speaker_labels[speaker_key] = str(value)

                    agent_score_val: Optional[float] = None
                    try:
                        agent_score_val = float(llm_payload.get("agentScore"))
                    except (TypeError, ValueError):
                        agent_score_val = None

                    analysis_meta = {
                        "source": "llm",
                        "summary": str(llm_payload.get("summary", "")),
                        "agentScore": round(agent_score_val, 1) if agent_score_val is not None else None,
                    }
                else:
                    # Enhanced fallback: Use intelligent dialogue segmentation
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
            
            # Provide default metadata for labels
            metadata = {
                "callDate": "N/A",  # Or get from request if available
                "agentName": "Agent",
                "customerName": "Customer",
                "referenceId": request_id,
            }
            pdf_buffer = build_pdf(text, metadata, segments, sentiment, speaker_labels, analysis_meta)
            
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
    """Render a call-report PDF with pure English font for Romanized text."""

    logger.info(f"build_pdf called with metadata: {metadata}")  # Debug log for input data

    # Create PDF buffer
    pdf_buffer = BytesIO()
    doc = SimpleDocTemplate(pdf_buffer, pagesize=letter, rightMargin=72, leftMargin=72, topMargin=72, bottomMargin=18)

    # Use pure English font (Helvetica) for all text
    unicode_font = 'Helvetica'

    # Get styles
    styles = getSampleStyleSheet()

    # Create custom styles with English font
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=16,
        spaceAfter=30,
        alignment=1,  # Center alignment
        fontName=unicode_font,
    )

    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontSize=14,
        spaceAfter=12,
        fontName=unicode_font,
    )

    normal_style = ParagraphStyle(
        'CustomNormal',
        parent=styles['Normal'],
        fontSize=12,
        spaceAfter=12,
        fontName=unicode_font,
    )

    small_style = ParagraphStyle(
        'CustomSmall',
        parent=styles['Normal'],
        fontSize=10,
        spaceAfter=6,
        fontName=unicode_font,
    )

    # Build the PDF content
    content = []

    # Title
    title_text = metadata.get("callTitle", "Call Transcript") if metadata else "Call Transcript"
    content.append(Paragraph(title_text, title_style))
    content.append(Spacer(1, 12))

    # Metadata details
    if metadata:
        details_data = []
        for label, key in [
            ("Call Date", "callDate"),
            ("Agent", "agentName"),
            ("Customer", "customerName"),
            ("Reference", "referenceId"),
        ]:
            value = metadata.get(key)
            if value:
                details_data.append([f"{label}:", str(value)])  # Removed HTML tags

        if details_data:
            details_table = Table(details_data, colWidths=[2*inch, 4*inch])
            details_table.setStyle(TableStyle([
                ('FONTNAME', (0, 0), (-1, -1), unicode_font),
                ('FONTSIZE', (0, 0), (-1, -1), 12),
                ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            ]))
            content.append(details_table)
            content.append(Spacer(1, 12))

    # Analysis Summary
    analysis_data = analysis or {}
    summary_text = str(analysis_data.get("summary", "")).strip()

    # Translate summary to English if it's in another language
    if summary_text:
        summary_text = translate_to_english(summary_text)

    if summary_text or analysis_data.get("agentScore") or analysis_data.get("source"):
        content.append(Paragraph("Analysis Summary:", heading_style))

        if summary_text:
            content.append(Paragraph(summary_text, normal_style))

        agent_score = analysis_data.get("agentScore")
        if agent_score is not None:
            try:
                score_val = float(agent_score)
                content.append(Paragraph(f"Agent Score: {score_val:.1f}/100", normal_style))
            except (TypeError, ValueError):
                content.append(Paragraph(f"Agent Score: {agent_score}", normal_style))

        agent_behavior = analysis_data.get("agentBehavior")
        if agent_behavior:
            content.append(Paragraph(f"Agent Behaviour: {agent_behavior}", normal_style))

        analysis_source = analysis_data.get("source")
        if analysis_source:
            content.append(Paragraph(f"<i>Analysis source: {analysis_source}</i>", small_style))

        content.append(Spacer(1, 12))

    # Sentiment Summary
    if sentiment:
        content.append(Paragraph("Sentiment Summary:", heading_style))

        active_speaker_labels = speaker_labels or (metadata or {}).get("speakerLabels") or {}
        labels_map = {
            "overall": "Overall",
            "agent": active_speaker_labels.get("agent", "Agent"),
            "customer": active_speaker_labels.get("customer", "Customer"),
        }

        sentiment_data = []
        for key, display in labels_map.items():
            info = sentiment.get(key) if isinstance(sentiment, dict) else None
            if info:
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

                sentiment_data.append([
                    display,
                    f"{label} (score: {score_display}, {pct_display}%)"
                ])

        if sentiment_data:
            sentiment_table = Table(sentiment_data, colWidths=[2*inch, 4*inch])
            sentiment_table.setStyle(TableStyle([
                ('FONTNAME', (0, 0), (-1, -1), unicode_font),
                ('FONTSIZE', (0, 0), (-1, -1), 10),
                ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            ]))
            content.append(sentiment_table)
            content.append(Spacer(1, 12))

    # Notes
    notes = metadata.get("notes") if metadata else None
    if notes:
        content.append(Paragraph("Notes:", heading_style))
        content.append(Paragraph(str(notes), normal_style))
        content.append(Spacer(1, 12))

    # Transcript - Display in Romanized script (English letters)
    content.append(Paragraph("Transcript:", heading_style))

    # Split transcript into paragraphs and display with Unicode support
    for paragraph in transcript.splitlines() or [transcript]:
        if paragraph.strip():
            # Display transliterated text in Roman script
            content.append(Paragraph(paragraph.strip(), normal_style))

    # Dialogue Breakdown
    if segments:
        content.append(Spacer(1, 12))
        content.append(Paragraph("Dialogue Breakdown:", heading_style))

        active_speaker_labels = speaker_labels or (metadata or {}).get("speakerLabels") or {}

        for segment in segments:
            speaker_key = segment.get("speaker", "")
            speaker_name = active_speaker_labels.get(speaker_key, speaker_key.title())
            line = f"{speaker_name}: {segment.get('text', '')}".strip()
            if line:
                content.append(Paragraph(line, normal_style))

    # Build the PDF
    doc.build(content)

    # Return the PDF buffer
    pdf_buffer.seek(0)
    return pdf_buffer


@app.route("/generate-pdf", methods=["POST"])
def generate_pdf():
    try:
        payload = request.get_json(silent=True) or {}
        transcript = (payload.get("transcript") or "").strip()
        if not transcript:
            return jsonify({"error": "Transcript text is required to build the PDF."}), 400

        metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
        logger.info(f"PDF metadata: {metadata}")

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
