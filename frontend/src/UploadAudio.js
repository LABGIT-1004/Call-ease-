import React, { useRef, useState } from "react";
import axios from "axios";

function UploadAudio({ onTranscriptionComplete }) {
  const fileInput = useRef();
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const handleUpload = async () => {
    const file = fileInput.current.files[0];
    if (!file) {
      setError("Please select an audio file.");
      return;
    }
    setError("");
    setLoading(true);
    const formData = new FormData();
    formData.append("audio", file);

    try {
      const apiUrl = `${window.location.protocol}//${window.location.hostname === "localhost" ? "127.0.0.1" : window.location.hostname}:5000/transcribe`;
      const res = await axios.post(apiUrl, formData);
      onTranscriptionComplete?.(res.data || {});
    } catch (err) {
      setError("Transcription failed: " + (err.response?.data?.error || err.message));
      onTranscriptionComplete?.({ transcript: "", segments: [], sentiment: null });
    }
    setLoading(false);
  };

  return (
    <div>
      <input type="file" accept="audio/*" ref={fileInput} />
      <button onClick={handleUpload} disabled={loading}>
        {loading ? "Transcribing..." : "Upload & Transcribe"}
      </button>
      {error && <div style={{ color: "red", marginTop: 8 }}>{error}</div>}
    </div>
  );
}

export default UploadAudio;
