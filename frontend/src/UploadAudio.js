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
      // Allow overriding the backend in development using REACT_APP_BACKEND_URL
      const baseUrl = process.env.REACT_APP_BACKEND_URL || `${window.location.protocol}//localhost:5000`;
      const apiUrl = `${baseUrl.replace(/\/$/, "")}/transcribe`;
      const res = await axios.post(apiUrl, formData, { timeout: 300000 });
      onTranscriptionComplete?.(res.data || {});
    } catch (err) {
      console.error("Transcription request failed:", err);
      // Provide more detailed feedback when available
      const msg = err.response?.data?.error || err.message || JSON.stringify(err);
      setError("Transcription failed: " + msg);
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
