import React, { useEffect, useMemo, useState } from "react";
import axios from "axios";
import UploadAudio from "./UploadAudio";

function App() {
  const [transcript, setTranscript] = useState("");
  const [metadata, setMetadata] = useState({
    callTitle: "",
    agentName: "",
    customerName: "",
    callDate: new Date().toISOString().slice(0, 10),
    referenceId: "",
    notes: "",
  });
  const [pdfError, setPdfError] = useState("");
  const [pdfLoading, setPdfLoading] = useState(false);

  const apiBaseUrl = useMemo(() => {
    const host = window.location.hostname === "localhost" ? "127.0.0.1" : window.location.hostname;
    return `${window.location.protocol}//${host}:5000`;
  }, []);

  const handleMetadataChange = (field) => (event) => {
    const value = event.target.value;
    setMetadata((prev) => ({ ...prev, [field]: value }));
  };

  const handleGeneratePdf = async () => {
    if (!transcript.trim()) {
      setPdfError("Please transcribe an audio file before generating a PDF.");
      return;
    }

    setPdfError("");
    setPdfLoading(true);
    try {
      const response = await axios.post(
        `${apiBaseUrl}/generate-pdf`,
        { transcript, metadata },
        { responseType: "blob" }
      );

      const header = response.headers["content-disposition"] || "";
      const match = header.match(/filename="?([^";]+)"?/i);
      const fallbackName = metadata.callTitle?.trim()
        ? `${metadata.callTitle.trim().toLowerCase().replace(/\s+/g, "-")}.pdf`
        : "call-transcript.pdf";
      const downloadName = match ? match[1] : fallbackName;

      const blob = new Blob([response.data], { type: "application/pdf" });
      const url = window.URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.setAttribute("download", downloadName);
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.URL.revokeObjectURL(url);
    } catch (error) {
      const backendMsg = error.response?.data?.error;
      setPdfError(`Unable to build PDF: ${backendMsg || error.message}`);
    }
    setPdfLoading(false);
  };

  useEffect(() => {
    if (transcript) {
      setPdfError("");
    }
  }, [transcript]);

  return (
    <div style={{ padding: "32px", maxWidth: "720px", margin: "auto" }}>
      <h2>FlaskReactVoice2Text: Voice to Text Transcription</h2>
      <UploadAudio setTranscript={setTranscript} />

      <div style={{ marginTop: "24px" }}>
        <h3>Call Details</h3>
        <div style={{ display: "grid", gap: "12px" }}>
          <label style={{ display: "flex", flexDirection: "column" }}>
            <span>Call Title</span>
            <input
              value={metadata.callTitle}
              onChange={handleMetadataChange("callTitle")}
              placeholder="e.g. Support Call with Alex"
            />
          </label>
          <label style={{ display: "flex", flexDirection: "column" }}>
            <span>Agent Name</span>
            <input
              value={metadata.agentName}
              onChange={handleMetadataChange("agentName")}
              placeholder="e.g. Jamie Doe"
            />
          </label>
          <label style={{ display: "flex", flexDirection: "column" }}>
            <span>Customer Name</span>
            <input
              value={metadata.customerName}
              onChange={handleMetadataChange("customerName")}
              placeholder="e.g. Alex Smith"
            />
          </label>
          <label style={{ display: "flex", flexDirection: "column" }}>
            <span>Call Date</span>
            <input type="date" value={metadata.callDate} onChange={handleMetadataChange("callDate")} />
          </label>
          <label style={{ display: "flex", flexDirection: "column" }}>
            <span>Reference ID</span>
            <input
              value={metadata.referenceId}
              onChange={handleMetadataChange("referenceId")}
              placeholder="Optional tracking number"
            />
          </label>
          <label style={{ display: "flex", flexDirection: "column" }}>
            <span>Notes</span>
            <textarea
              value={metadata.notes}
              onChange={handleMetadataChange("notes")}
              rows={3}
              placeholder="Optional summary or next steps"
            />
          </label>
        </div>
        <button style={{ marginTop: "16px" }} onClick={handleGeneratePdf} disabled={pdfLoading}>
          {pdfLoading ? "Building PDF..." : "Generate PDF"}
        </button>
        {pdfError && <div style={{ color: "red", marginTop: "8px" }}>{pdfError}</div>}
      </div>

      <div style={{ marginTop: "32px" }}>
        <h3>Transcribed Text:</h3>
        <textarea
          style={{ width: "100%", minHeight: "160px" }}
          value={transcript}
          readOnly
        />
      </div>
    </div>
  );
}

export default App;
