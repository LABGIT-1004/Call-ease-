import React, { useEffect, useMemo, useState } from "react";
import axios from "axios";
import UploadAudio from "./UploadAudio";

const containerStyle = { padding: "32px", maxWidth: "900px", margin: "auto" };
const cardStyle = { marginTop: "24px", padding: "16px", border: "1px solid #ddd", borderRadius: "8px" };

function App() {
  const [callData, setCallData] = useState({ transcript: "", segments: [], sentiment: null, analysis: null });
  const [speakerLabels, setSpeakerLabels] = useState({ agent: "Agent 1", customer: "Agent 2" });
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

  const parsedAgentScore = useMemo(() => {
    const raw = callData.analysis?.agentScore;
    if (raw == null) {
      return null;
    }
    if (typeof raw === "number") {
      return Number.isFinite(raw) ? raw : null;
    }
    const parsed = Number.parseFloat(raw);
    return Number.isFinite(parsed) ? parsed : null;
  }, [callData.analysis]);

  const handleTranscriptionComplete = (payload) => {
    const transcript = payload?.transcript || "";
    const segments = payload?.segments || [];
    const sentiment = payload?.sentiment || null;
    const analysis = payload?.analysis || null;
    const incomingLabels = payload?.speakerLabels || {};

    setCallData({ transcript, segments, sentiment, analysis });
    setSpeakerLabels((prev) => {
      const defaultAgent = incomingLabels.agent || "Agent 1";
      const defaultCustomer = incomingLabels.customer || "Agent 2";
      return {
        agent: prev.agent && prev.agent !== "Agent 1" ? prev.agent : defaultAgent,
        customer: prev.customer && prev.customer !== "Agent 2" ? prev.customer : defaultCustomer,
      };
    });
    setMetadata((prev) => ({
      ...prev,
      agentName: prev.agentName || incomingLabels.agent || "Agent 1",
      customerName: prev.customerName || incomingLabels.customer || "Agent 2",
    }));
  };

  const handleMetadataChange = (field) => (event) => {
    const value = event.target.value;
    const nextValue =
      field === "agentName"
        ? value || "Agent 1"
        : field === "customerName"
        ? value || "Agent 2"
        : value;

    setMetadata((prev) => ({ ...prev, [field]: nextValue }));

    if (field === "agentName") {
      setSpeakerLabels((prev) => ({ ...prev, agent: nextValue }));
    }
    if (field === "customerName") {
      setSpeakerLabels((prev) => ({ ...prev, customer: nextValue }));
    }
  };

  const handleGeneratePdf = async () => {
    const trimmedTranscript = callData.transcript.trim();
    if (!trimmedTranscript) {
      setPdfError("Please transcribe an audio file before generating a PDF.");
      return;
    }

    setPdfError("");
    setPdfLoading(true);
    try {
      const response = await axios.post(
        `${apiBaseUrl}/generate-pdf`,
        {
          transcript: trimmedTranscript,
          metadata,
          segments: callData.segments,
          sentiment: callData.sentiment,
          speakerLabels,
          analysis: callData.analysis,
        },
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
    if (callData.transcript) {
      setPdfError("");
    }
  }, [callData.transcript]);

  const renderSentimentRow = (label, info) => {
    if (!info) return null;
    const scorePct = typeof info.scorePct === "number" ? info.scorePct : 50;
    const score = typeof info.score === "number" ? info.score : 0;
    const descriptor = info.label || "Neutral";
    const scorePctDisplay = Number.isFinite(scorePct) ? scorePct.toFixed(1) : scorePct;
    const scoreDisplay = Number.isFinite(score) ? score.toFixed(2) : score;
    return (
      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: "8px" }}>
        <strong>{label}</strong>
        <span>{descriptor} · {scorePctDisplay}% ({scoreDisplay})</span>
      </div>
    );
  };

  return (
    <div style={containerStyle}>
      <h2>FlaskReactVoice2Text: Voice to Text Transcription</h2>
      <UploadAudio onTranscriptionComplete={handleTranscriptionComplete} />

      <div style={cardStyle}>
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

      <div style={{ ...cardStyle, marginTop: "24px" }}>
        <h3>Transcribed Text</h3>
        <textarea
          style={{ width: "100%", minHeight: "160px" }}
          value={callData.transcript}
          readOnly
        />
      </div>

      {callData.sentiment && (
        <div style={cardStyle}>
          <h3>Sentiment Analysis</h3>
          {renderSentimentRow("Overall", callData.sentiment.overall)}
          {renderSentimentRow(speakerLabels.agent || "Agent", callData.sentiment.agent)}
          {renderSentimentRow(speakerLabels.customer || "Customer", callData.sentiment.customer)}
        </div>
      )}

      {callData.analysis && (
        <div style={cardStyle}>
          <h3>Conversation Summary</h3>
          {callData.analysis.summary ? (
            <p style={{ marginBottom: "12px" }}>{callData.analysis.summary}</p>
          ) : (
            <p style={{ marginBottom: "12px", color: "#6b7280" }}>No summary available.</p>
          )}
          {parsedAgentScore != null && (
            <div style={{ marginBottom: "8px" }}>
              <strong>Agent Score:</strong> {parsedAgentScore.toFixed(1)} / 100
            </div>
          )}
          {callData.analysis.agentBehavior && (
            <div style={{ marginBottom: "8px" }}>
              <strong>Agent Behaviour:</strong> {callData.analysis.agentBehavior}
            </div>
          )}
          <div style={{ color: "#6b7280", fontSize: "0.9rem" }}>
            Source: {callData.analysis.source || "heuristic"}
          </div>
        </div>
      )}

      {callData.segments.length > 0 && (
        <div style={cardStyle}>
          <h3>Dialogue View</h3>
          <div style={{ display: "flex", gap: "16px", marginBottom: "16px" }}>
            <label style={{ flex: 1, display: "flex", flexDirection: "column" }}>
              <span>Rename Agent Label</span>
              <input
                value={speakerLabels.agent}
                onChange={(event) => {
                  const value = event.target.value;
                  const nextValue = value || "Agent 1";
                  setSpeakerLabels((prev) => ({ ...prev, agent: nextValue }));
                  setMetadata((prev) => ({ ...prev, agentName: nextValue }));
                }}
              />
            </label>
            <label style={{ flex: 1, display: "flex", flexDirection: "column" }}>
              <span>Rename Customer Label</span>
              <input
                value={speakerLabels.customer}
                onChange={(event) => {
                  const value = event.target.value;
                  const nextValue = value || "Agent 2";
                  setSpeakerLabels((prev) => ({ ...prev, customer: nextValue }));
                  setMetadata((prev) => ({ ...prev, customerName: nextValue }));
                }}
              />
            </label>
          </div>
          <div style={{ display: "grid", gap: "8px" }}>
            {callData.segments.map((segment, index) => (
              <div
                key={`${segment.speaker}-${index}`}
                style={{
                  backgroundColor: segment.speaker === "agent" ? "#f1f5f9" : "#f8fafc",
                  padding: "8px 12px",
                  borderRadius: "6px",
                }}
              >
                <strong>{speakerLabels[segment.speaker] || segment.speaker}:</strong> {segment.text}
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
