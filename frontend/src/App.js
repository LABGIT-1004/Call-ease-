import React, { useState } from "react";
import UploadAudio from "./UploadAudio";

function App() {
  const [transcript, setTranscript] = useState("");
  return (
    <div style={{ padding: "32px", maxWidth: "500px", margin: "auto" }}>
      <h2>FlaskReactVoice2Text: Voice to Text Transcription</h2>
      <UploadAudio setTranscript={setTranscript} />
      <div style={{ marginTop: "32px" }}>
        <h3>Transcribed Text:</h3>
        <textarea
          style={{ width: "100%", minHeight: "120px" }}
          value={transcript}
          readOnly
        />
      </div>
    </div>
  );
}

export default App;
