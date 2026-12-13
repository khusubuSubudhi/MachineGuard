import { useRef, useState, type DragEvent, type FormEvent } from "react";
import { useNavigate } from "react-router-dom";
import {
  Activity,
  CheckCircle2,
  FileText,
  UploadCloud,
  X,
} from "lucide-react";

import {
  analyzeCsv,
  getApiErrorMessage,
  uploadCsv,
  type UploadResponse,
} from "../services/api";

const MAX_FILE_SIZE = 10 * 1024 * 1024;

function formatFileSize(bytes: number): string {
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export default function Upload() {
  const navigate = useNavigate();
  const fileInputRef = useRef<HTMLInputElement>(null);

  const [machineId, setMachineId] = useState("MACHINE-001");
  const [file, setFile] = useState<File | null>(null);
  const [uploadResponse, setUploadResponse] =
    useState<UploadResponse | null>(null);
  const [stage, setStage] = useState<
    "idle" | "uploading" | "analyzing"
  >("idle");
  const [progress, setProgress] = useState(0);
  const [error, setError] = useState("");
  const [isDragging, setIsDragging] = useState(false);

  const isBusy = stage !== "idle";

  function chooseFile(selectedFile?: File) {
    setError("");
    setUploadResponse(null);
    setProgress(0);

    if (!selectedFile) return;

    if (!selectedFile.name.toLowerCase().endsWith(".csv")) {
      setFile(null);
      setError("Please select a CSV file.");
      if (fileInputRef.current) fileInputRef.current.value = "";
      return;
    }

    if (selectedFile.size === 0) {
      setFile(null);
      setError("The selected file is empty.");
      if (fileInputRef.current) fileInputRef.current.value = "";
      return;
    }

    if (selectedFile.size > MAX_FILE_SIZE) {
      setFile(null);
      setError("The file exceeds the 10 MB upload limit.");
      if (fileInputRef.current) fileInputRef.current.value = "";
      return;
    }

    setFile(selectedFile);
  }

  function removeFile() {
    setFile(null);
    setUploadResponse(null);
    setProgress(0);
    setError("");

    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  }

  function handleDrop(event: DragEvent<HTMLLabelElement>) {
    event.preventDefault();
    setIsDragging(false);
    chooseFile(event.dataTransfer.files[0]);
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError("");
    setUploadResponse(null);

    if (!machineId.trim()) {
      setError("Enter a machine ID.");
      return;
    }

    if (!file) {
      setError("Choose a CSV file before starting the analysis.");
      return;
    }

    let uploaded: UploadResponse | null = null;

    try {
      setStage("uploading");

      uploaded = await uploadCsv(file, setProgress);
      setUploadResponse(uploaded);

      setStage("analyzing");

      // The API requires the generated storage filename from /api/upload.
      const analysis = await analyzeCsv(
        machineId.trim(),
        uploaded.storage
      );

      sessionStorage.setItem(
        "machinaguard:last-analysis",
        JSON.stringify(analysis)
      );

      navigate("/analysis", {
        state: { analysis },
      });
    } catch (requestError) {
      const message = getApiErrorMessage(requestError);

      setError(
        uploaded
          ? `The file was uploaded, but analysis did not finish: ${message}`
          : message
      );
    } finally {
      setStage("idle");
    }
  }

  return (
    <div className="upload-page">
      <header className="upload-intro">
        <div className="upload-intro__icon" aria-hidden="true">
          <Activity size={22} />
        </div>

        <div>
          <p className="eyebrow">SIGNAL ANALYSIS</p>
          <h2>Analyze a machine signal</h2>
          <p className="muted-text">
            Upload vibration data to run the MachinaGuard analysis pipeline.
          </p>
        </div>
      </header>

      <div className="upload-layout">
        <section className="upload-panel upload-panel--main">
          <div className="upload-panel__heading">
            <div>
              <p className="eyebrow">NEW ANALYSIS</p>
              <h3>Signal file</h3>
            </div>
            <span className="upload-limit">CSV · Max 10 MB</span>
          </div>

          <form onSubmit={handleSubmit}>
            <label className="form-label" htmlFor="machine-id">
              Machine ID
            </label>

            <input
              className="form-input"
              id="machine-id"
              type="text"
              value={machineId}
              onChange={(event) => setMachineId(event.target.value)}
              placeholder="For example, MACHINE-001"
              disabled={isBusy}
            />

            <p className="field-hint">
              Use an identifier your team can recognize in analysis history.
            </p>

            <label
              className={`upload-dropzone${isDragging ? " upload-dropzone--active" : ""}${file ? " upload-dropzone--selected" : ""}`}
              htmlFor="signal-file"
              onDragOver={(event) => {
                event.preventDefault();
                setIsDragging(true);
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={handleDrop}
            >
              <input
                ref={fileInputRef}
                className="visually-hidden"
                id="signal-file"
                type="file"
                accept=".csv,text/csv"
                disabled={isBusy}
                onChange={(event) => chooseFile(event.target.files?.[0])}
              />

              <span className="upload-dropzone__icon" aria-hidden="true">
                <UploadCloud size={25} />
              </span>

              <span className="upload-dropzone__title">
                Drop your vibration CSV here
              </span>

              <span className="upload-dropzone__description">
                or select a file from your device
              </span>

              <span className="upload-browse-button">Browse files</span>
            </label>

            {file && (
              <div className="selected-file">
                <span className="selected-file__icon" aria-hidden="true">
                  <FileText size={19} />
                </span>

                <span className="selected-file__details">
                  <strong>{file.name}</strong>
                  <span>{formatFileSize(file.size)}</span>
                </span>

                <span className="selected-file__ready">
                  <CheckCircle2 size={17} />
                  Ready
                </span>

                <button
                  className="selected-file__remove"
                  type="button"
                  aria-label="Remove selected file"
                  onClick={removeFile}
                  disabled={isBusy}
                >
                  <X size={17} />
                </button>
              </div>
            )}

            {stage === "uploading" && (
              <div className="upload-stage" role="status" aria-live="polite">
                <div className="upload-stage__label">
                  <span>Uploading and validating CSV</span>
                  <strong>{progress}%</strong>
                </div>
                <progress value={progress} max={100} />
              </div>
            )}

            {stage === "analyzing" && (
              <div className="upload-stage upload-stage--analyzing" role="status">
                <span className="loading-dot" aria-hidden="true" />
                <span>File validated. Running signal analysis…</span>
              </div>
            )}

            {error && (
              <p className="upload-error" role="alert">
                {error}
              </p>
            )}

            {uploadResponse && error && (
              <p className="field-hint">
                The backend stored the uploaded file as{" "}
                <strong>{uploadResponse.storage}</strong>.
              </p>
            )}

            <button
              className="primary-button upload-submit"
              type="submit"
              disabled={!file || !machineId.trim() || isBusy}
            >
              {stage === "uploading"
                ? "Uploading…"
                : stage === "analyzing"
                  ? "Analyzing signal…"
                  : "Run machine analysis"}
            </button>

            <p className="upload-disclaimer">
              Results are model outputs and inspection suggestions, not a
              confirmed equipment diagnosis.
            </p>
          </form>
        </section>

        <aside className="upload-guide">
          <section className="guide-card">
            <p className="eyebrow">FILE REQUIREMENTS</p>
            <h3>Prepare your signal</h3>

            <ul className="guide-list">
              <li>
                <CheckCircle2 size={16} />
                <span>CSV file, no larger than 10 MB</span>
              </li>
              <li>
                <CheckCircle2 size={16} />
                <span>Numeric <code>time</code> and <code>vibration</code> data</span>
              </li>
              <li>
                <CheckCircle2 size={16} />
                <span>Use a signal long enough for the model to analyze</span>
              </li>
            </ul>

            <div className="format-example">
              <span>Expected columns</span>
              <code>time, vibration</code>
            </div>
          </section>

          <section className="guide-card guide-card--steps">
            <p className="eyebrow">WHAT HAPPENS NEXT</p>
            <h3>From signal to insight</h3>

            <ol className="workflow-steps">
              <li>
                <span className="workflow-steps__number">01</span>
                <span>
                  <strong>Upload</strong>
                  <small>The backend validates the CSV.</small>
                </span>
              </li>
              <li>
                <span className="workflow-steps__number">02</span>
                <span>
                  <strong>Analyze</strong>
                  <small>The model processes signal windows.</small>
                </span>
              </li>
              <li>
                <span className="workflow-steps__number">03</span>
                <span>
                  <strong>Review</strong>
                  <small>Inspect model outputs and suggestions.</small>
                </span>
              </li>
            </ol>
          </section>
        </aside>
      </div>
    </div>
  );
}