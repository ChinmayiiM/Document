import { useRef, useState, type ChangeEvent, type DragEvent } from "react";
import { AlertCircle, CheckCircle2, FileUp, Loader2 } from "lucide-react";
import { uploadDocument } from "../../api/documents";
import { normalizeApiError } from "../../api/client";
import type { DocumentUploadResponse } from "../../types/api";
import {
  ALLOWED_EXTENSIONS,
  MAX_UPLOAD_SIZE_MB,
  validateUploadFile,
} from "../../utils/fileValidation";
import { formatFileSize } from "../../utils/format";

interface UploadDropzoneProps {
  onUploaded: (doc: DocumentUploadResponse) => void;
}

export function UploadDropzone({ onUploaded }: UploadDropzoneProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [progress, setProgress] = useState(0);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [validationError, setValidationError] = useState<string | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [lastResult, setLastResult] = useState<DocumentUploadResponse | null>(null);

  const handleFile = async (file: File) => {
    setValidationError(null);
    setUploadError(null);
    setLastResult(null);

    const check = validateUploadFile(file);
    if (!check.valid) {
      setValidationError(check.error ?? "Invalid file.");
      setSelectedFile(null);
      return;
    }

    setSelectedFile(file);
    setUploading(true);
    setProgress(0);

    try {
      const response = await uploadDocument(file, (pct) => setProgress(pct));
      setProgress(100);
      setLastResult(response);
      onUploaded(response);
    } catch (err) {
      const apiErr = normalizeApiError(err);
      setUploadError(apiErr.message);
    } finally {
      setUploading(false);
      if (inputRef.current) {
        inputRef.current.value = "";
      }
    }
  };

  const handleInputChange = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (file) {
      void handleFile(file);
    }
  };

  const handleDragOver = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    if (!uploading) {
      setIsDragging(true);
    }
  };

  const handleDragLeave = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setIsDragging(false);
  };

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setIsDragging(false);
    if (uploading) return;
    const file = event.dataTransfer.files?.[0];
    if (file) {
      void handleFile(file);
    }
  };

  return (
    <section
      aria-label="Upload document"
      className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs"
    >
      <div
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        className={`flex flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-8 text-center transition ${
          isDragging
            ? "border-indigo-500 bg-indigo-50/60"
            : "border-slate-300 bg-slate-50/70 hover:border-slate-400"
        }`}
      >
        <div className="rounded-full bg-indigo-50 p-3 text-indigo-600">
          {uploading ? (
            <Loader2 className="h-6 w-6 animate-spin" aria-hidden="true" />
          ) : (
            <FileUp className="h-6 w-6" aria-hidden="true" />
          )}
        </div>

        <h2 className="mt-3 text-sm font-semibold text-slate-900">
          {uploading
            ? `Uploading and indexing ${selectedFile?.name ?? "document"}...`
            : "Drag and drop a document here"}
        </h2>
        <p className="mt-1 text-xs text-slate-600">
          Supported formats: {ALLOWED_EXTENSIONS.join(", ").toUpperCase()} · Max {MAX_UPLOAD_SIZE_MB}{" "}
          MB
        </p>

        <input
          ref={inputRef}
          id="document-upload-input"
          type="file"
          accept={ALLOWED_EXTENSIONS.join(",")}
          disabled={uploading}
          onChange={handleInputChange}
          className="sr-only"
        />

        <button
          type="button"
          disabled={uploading}
          onClick={() => inputRef.current?.click()}
          className="mt-4 inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white shadow-xs transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-60"
        >
          <FileUp className="h-4 w-4" aria-hidden="true" />
          Choose File
        </button>

        {uploading && (
          <div className="mt-4 w-full max-w-md" role="progressbar" aria-valuenow={progress} aria-valuemin={0} aria-valuemax={100}>
            <div className="flex justify-between text-xs text-slate-600">
              <span>
                {progress < 100 ? "Uploading file..." : "Extracting text & generating embeddings..."}
              </span>
              <span>{progress}%</span>
            </div>
            <div className="mt-1.5 h-2 overflow-hidden rounded-full bg-slate-200">
              <div
                className="h-full rounded-full bg-indigo-600 transition-all duration-200"
                style={{ width: `${progress}%` }}
              />
            </div>
          </div>
        )}
      </div>

      {validationError && (
        <div
          role="alert"
          className="mt-3 flex items-start gap-2.5 rounded-lg border border-amber-200 bg-amber-50 p-3 text-sm text-amber-900"
        >
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" aria-hidden="true" />
          <span>{validationError}</span>
        </div>
      )}

      {uploadError && (
        <div
          role="alert"
          className="mt-3 flex items-start gap-2.5 rounded-lg border border-rose-200 bg-rose-50 p-3 text-sm text-rose-900"
        >
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" aria-hidden="true" />
          <span>{uploadError}</span>
        </div>
      )}

      {lastResult && !uploading && (
        <div
          role="status"
          className="mt-3 flex items-start gap-2.5 rounded-lg border border-emerald-200 bg-emerald-50 p-3 text-sm text-emerald-900"
        >
          <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" aria-hidden="true" />
          <div className="min-w-0">
            <p className="font-medium">
              Uploaded &ldquo;{lastResult.original_filename}&rdquo; (
              {formatFileSize(lastResult.file_size_bytes)}) — status: {lastResult.status}.
            </p>
            {lastResult.chunk_count > 0 && (
              <p className="mt-0.5 text-xs text-emerald-800">
                Indexed {lastResult.chunk_count} chunk{lastResult.chunk_count === 1 ? "" : "s"}.
              </p>
            )}
            {lastResult.warnings.length > 0 && (
              <p className="mt-1 text-xs text-amber-800">
                Warnings: {lastResult.warnings.join(" · ")}
              </p>
            )}
          </div>
        </div>
      )}
    </section>
  );
}
