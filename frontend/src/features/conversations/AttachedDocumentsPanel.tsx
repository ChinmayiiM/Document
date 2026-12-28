import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { AlertCircle, FileText, Paperclip, Plus, X } from "lucide-react";
import type { ConversationDocumentItem, DocumentSummaryResponse } from "../../types/api";

interface AttachedDocumentsPanelProps {
  attachedDocuments: ConversationDocumentItem[];
  allDocuments: DocumentSummaryResponse[];
  loadingAllDocs: boolean;
  mutating: boolean;
  onAttach: (documentId: string) => Promise<void>;
  onDetach: (documentId: string) => Promise<void>;
}

export function AttachedDocumentsPanel({
  attachedDocuments,
  allDocuments,
  loadingAllDocs,
  mutating,
  onAttach,
  onDetach,
}: AttachedDocumentsPanelProps) {
  const [selectedDocId, setSelectedDocId] = useState("");
  const [validationMsg, setValidationMsg] = useState<string | null>(null);

  const attachedIds = useMemo(
    () => new Set(attachedDocuments.map((d) => d.id)),
    [attachedDocuments]
  );

  const unattachedDocs = useMemo(
    () => allDocuments.filter((doc) => !attachedIds.has(doc.id)),
    [allDocuments, attachedIds]
  );

  const handleAttach = async () => {
    setValidationMsg(null);
    if (!selectedDocId) return;

    if (attachedIds.has(selectedDocId)) {
      setValidationMsg("This document is already attached to the conversation.");
      return;
    }

    const candidate = allDocuments.find((doc) => doc.id === selectedDocId);
    if (candidate && (candidate.status !== "completed" || candidate.chunk_count <= 0)) {
      setValidationMsg(
        `Only completed, indexed documents can be attached ("${candidate.original_filename}" is ${candidate.status} with ${candidate.chunk_count} chunks).`
      );
      return;
    }

    await onAttach(selectedDocId);
    setSelectedDocId("");
  };

  return (
    <aside
      aria-label="Conversation document scope"
      className="flex flex-col rounded-xl border border-slate-200 bg-white p-4 shadow-xs"
    >
      <div className="flex items-center gap-2">
        <Paperclip className="h-4 w-4 text-indigo-600" aria-hidden="true" />
        <h2 className="text-sm font-semibold text-slate-900">Document Scope</h2>
      </div>
      <p className="mt-1 text-xs text-slate-500">
        {attachedDocuments.length === 0
          ? "No documents attached. Retrieval is restricted to attached documents only."
          : `Answers are grounded exclusively in the ${attachedDocuments.length} attached document${
              attachedDocuments.length === 1 ? "" : "s"
            } below.`}
      </p>

      {/* Attached list */}
      <div className="mt-3 space-y-2">
        {attachedDocuments.length === 0 ? (
          <div className="rounded-lg border border-dashed border-amber-300 bg-amber-50/70 p-3 text-xs text-amber-900">
            Attach a completed PDF, DOCX, or TXT document to start getting grounded answers.
          </div>
        ) : (
          attachedDocuments.map((doc) => (
            <div
              key={doc.id}
              className="flex items-center justify-between gap-2 rounded-lg border border-slate-200 bg-slate-50/80 px-2.5 py-2 text-xs"
            >
              <div className="flex min-w-0 items-center gap-2">
                <FileText className="h-3.5 w-3.5 shrink-0 text-indigo-600" aria-hidden="true" />
                <div className="min-w-0">
                  <Link
                    to={`/documents/${encodeURIComponent(doc.id)}`}
                    className="block truncate font-medium text-slate-900 hover:text-indigo-600"
                    title={doc.original_filename}
                  >
                    {doc.original_filename}
                  </Link>
                  <p className="text-[10px] uppercase text-slate-500">
                    {doc.file_type} · {doc.chunk_count} chunk{doc.chunk_count === 1 ? "" : "s"}
                  </p>
                </div>
              </div>
              <button
                type="button"
                onClick={() => void onDetach(doc.id)}
                disabled={mutating}
                aria-label={`Detach ${doc.original_filename}`}
                className="shrink-0 rounded p-1 text-slate-400 hover:bg-rose-100 hover:text-rose-700 disabled:opacity-50"
              >
                <X className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
            </div>
          ))
        )}
      </div>

      {/* Attach selector */}
      <div className="mt-4 border-t border-slate-100 pt-3">
        <label htmlFor="attach-document-select" className="block text-xs font-medium text-slate-700">
          Attach Document
        </label>
        {loadingAllDocs ? (
          <p className="mt-1.5 text-xs text-slate-500">Loading documents...</p>
        ) : unattachedDocs.length === 0 ? (
          <p className="mt-1.5 text-xs text-slate-500">
            All uploaded documents are already attached, or none are uploaded yet.{" "}
            <Link to="/documents" className="font-medium text-indigo-600 hover:underline">
              Manage library
            </Link>
          </p>
        ) : (
          <div className="mt-1.5 flex flex-col gap-2">
            <select
              id="attach-document-select"
              value={selectedDocId}
              onChange={(e) => {
                setSelectedDocId(e.target.value);
                setValidationMsg(null);
              }}
              disabled={mutating}
              className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-900 focus:border-indigo-500 focus:outline-none"
            >
              <option value="">Select a document...</option>
              {unattachedDocs.map((doc) => {
                const ready = doc.status === "completed" && doc.chunk_count > 0;
                return (
                  <option key={doc.id} value={doc.id}>
                    {doc.original_filename}
                    {ready ? ` (${doc.file_type.toUpperCase()})` : ` (${doc.status} — not ready)`}
                  </option>
                );
              })}
            </select>
            <button
              type="button"
              onClick={() => void handleAttach()}
              disabled={mutating || !selectedDocId}
              className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-slate-800 disabled:opacity-50"
            >
              <Plus className="h-3.5 w-3.5" aria-hidden="true" />
              Attach Document
            </button>
          </div>
        )}

        {validationMsg && (
          <div
            role="alert"
            className="mt-2 flex items-start gap-1.5 rounded-lg border border-amber-200 bg-amber-50 p-2 text-[11px] text-amber-900"
          >
            <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-600" aria-hidden="true" />
            <span>{validationMsg}</span>
          </div>
        )}
      </div>
    </aside>
  );
}
