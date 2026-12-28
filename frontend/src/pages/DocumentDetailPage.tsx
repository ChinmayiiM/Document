import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link, useNavigate, useParams, useSearchParams } from "react-router-dom";
import {
  AlertTriangle,
  ArrowLeft,
  FileText,
  MapPin,
  MessageSquareQuote,
  RefreshCw,
  RotateCw,
  Trash2,
} from "lucide-react";
import {
  deleteDocument,
  getDocumentDetail,
  reindexDocument,
} from "../api/documents";
import { normalizeApiError } from "../api/client";
import type { DocumentDetailResponse, DocumentPageResponse } from "../types/api";
import { StatusBadge } from "../components/StatusBadge";
import { ConfirmModal } from "../components/ConfirmModal";
import { ErrorBanner } from "../components/ErrorBanner";
import { Skeleton } from "../components/Skeleton";
import { useToast } from "../components/toastContext";
import { formatDateTime, formatFileSize } from "../utils/format";
import { formatSourceLocation } from "../utils/sourceLocator";

function doesUnitMatchCitation(
  unit: DocumentPageResponse,
  targetPage: number | null,
  targetLocator: string | null
): boolean {
  if (targetLocator && unit.source_locator) {
    if (unit.source_locator === targetLocator) {
      return true;
    }
    // Support partial prefix match (e.g. locator 'section:1:paragraphs:0-2' vs unit 'section:1')
    if (
      targetLocator.startsWith(unit.source_locator) ||
      unit.source_locator.startsWith(targetLocator)
    ) {
      return true;
    }
  }
  if (targetPage !== null && unit.source_page_number !== null) {
    return unit.source_page_number === targetPage;
  }
  return false;
}

export function DocumentDetailPage() {
  const { documentId } = useParams<{ documentId: string }>();
  const [searchParams] = useSearchParams();
  const navigate = useNavigate();
  const { addToast } = useToast();

  const [doc, setDoc] = useState<DocumentDetailResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [reindexing, setReindexing] = useState(false);
  const [confirmDeleteOpen, setConfirmDeleteOpen] = useState(false);
  const [deleting, setDeleting] = useState(false);

  const highlightedRef = useRef<HTMLElement | null>(null);

  const targetPage = useMemo(() => {
    const raw = searchParams.get("page");
    if (!raw) return null;
    const parsed = Number(raw);
    return Number.isInteger(parsed) && parsed > 0 ? parsed : null;
  }, [searchParams]);

  const targetLocator = searchParams.get("locator");

  const loadDetail = useCallback(async () => {
    if (!documentId) {
      setError("Invalid document identifier.");
      setLoading(false);
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const detail = await getDocumentDetail(documentId, true);
      setDoc(detail);
    } catch (err) {
      setError(normalizeApiError(err).message);
    } finally {
      setLoading(false);
    }
  }, [documentId]);

  useEffect(() => {
    void loadDetail();
  }, [loadDetail]);

  useEffect(() => {
    if (!loading && doc && highlightedRef.current) {
      if (typeof highlightedRef.current.scrollIntoView === "function") {
        highlightedRef.current.scrollIntoView({ behavior: "smooth", block: "center" });
      }
    }
  }, [loading, doc, targetPage, targetLocator]);

  const handleReindex = async () => {
    if (!doc) return;
    setReindexing(true);
    try {
      await reindexDocument(doc.id);
      addToast({
        variant: "success",
        title: "Document reindexed",
        description: `Reindexing completed for "${doc.original_filename}".`,
      });
      await loadDetail();
    } catch (err) {
      addToast({
        variant: "error",
        title: "Reindex failed",
        description: normalizeApiError(err).message,
      });
    } finally {
      setReindexing(false);
    }
  };

  const handleDelete = async () => {
    if (!doc) return;
    setDeleting(true);
    try {
      await deleteDocument(doc.id);
      addToast({
        variant: "success",
        title: "Document deleted",
        description: `"${doc.original_filename}" has been removed.`,
      });
      navigate("/documents");
    } catch (err) {
      addToast({
        variant: "error",
        title: "Delete failed",
        description: normalizeApiError(err).message,
      });
      setDeleting(false);
    }
  };

  if (loading) {
    return (
      <div className="space-y-4">
        <Skeleton className="h-6 w-40" />
        <Skeleton className="h-32 w-full" />
        <Skeleton className="h-48 w-full" />
      </div>
    );
  }

  if (error || !doc) {
    return (
      <div className="space-y-4">
        <Link
          to="/documents"
          className="inline-flex items-center gap-1.5 text-sm font-medium text-indigo-600 hover:text-indigo-800"
        >
          <ArrowLeft className="h-4 w-4" aria-hidden="true" />
          Back to Documents
        </Link>
        <ErrorBanner
          title="Could not load document"
          message={error ?? "Document not found."}
          onRetry={() => void loadDetail()}
        />
      </div>
    );
  }

  const isPdf = doc.file_type.toLowerCase() === "pdf";

  return (
    <div className="space-y-6">
      <div>
        <Link
          to="/documents"
          className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-600 hover:text-indigo-600"
        >
          <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />
          Back to Document Library
        </Link>

        <div className="mt-3 flex flex-col gap-4 sm:flex-row sm:items-start sm:justify-between">
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2.5">
              <h1 className="truncate text-2xl font-bold tracking-tight text-slate-900">
                {doc.original_filename}
              </h1>
              <StatusBadge status={doc.status} />
            </div>
            <p className="mt-1 text-xs text-slate-500">
              {doc.file_type.toUpperCase()} · {formatFileSize(doc.file_size_bytes)} · Uploaded{" "}
              {formatDateTime(doc.created_at)}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => void loadDetail()}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
              Refresh
            </button>
            <button
              type="button"
              onClick={() => void handleReindex()}
              disabled={reindexing}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50"
            >
              <RotateCw className={`h-3.5 w-3.5 ${reindexing ? "animate-spin" : ""}`} aria-hidden="true" />
              {reindexing ? "Reindexing..." : "Reindex"}
            </button>
            {doc.status === "completed" && (
              <Link
                to={`/ask?documentId=${encodeURIComponent(doc.id)}`}
                className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-2 text-xs font-medium text-white hover:bg-indigo-700"
              >
                <MessageSquareQuote className="h-3.5 w-3.5" aria-hidden="true" />
                Ask about this doc
              </Link>
            )}
            <button
              type="button"
              onClick={() => setConfirmDeleteOpen(true)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-rose-200 bg-white px-3 py-2 text-xs font-medium text-rose-700 hover:bg-rose-50"
            >
              <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
              Delete
            </button>
          </div>
        </div>
      </div>

      {/* Metadata Summary */}
      <section
        aria-label="Document metadata"
        className="grid gap-4 rounded-xl border border-slate-200 bg-white p-5 shadow-xs sm:grid-cols-2 lg:grid-cols-4"
      >
        <div>
          <p className="text-xs font-medium uppercase text-slate-500">
            {isPdf ? "Pages" : "Extracted Units"}
          </p>
          <p className="mt-1 text-sm font-semibold text-slate-900">
            {doc.page_count ?? doc.pages.length}
          </p>
        </div>
        <div>
          <p className="text-xs font-medium uppercase text-slate-500">Indexed Chunks</p>
          <p className="mt-1 text-sm font-semibold text-slate-900">{doc.chunk_count}</p>
        </div>
        <div>
          <p className="text-xs font-medium uppercase text-slate-500">Extraction Method</p>
          <p className="mt-1 text-sm font-semibold text-slate-900">
            {doc.extraction_method ?? "—"}
          </p>
        </div>
        <div>
          <p className="text-xs font-medium uppercase text-slate-500">Embedding Model</p>
          <p className="mt-1 truncate text-sm font-semibold text-slate-900" title={doc.embedding_model ?? ""}>
            {doc.embedding_model ?? "—"}
          </p>
        </div>
      </section>

      {/* Error / OCR / Warnings */}
      {doc.status === "failed" && doc.error_message && (
        <ErrorBanner title="Document processing failed" message={doc.error_message} />
      )}

      {doc.needs_ocr && (
        <div
          role="status"
          className="flex items-start gap-2.5 rounded-xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-900"
        >
          <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-600" aria-hidden="true" />
          <div>
            <p className="font-semibold">OCR Required</p>
            <p className="mt-0.5 text-xs">
              Little or no embedded text was extracted from this document. OCR is not enabled in the
              current backend pipeline.
            </p>
          </div>
        </div>
      )}

      {doc.warnings.length > 0 && (
        <div className="rounded-xl border border-amber-200 bg-amber-50/70 p-4 text-xs text-amber-900">
          <p className="font-semibold">Extraction Warnings</p>
          <ul className="mt-1.5 list-disc space-y-1 pl-5">
            {doc.warnings.map((warning, idx) => (
              <li key={idx}>{warning}</li>
            ))}
          </ul>
        </div>
      )}

      {(targetPage !== null || targetLocator) && (
        <div className="flex items-center gap-2 rounded-lg border border-indigo-200 bg-indigo-50 px-3.5 py-2.5 text-xs text-indigo-900">
          <MapPin className="h-4 w-4 shrink-0 text-indigo-600" aria-hidden="true" />
          <span>
            Highlighting cited location:{" "}
            <strong>
              {formatSourceLocation({
                sourcePageNumber: targetPage,
                sourceLocator: targetLocator,
              })}
            </strong>
          </span>
        </div>
      )}

      {/* Extracted Text Units */}
      <section aria-label="Extracted source units" className="space-y-4">
        <div className="flex items-center justify-between">
          <h2 className="text-base font-semibold text-slate-900">
            Extracted Content ({doc.pages.length})
          </h2>
          {!isPdf && (
            <span className="text-xs text-slate-500">
              Non-paginated source — identified by structural locators rather than page numbers
            </span>
          )}
        </div>

        {doc.pages.length === 0 ? (
          <div className="rounded-xl border border-dashed border-slate-300 bg-white p-8 text-center text-sm text-slate-600">
            <FileText className="mx-auto h-6 w-6 text-slate-400" aria-hidden="true" />
            <p className="mt-2">No extracted text units are available for this document.</p>
          </div>
        ) : (
          <div className="space-y-3">
            {doc.pages.map((unit) => {
              const isHighlighted = doesUnitMatchCitation(unit, targetPage, targetLocator);
              const locationTitle = formatSourceLocation({
                sourcePageNumber: unit.source_page_number,
                sourceLocator: unit.source_locator,
                sectionTitle: unit.section_title,
              });
              const displayText = unit.cleaned_text ?? unit.raw_text ?? "";

              return (
                <article
                  key={unit.id}
                  ref={isHighlighted ? highlightedRef : undefined}
                  data-highlighted={isHighlighted ? "true" : "false"}
                  className={`rounded-xl border p-5 transition ${
                    isHighlighted
                      ? "border-indigo-500 bg-indigo-50/40 ring-2 ring-indigo-200"
                      : "border-slate-200 bg-white"
                  }`}
                >
                  <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-2.5">
                    <div className="flex items-center gap-2">
                      <span className="text-sm font-semibold text-slate-900">{locationTitle}</span>
                      {isHighlighted && (
                        <span className="rounded-full bg-indigo-600 px-2 py-0.5 text-[11px] font-semibold text-white">
                          Cited Source
                        </span>
                      )}
                    </div>
                    <span className="text-xs text-slate-500">
                      {unit.char_count.toLocaleString()} chars · {unit.extraction_method}
                    </span>
                  </div>

                  {displayText.trim().length > 0 ? (
                    <pre className="mt-3 whitespace-pre-wrap font-sans text-sm leading-relaxed text-slate-700">
                      {displayText}
                    </pre>
                  ) : (
                    <p className="mt-3 text-xs italic text-slate-500">
                      No extractable text in this unit.
                    </p>
                  )}
                </article>
              );
            })}
          </div>
        )}
      </section>

      <ConfirmModal
        open={confirmDeleteOpen}
        title="Delete document?"
        description={`Permanently delete "${doc.original_filename}" and all extracted chunks? This cannot be undone.`}
        confirmLabel="Delete Document"
        destructive
        loading={deleting}
        onConfirm={() => void handleDelete()}
        onCancel={() => setConfirmDeleteOpen(false)}
      />
    </div>
  );
}
