import { useCallback, useEffect, useState } from "react";
import { FileText, RefreshCw } from "lucide-react";
import {
  deleteDocument,
  getDocumentStatus,
  listDocuments,
} from "../api/documents";
import { normalizeApiError } from "../api/client";
import type {
  DocumentStatus,
  DocumentSummaryResponse,
  DocumentUploadResponse,
} from "../types/api";
import { UploadDropzone } from "../features/documents/UploadDropzone";
import { DocumentTable } from "../features/documents/DocumentTable";
import { ConfirmModal } from "../components/ConfirmModal";
import { EmptyState } from "../components/EmptyState";
import { ErrorBanner } from "../components/ErrorBanner";
import { Skeleton } from "../components/Skeleton";
import { useToast } from "../components/toastContext";

const STATUS_FILTERS: Array<{ label: string; value: DocumentStatus | "all" }> = [
  { label: "All", value: "all" },
  { label: "Completed", value: "completed" },
  { label: "Processing", value: "processing" },
  { label: "Uploaded", value: "uploaded" },
  { label: "Failed", value: "failed" },
];

export function DocumentsPage() {
  const { addToast } = useToast();
  const [documents, setDocuments] = useState<DocumentSummaryResponse[]>([]);
  const [page, setPage] = useState(1);
  const [totalPages, setTotalPages] = useState(1);
  const [total, setTotal] = useState(0);
  const [statusFilter, setStatusFilter] = useState<DocumentStatus | "all">("all");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [refreshingIds, setRefreshingIds] = useState<Record<string, boolean>>({});
  const [deleteTarget, setDeleteTarget] = useState<DocumentSummaryResponse | null>(null);
  const [deleting, setDeleting] = useState(false);

  const loadDocuments = useCallback(
    async (targetPage: number, filter: DocumentStatus | "all") => {
      setLoading(true);
      setError(null);
      try {
        const res = await listDocuments({
          page: targetPage,
          page_size: 20,
          ...(filter === "all" ? {} : { status: filter }),
        });
        setDocuments(res.items);
        setPage(res.page);
        setTotalPages(Math.max(1, res.total_pages));
        setTotal(res.total);
      } catch (err) {
        setError(normalizeApiError(err).message);
      } finally {
        setLoading(false);
      }
    },
    []
  );

  useEffect(() => {
    void loadDocuments(page, statusFilter);
  }, [loadDocuments, page, statusFilter]);

  const handleUploaded = (uploaded: DocumentUploadResponse) => {
    addToast({
      variant: "success",
      title: "Document uploaded",
      description: `${uploaded.original_filename} is ${uploaded.status}.`,
    });
    setPage(1);
    void loadDocuments(1, statusFilter);
  };

  const handleFilterChange = (nextFilter: DocumentStatus | "all") => {
    setStatusFilter(nextFilter);
    setPage(1);
  };

  const handleRefreshStatus = async (documentId: string) => {
    setRefreshingIds((prev) => ({ ...prev, [documentId]: true }));
    try {
      const statusRes = await getDocumentStatus(documentId);
      setDocuments((prev) =>
        prev.map((doc) =>
          doc.id === documentId
            ? {
                ...doc,
                status: statusRes.status,
                page_count: statusRes.page_count,
                chunk_count: statusRes.chunk_count,
                extraction_method: statusRes.extraction_method,
                indexing_status: statusRes.indexing_status,
                embedding_model: statusRes.embedding_model,
                needs_ocr: statusRes.needs_ocr,
                warnings: statusRes.warnings,
                error_message: statusRes.error_message,
                updated_at: statusRes.updated_at,
                processed_at: statusRes.processed_at,
              }
            : doc
        )
      );
      addToast({
        variant: "info",
        title: "Status updated",
        description: `Current status: ${statusRes.status}`,
      });
    } catch (err) {
      addToast({
        variant: "error",
        title: "Failed to refresh status",
        description: normalizeApiError(err).message,
      });
    } finally {
      setRefreshingIds((prev) => ({ ...prev, [documentId]: false }));
    }
  };

  const handleConfirmDelete = async () => {
    if (!deleteTarget) return;
    setDeleting(true);
    try {
      await deleteDocument(deleteTarget.id);
      addToast({
        variant: "success",
        title: "Document deleted",
        description: `"${deleteTarget.original_filename}" has been removed.`,
      });
      setDeleteTarget(null);
      const nextPage = documents.length === 1 && page > 1 ? page - 1 : page;
      setPage(nextPage);
      await loadDocuments(nextPage, statusFilter);
    } catch (err) {
      addToast({
        variant: "error",
        title: "Delete failed",
        description: normalizeApiError(err).message,
      });
    } finally {
      setDeleting(false);
    }
  };

  return (
    <div className="space-y-6">
      <header className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">Document Library</h1>
          <p className="mt-1 text-sm text-slate-600">
            Upload PDF, DOCX, or TXT files and monitor indexing status.
          </p>
        </div>
        <button
          type="button"
          onClick={() => void loadDocuments(page, statusFilter)}
          disabled={loading}
          className="inline-flex items-center gap-1.5 self-start rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} aria-hidden="true" />
          Refresh List
        </button>
      </header>

      <UploadDropzone onUploaded={handleUploaded} />

      {/* Filter Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div role="tablist" aria-label="Filter documents by status" className="flex flex-wrap gap-1.5">
          {STATUS_FILTERS.map((item) => {
            const active = statusFilter === item.value;
            return (
              <button
                key={item.value}
                type="button"
                role="tab"
                aria-selected={active}
                onClick={() => handleFilterChange(item.value)}
                className={`rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                  active
                    ? "bg-indigo-600 text-white shadow-xs"
                    : "border border-slate-200 bg-white text-slate-700 hover:bg-slate-50"
                }`}
              >
                {item.label}
              </button>
            );
          })}
        </div>
        <p className="text-xs text-slate-500">
          {total} document{total === 1 ? "" : "s"}
        </p>
      </div>

      {error && (
        <ErrorBanner
          title="Could not load documents"
          message={error}
          onRetry={() => void loadDocuments(page, statusFilter)}
        />
      )}

      {loading ? (
        <div className="space-y-3 rounded-xl border border-slate-200 bg-white p-5">
          <Skeleton className="h-10 w-full" />
          <Skeleton className="h-10 w-full" />
          <Skeleton className="h-10 w-full" />
        </div>
      ) : documents.length === 0 ? (
        <EmptyState
          icon={FileText}
          title={
            statusFilter === "all"
              ? "Your document library is empty"
              : `No ${statusFilter} documents`
          }
          description={
            statusFilter === "all"
              ? "Upload a PDF, DOCX, or TXT document above to begin indexing."
              : "Try switching the status filter or uploading a new document."
          }
        />
      ) : (
        <DocumentTable
          documents={documents}
          page={page}
          totalPages={totalPages}
          total={total}
          refreshingIds={refreshingIds}
          onPageChange={setPage}
          onRefreshStatus={(id) => void handleRefreshStatus(id)}
          onRequestDelete={(doc) => setDeleteTarget(doc)}
        />
      )}

      <ConfirmModal
        open={Boolean(deleteTarget)}
        title="Delete document?"
        description={
          deleteTarget
            ? `Permanently delete "${deleteTarget.original_filename}" and all of its extracted text and vector embeddings? This cannot be undone.`
            : ""
        }
        confirmLabel="Delete Document"
        destructive
        loading={deleting}
        onConfirm={() => void handleConfirmDelete()}
        onCancel={() => setDeleteTarget(null)}
      />
    </div>
  );
}
