import { Link } from "react-router-dom";
import {
  ChevronLeft,
  ChevronRight,
  ExternalLink,
  FileText,
  RefreshCw,
  Trash2,
} from "lucide-react";
import type { DocumentSummaryResponse } from "../../types/api";
import { StatusBadge } from "../../components/StatusBadge";
import { formatDateTime, formatFileSize } from "../../utils/format";

interface DocumentTableProps {
  documents: DocumentSummaryResponse[];
  page: number;
  totalPages: number;
  total: number;
  refreshingIds: Record<string, boolean>;
  onPageChange: (nextPage: number) => void;
  onRefreshStatus: (documentId: string) => void;
  onRequestDelete: (doc: DocumentSummaryResponse) => void;
}

export function DocumentTable({
  documents,
  page,
  totalPages,
  total,
  refreshingIds,
  onPageChange,
  onRefreshStatus,
  onRequestDelete,
}: DocumentTableProps) {
  return (
    <div className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-xs">
      <div className="overflow-x-auto">
        <table className="min-w-full divide-y divide-slate-200 text-left text-sm">
          <thead className="bg-slate-50 text-xs font-semibold uppercase tracking-wide text-slate-500">
            <tr>
              <th scope="col" className="px-4 py-3">
                Document
              </th>
              <th scope="col" className="px-4 py-3">
                Type &amp; Size
              </th>
              <th scope="col" className="px-4 py-3">
                Status
              </th>
              <th scope="col" className="px-4 py-3">
                Chunks / Structure
              </th>
              <th scope="col" className="px-4 py-3">
                Uploaded
              </th>
              <th scope="col" className="px-4 py-3 text-right">
                Actions
              </th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100 bg-white">
            {documents.map((doc) => {
              const isInProgress = doc.status === "uploaded" || doc.status === "processing";
              const isRefreshing = Boolean(refreshingIds[doc.id]);
              const isPdf = doc.file_type.toLowerCase() === "pdf";

              return (
                <tr key={doc.id} className="transition hover:bg-slate-50/70">
                  <td className="max-w-xs px-4 py-3.5">
                    <div className="flex items-start gap-2.5">
                      <FileText
                        className="mt-0.5 h-4 w-4 shrink-0 text-slate-400"
                        aria-hidden="true"
                      />
                      <div className="min-w-0">
                        <Link
                          to={`/documents/${encodeURIComponent(doc.id)}`}
                          className="block truncate font-medium text-slate-900 hover:text-indigo-600"
                          title={doc.original_filename}
                        >
                          {doc.original_filename}
                        </Link>
                        {doc.needs_ocr && (
                          <span className="mt-0.5 inline-block text-xs text-amber-700">
                            Needs OCR (no embedded text found)
                          </span>
                        )}
                        {doc.error_message && (
                          <span className="mt-0.5 block truncate text-xs text-rose-700" title={doc.error_message}>
                            {doc.error_message}
                          </span>
                        )}
                      </div>
                    </div>
                  </td>

                  <td className="whitespace-nowrap px-4 py-3.5 text-slate-600">
                    <span className="inline-flex rounded bg-slate-100 px-1.5 py-0.5 text-xs font-semibold uppercase text-slate-700">
                      {doc.file_type}
                    </span>
                    <span className="ml-2 text-xs text-slate-500">
                      {formatFileSize(doc.file_size_bytes)}
                    </span>
                  </td>

                  <td className="whitespace-nowrap px-4 py-3.5">
                    <StatusBadge status={doc.status} />
                  </td>

                  <td className="whitespace-nowrap px-4 py-3.5 text-xs text-slate-600">
                    <div>{doc.chunk_count} chunks</div>
                    {doc.page_count !== null && (
                      <div className="text-slate-500">
                        {doc.page_count} {isPdf ? (doc.page_count === 1 ? "page" : "pages") : doc.page_count === 1 ? "unit" : "units"}
                      </div>
                    )}
                  </td>

                  <td className="whitespace-nowrap px-4 py-3.5 text-xs text-slate-600">
                    {formatDateTime(doc.created_at)}
                  </td>

                  <td className="whitespace-nowrap px-4 py-3.5 text-right">
                    <div className="inline-flex items-center justify-end gap-1.5">
                      {isInProgress && (
                        <button
                          type="button"
                          onClick={() => onRefreshStatus(doc.id)}
                          disabled={isRefreshing}
                          aria-label={`Refresh status for ${doc.original_filename}`}
                          className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50"
                        >
                          <RefreshCw
                            className={`h-3.5 w-3.5 ${isRefreshing ? "animate-spin" : ""}`}
                            aria-hidden="true"
                          />
                          Refresh
                        </button>
                      )}
                      <Link
                        to={`/documents/${encodeURIComponent(doc.id)}`}
                        className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:border-indigo-300 hover:text-indigo-700"
                      >
                        <ExternalLink className="h-3.5 w-3.5" aria-hidden="true" />
                        Details
                      </Link>
                      <button
                        type="button"
                        onClick={() => onRequestDelete(doc)}
                        aria-label={`Delete ${doc.original_filename}`}
                        className="inline-flex items-center gap-1 rounded-lg border border-rose-200 bg-white px-2.5 py-1.5 text-xs font-medium text-rose-700 hover:bg-rose-50"
                      >
                        <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                        Delete
                      </button>
                    </div>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {totalPages > 1 && (
        <div className="flex items-center justify-between border-t border-slate-200 bg-slate-50/70 px-4 py-3 text-xs text-slate-600">
          <span>
            Showing page <strong className="text-slate-900">{page}</strong> of{" "}
            <strong className="text-slate-900">{totalPages}</strong> ({total} total)
          </span>
          <div className="inline-flex items-center gap-2">
            <button
              type="button"
              onClick={() => onPageChange(page - 1)}
              disabled={page <= 1}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 font-medium text-slate-700 hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
            >
              <ChevronLeft className="h-3.5 w-3.5" aria-hidden="true" />
              Previous
            </button>
            <button
              type="button"
              onClick={() => onPageChange(page + 1)}
              disabled={page >= totalPages}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 font-medium text-slate-700 hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
            >
              Next
              <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
