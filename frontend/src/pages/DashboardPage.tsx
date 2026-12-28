import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Clock,
  FileText,
  FileUp,
  MessageSquareQuote,
  RefreshCw,
} from "lucide-react";
import { listDocuments } from "../api/documents";
import { fetchReadiness } from "../api/health";
import { normalizeApiError } from "../api/client";
import type { DocumentSummaryResponse, ReadinessResponse } from "../types/api";
import { MetricCard } from "../features/dashboard/MetricCard";
import { StatusBadge } from "../components/StatusBadge";
import { CardSkeleton, Skeleton } from "../components/Skeleton";
import { ErrorBanner } from "../components/ErrorBanner";
import { EmptyState } from "../components/EmptyState";
import { formatDateTime, formatFileSize } from "../utils/format";

interface DashboardCounts {
  total: number;
  completed: number;
  processing: number;
  failed: number;
}

export function DashboardPage() {
  const [counts, setCounts] = useState<DashboardCounts | null>(null);
  const [recentDocs, setRecentDocs] = useState<DocumentSummaryResponse[]>([]);
  const [readiness, setReadiness] = useState<ReadinessResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadDashboard = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [recentRes, completedRes, processingRes, uploadedRes, failedRes, readyRes] =
        await Promise.all([
          listDocuments({ page: 1, page_size: 5 }),
          listDocuments({ page: 1, page_size: 1, status: "completed" }),
          listDocuments({ page: 1, page_size: 1, status: "processing" }),
          listDocuments({ page: 1, page_size: 1, status: "uploaded" }),
          listDocuments({ page: 1, page_size: 1, status: "failed" }),
          fetchReadiness().catch(() => null),
        ]);

      setRecentDocs(recentRes.items);
      setCounts({
        total: recentRes.total,
        completed: completedRes.total,
        processing: processingRes.total + uploadedRes.total,
        failed: failedRes.total,
      });
      setReadiness(readyRes);
    } catch (err) {
      setError(normalizeApiError(err).message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadDashboard();
  }, [loadDashboard]);

  return (
    <div className="space-y-6">
      <header className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">Dashboard</h1>
          <p className="mt-1 text-sm text-slate-600">
            Overview of indexed documents, backend readiness, and quick actions.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            onClick={() => void loadDashboard()}
            disabled={loading}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} aria-hidden="true" />
            Refresh
          </button>
          <Link
            to="/documents"
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 hover:border-indigo-300 hover:text-indigo-700"
          >
            <FileUp className="h-4 w-4" aria-hidden="true" />
            Upload Document
          </Link>
          <Link
            to="/ask"
            className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-medium text-white shadow-xs hover:bg-indigo-700"
          >
            <MessageSquareQuote className="h-4 w-4" aria-hidden="true" />
            Ask a Question
          </Link>
        </div>
      </header>

      {error && (
        <ErrorBanner
          title="Unable to load dashboard metrics"
          message={error}
          onRetry={() => void loadDashboard()}
        />
      )}

      {/* KPI Metrics */}
      <section aria-label="Document summary metrics" className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {loading || !counts ? (
          <>
            <CardSkeleton />
            <CardSkeleton />
            <CardSkeleton />
            <CardSkeleton />
          </>
        ) : (
          <>
            <MetricCard
              label="Total Documents"
              value={counts.total}
              helper="Stored in library"
              icon={FileText}
              accent="indigo"
            />
            <MetricCard
              label="Completed"
              value={counts.completed}
              helper="Ready for semantic Q&A"
              icon={CheckCircle2}
              accent="emerald"
            />
            <MetricCard
              label="In Progress"
              value={counts.processing}
              helper="Uploaded or processing"
              icon={Clock}
              accent="amber"
            />
            <MetricCard
              label="Failed"
              value={counts.failed}
              helper="Needs inspection or reindex"
              icon={AlertTriangle}
              accent="rose"
            />
          </>
        )}
      </section>

      <div className="grid gap-6 lg:grid-cols-3">
        {/* Recent Documents */}
        <section
          aria-label="Recent documents"
          className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs lg:col-span-2"
        >
          <div className="flex items-center justify-between gap-2">
            <h2 className="text-base font-semibold text-slate-900">Recent Documents</h2>
            <Link
              to="/documents"
              className="inline-flex items-center gap-1 text-xs font-medium text-indigo-600 hover:text-indigo-800"
            >
              View all
              <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
            </Link>
          </div>

          {loading ? (
            <div className="mt-4 space-y-3">
              <Skeleton className="h-12 w-full" />
              <Skeleton className="h-12 w-full" />
              <Skeleton className="h-12 w-full" />
            </div>
          ) : recentDocs.length === 0 ? (
            <div className="mt-4">
              <EmptyState
                icon={FileText}
                title="No documents uploaded yet"
                description="Upload a PDF, DOCX, or TXT file to extract text, index embeddings, and start asking cited questions."
                action={
                  <Link
                    to="/documents"
                    className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-700"
                  >
                    <FileUp className="h-4 w-4" aria-hidden="true" />
                    Go to Documents
                  </Link>
                }
              />
            </div>
          ) : (
            <ul className="mt-4 divide-y divide-slate-100">
              {recentDocs.map((doc) => (
                <li
                  key={doc.id}
                  className="flex flex-wrap items-center justify-between gap-3 py-3 first:pt-0 last:pb-0"
                >
                  <div className="min-w-0 flex-1">
                    <Link
                      to={`/documents/${encodeURIComponent(doc.id)}`}
                      className="block truncate text-sm font-medium text-slate-900 hover:text-indigo-600"
                    >
                      {doc.original_filename}
                    </Link>
                    <p className="mt-0.5 text-xs text-slate-500">
                      {doc.file_type.toUpperCase()} · {formatFileSize(doc.file_size_bytes)} ·{" "}
                      {doc.chunk_count} chunks · {formatDateTime(doc.created_at)}
                    </p>
                  </div>
                  <StatusBadge status={doc.status} />
                </li>
              ))}
            </ul>
          )}
        </section>

        {/* Backend Readiness */}
        <section
          aria-label="Backend readiness"
          className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs"
        >
          <div className="flex items-center gap-2">
            <Activity className="h-4.5 w-4.5 text-indigo-600" aria-hidden="true" />
            <h2 className="text-base font-semibold text-slate-900">Backend Readiness</h2>
          </div>

          {loading ? (
            <div className="mt-4 space-y-2.5">
              <Skeleton className="h-5 w-32" />
              <Skeleton className="h-4 w-full" />
              <Skeleton className="h-4 w-full" />
              <Skeleton className="h-4 w-3/4" />
            </div>
          ) : !readiness ? (
            <p className="mt-4 rounded-lg border border-rose-200 bg-rose-50 p-3 text-xs text-rose-800">
              Could not reach <code>/health/ready</code>. Confirm the FastAPI backend is running.
            </p>
          ) : (
            <div className="mt-4 space-y-3 text-xs">
              <div className="flex items-center justify-between rounded-lg bg-slate-50 px-3 py-2">
                <span className="font-medium text-slate-700">Overall Status</span>
                <span
                  className={`rounded-full px-2 py-0.5 font-semibold ${
                    readiness.status === "ready"
                      ? "bg-emerald-100 text-emerald-800"
                      : "bg-amber-100 text-amber-800"
                  }`}
                >
                  {readiness.status === "ready" ? "Ready" : "Not Ready"}
                </span>
              </div>

              <dl className="space-y-2 text-slate-600">
                <div className="flex justify-between">
                  <dt>PostgreSQL</dt>
                  <dd className="font-medium text-slate-900">
                    {readiness.checks.database_connected ? "Connected" : "Disconnected"}
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt>pgvector</dt>
                  <dd className="font-medium text-slate-900">
                    {readiness.checks.pgvector_installed
                      ? readiness.checks.pgvector_version ?? "Installed"
                      : "Missing"}
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt>Schema</dt>
                  <dd className="font-medium text-slate-900">
                    {readiness.checks.schema_ready ? "Ready" : "Incomplete"}
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt>Embedding Dim</dt>
                  <dd className="font-medium text-slate-900">
                    {readiness.checks.actual_embedding_dimension ?? "—"} /{" "}
                    {readiness.checks.expected_embedding_dimension}
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt>Storage</dt>
                  <dd className="font-medium text-slate-900">
                    {readiness.checks.storage_writable ? "Writable" : "Read-only"}
                  </dd>
                </div>
              </dl>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
