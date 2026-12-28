import { AlertTriangle, CheckCircle2, Info, ShieldAlert } from "lucide-react";
import type { AnswerResponse } from "../../types/api";
import { formatLatency } from "../../utils/format";
import { CitationCard } from "./CitationCard";

interface AnswerPanelProps {
  response: AnswerResponse;
}

export function AnswerPanel({ response }: AnswerPanelProps) {
  const isInsufficient = response.status === "insufficient_evidence";

  return (
    <div className="space-y-5">
      {/* Main Answer Card */}
      <section
        aria-label="Generated answer"
        className={`rounded-xl border p-6 shadow-xs ${
          isInsufficient
            ? "border-amber-200 bg-amber-50/60"
            : "border-slate-200 bg-white"
        }`}
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            {isInsufficient ? (
              <AlertTriangle className="h-5 w-5 text-amber-600" aria-hidden="true" />
            ) : (
              <CheckCircle2 className="h-5 w-5 text-emerald-600" aria-hidden="true" />
            )}
            <h2 className="text-base font-semibold text-slate-900">
              {isInsufficient ? "Insufficient Evidence" : "Grounded Answer"}
            </h2>
          </div>

          <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500">
            <span className="rounded-full bg-slate-100 px-2.5 py-0.5 font-medium text-slate-700">
              {response.provider.model}
            </span>
            <span>
              {response.retrieval.retrieved_chunks_count} chunk
              {response.retrieval.retrieved_chunks_count === 1 ? "" : "s"} retrieved
            </span>
            {response.provider.latency_ms !== null && (
              <span>· {formatLatency(response.provider.latency_ms)}</span>
            )}
          </div>
        </div>

        <div className="mt-4 whitespace-pre-wrap text-sm leading-relaxed text-slate-800">
          {response.answer}
        </div>

        {isInsufficient && response.insufficient_evidence_reason && (
          <p className="mt-3 rounded-lg border border-amber-200 bg-white/80 px-3 py-2 text-xs text-amber-900">
            <strong>Reason:</strong> {response.insufficient_evidence_reason}
          </p>
        )}

        {response.rejected_citations.length > 0 && (
          <div className="mt-4 flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-900">
            <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" aria-hidden="true" />
            <span>
              {response.rejected_citations.length} unverified citation
              {response.rejected_citations.length === 1 ? " was" : "s were"} stripped by server-side
              citation validation.
            </span>
          </div>
        )}

        <div className="mt-4 flex items-start gap-2 border-t border-slate-200/80 pt-3 text-xs text-slate-500">
          <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-slate-400" aria-hidden="true" />
          <span>
            Citation validation verifies that each cited source ID, document, chunk, and locator
            matches retrieved context metadata; it does not independently guarantee semantic
            entailment.
          </span>
        </div>
      </section>

      {/* Citations Section */}
      <section aria-label="Verified citations">
        <div className="mb-3 flex items-center justify-between">
          <h3 className="text-sm font-semibold text-slate-900">
            Verified Citations ({response.citations.length})
          </h3>
          {response.citations.length > 0 && (
            <span className="text-xs text-slate-500">
              Click any citation to inspect its exact source unit
            </span>
          )}
        </div>

        {response.citations.length === 0 ? (
          <div className="rounded-xl border border-dashed border-slate-300 bg-white p-6 text-center text-sm text-slate-600">
            {isInsufficient
              ? "No verified citations were attached because the retrieved sources did not contain enough evidence."
              : "No verified citations were returned for this answer."}
          </div>
        ) : (
          <div className="grid gap-3">
            {response.citations.map((citation) => (
              <CitationCard key={`${citation.source_id}-${citation.chunk_id}`} citation={citation} />
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
