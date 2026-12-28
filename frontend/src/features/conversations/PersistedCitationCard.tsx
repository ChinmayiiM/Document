import { Link } from "react-router-dom";
import { ArrowUpRight, CheckCircle2, FileText, MapPin } from "lucide-react";
import type { MessageCitationItem } from "../../types/api";
import { formatSimilarity } from "../../utils/format";
import { buildDocumentCitationUrl, formatSourceLocation } from "../../utils/sourceLocator";

interface PersistedCitationCardProps {
  citation: MessageCitationItem;
}

export function PersistedCitationCard({ citation }: PersistedCitationCardProps) {
  const label = citation.source_id ?? `S${citation.citation_index}`;
  const locationText = formatSourceLocation({
    sourcePageNumber: citation.source_page_number,
    sourceLocator: citation.source_locator,
    sectionTitle: citation.section_title,
  });
  const detailHref = buildDocumentCitationUrl({
    documentId: citation.document_id,
    sourcePageNumber: citation.source_page_number,
    sourceLocator: citation.source_locator,
  });

  return (
    <article
      aria-label={`Verified citation ${label}`}
      className="rounded-lg border border-indigo-100 bg-indigo-50/40 p-3 text-xs transition hover:border-indigo-300"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex min-w-0 items-center gap-2">
          <span className="inline-flex shrink-0 items-center rounded bg-indigo-600 px-1.5 py-0.5 text-[11px] font-bold text-white">
            [{label}]
          </span>
          <span className="flex min-w-0 items-center gap-1 font-semibold text-slate-900">
            <FileText className="h-3.5 w-3.5 shrink-0 text-slate-400" aria-hidden="true" />
            <span className="truncate" title={citation.document_name}>
              {citation.document_name}
            </span>
          </span>
          {citation.is_verified && (
            <span className="inline-flex shrink-0 items-center gap-0.5 rounded-full bg-emerald-100 px-1.5 py-0.5 text-[10px] font-semibold text-emerald-800">
              <CheckCircle2 className="h-2.5 w-2.5" aria-hidden="true" />
              Verified
            </span>
          )}
        </div>

        <div className="flex items-center gap-2">
          {citation.relevance_score !== null && (
            <span className="rounded-full bg-white px-2 py-0.5 text-[11px] font-medium text-slate-600">
              {formatSimilarity(citation.relevance_score)}
            </span>
          )}
          <Link
            to={detailHref}
            className="inline-flex items-center gap-0.5 rounded-md border border-indigo-200 bg-white px-2 py-0.5 font-medium text-indigo-700 hover:bg-indigo-100"
          >
            View source
            <ArrowUpRight className="h-3 w-3" aria-hidden="true" />
          </Link>
        </div>
      </div>

      <div className="mt-1.5 flex items-center gap-1 text-[11px] text-slate-600">
        <MapPin className="h-3 w-3 shrink-0 text-slate-400" aria-hidden="true" />
        <span>{locationText}</span>
      </div>

      {citation.supporting_passage && (
        <blockquote className="mt-2 rounded border-l-2 border-indigo-300 bg-white/90 px-2.5 py-1.5 text-[11px] leading-relaxed text-slate-700">
          &ldquo;{citation.supporting_passage}&rdquo;
        </blockquote>
      )}
    </article>
  );
}
