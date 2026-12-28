import { Link } from "react-router-dom";
import { ArrowUpRight, FileText, MapPin } from "lucide-react";
import type { VerifiedCitationItem } from "../../types/api";
import { formatSimilarity } from "../../utils/format";
import { buildDocumentCitationUrl, formatSourceLocation } from "../../utils/sourceLocator";

interface CitationCardProps {
  citation: VerifiedCitationItem;
}

export function CitationCard({ citation }: CitationCardProps) {
  const locationLabel = formatSourceLocation({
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
    <article className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs transition hover:border-indigo-200">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="flex min-w-0 items-center gap-2">
          <span className="inline-flex items-center rounded-md bg-indigo-600 px-2 py-0.5 text-xs font-bold text-white">
            [{citation.source_id}]
          </span>
          <div className="flex min-w-0 items-center gap-1.5 text-sm font-semibold text-slate-900">
            <FileText className="h-4 w-4 shrink-0 text-slate-400" aria-hidden="true" />
            <span className="truncate" title={citation.filename}>
              {citation.filename}
            </span>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <span className="rounded-full bg-slate-100 px-2.5 py-0.5 text-xs font-medium text-slate-700">
            Similarity {formatSimilarity(citation.similarity)}
          </span>
          <Link
            to={detailHref}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-indigo-700 hover:border-indigo-300 hover:bg-indigo-50"
          >
            View source
            <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
          </Link>
        </div>
      </div>

      <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-slate-600">
        <span className="inline-flex items-center gap-1">
          <MapPin className="h-3.5 w-3.5 text-slate-400" aria-hidden="true" />
          <span>{locationLabel}</span>
        </span>
        <span className="text-slate-400">Chunk #{citation.chunk_index}</span>
      </div>

      {citation.excerpt && (
        <blockquote className="mt-3 rounded-lg border-l-2 border-indigo-300 bg-slate-50 px-3.5 py-2.5 text-xs leading-relaxed text-slate-700">
          &ldquo;{citation.excerpt}&rdquo;
        </blockquote>
      )}
    </article>
  );
}
