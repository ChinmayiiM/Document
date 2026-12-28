import { useMemo, useState } from "react";
import { Check, FileText, Search } from "lucide-react";
import type { DocumentSummaryResponse } from "../../types/api";

interface DocumentSelectorProps {
  documents: DocumentSummaryResponse[];
  selectedIds: string[];
  loading: boolean;
  onChange: (nextIds: string[]) => void;
}

export function DocumentSelector({
  documents,
  selectedIds,
  loading,
  onChange,
}: DocumentSelectorProps) {
  const [filterText, setFilterText] = useState("");

  const completedDocs = useMemo(
    () => documents.filter((doc) => doc.status === "completed"),
    [documents]
  );

  const filteredDocs = useMemo(() => {
    const query = filterText.trim().toLowerCase();
    if (!query) return completedDocs;
    return completedDocs.filter((doc) =>
      doc.original_filename.toLowerCase().includes(query)
    );
  }, [completedDocs, filterText]);

  const selectedSet = useMemo(() => new Set(selectedIds), [selectedIds]);

  const toggleDoc = (docId: string) => {
    if (selectedSet.has(docId)) {
      onChange(selectedIds.filter((id) => id !== docId));
    } else {
      onChange([...selectedIds, docId]);
    }
  };

  const selectAll = () => {
    onChange(completedDocs.map((d) => d.id));
  };

  const clearAll = () => {
    onChange([]);
  };

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-sm font-semibold text-slate-900">Scope Documents</h2>
          <p className="text-xs text-slate-500">
            {selectedIds.length === 0
              ? `Searching across all ${completedDocs.length} completed document${completedDocs.length === 1 ? "" : "s"}.`
              : `${selectedIds.length} document${selectedIds.length === 1 ? "" : "s"} selected.`}
          </p>
        </div>
        {completedDocs.length > 0 && (
          <div className="flex items-center gap-2 text-xs">
            <button
              type="button"
              onClick={selectAll}
              className="font-medium text-indigo-600 hover:text-indigo-800"
            >
              Select all
            </button>
            <span className="text-slate-300" aria-hidden="true">
              |
            </span>
            <button
              type="button"
              onClick={clearAll}
              className="font-medium text-slate-600 hover:text-slate-900"
            >
              Clear
            </button>
          </div>
        )}
      </div>

      {loading ? (
        <p className="mt-3 text-xs text-slate-500">Loading available documents...</p>
      ) : completedDocs.length === 0 ? (
        <p className="mt-3 rounded-lg bg-slate-50 p-3 text-xs text-slate-600">
          No completed documents available yet. Upload and index a PDF, DOCX, or TXT file first.
        </p>
      ) : (
        <>
          {completedDocs.length > 4 && (
            <div className="relative mt-3">
              <Search
                className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-400"
                aria-hidden="true"
              />
              <input
                type="text"
                value={filterText}
                onChange={(e) => setFilterText(e.target.value)}
                placeholder="Filter documents..."
                aria-label="Filter documents"
                className="w-full rounded-lg border border-slate-200 bg-slate-50 py-1.5 pl-8 pr-3 text-xs text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:bg-white focus:outline-none"
              />
            </div>
          )}

          <div
            role="group"
            aria-label="Select documents to query"
            className="mt-3 max-h-52 space-y-1.5 overflow-y-auto pr-1"
          >
            {filteredDocs.map((doc) => {
              const checked = selectedSet.has(doc.id);
              return (
                <label
                  key={doc.id}
                  className={`flex cursor-pointer items-center justify-between gap-2 rounded-lg border px-3 py-2 text-xs transition ${
                    checked
                      ? "border-indigo-300 bg-indigo-50/70 text-indigo-950"
                      : "border-slate-200 bg-white text-slate-700 hover:bg-slate-50"
                  }`}
                >
                  <span className="flex min-w-0 items-center gap-2">
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() => toggleDoc(doc.id)}
                      className="sr-only"
                    />
                    <span
                      className={`flex h-4 w-4 shrink-0 items-center justify-center rounded border ${
                        checked
                          ? "border-indigo-600 bg-indigo-600 text-white"
                          : "border-slate-300 bg-white"
                      }`}
                      aria-hidden="true"
                    >
                      {checked && <Check className="h-3 w-3" />}
                    </span>
                    <FileText className="h-3.5 w-3.5 shrink-0 text-slate-400" aria-hidden="true" />
                    <span className="truncate font-medium" title={doc.original_filename}>
                      {doc.original_filename}
                    </span>
                  </span>
                  <span className="shrink-0 text-[11px] uppercase text-slate-500">
                    {doc.file_type} · {doc.chunk_count}c
                  </span>
                </label>
              );
            })}
            {filteredDocs.length === 0 && (
              <p className="py-2 text-center text-xs text-slate-500">
                No documents match &ldquo;{filterText}&rdquo;.
              </p>
            )}
          </div>
        </>
      )}
    </div>
  );
}
