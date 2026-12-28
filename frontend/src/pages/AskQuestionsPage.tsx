import { useCallback, useEffect, useState, type FormEvent } from "react";
import { useSearchParams } from "react-router-dom";
import { Loader2, MessageSquareQuote, Send, SlidersHorizontal } from "lucide-react";
import { generateAnswer } from "../api/answers";
import { listDocuments } from "../api/documents";
import { normalizeApiError } from "../api/client";
import type { AnswerRequest, AnswerResponse, DocumentSummaryResponse } from "../types/api";
import { DocumentSelector } from "../features/questions/DocumentSelector";
import { AnswerPanel } from "../features/questions/AnswerPanel";
import { ErrorBanner } from "../components/ErrorBanner";

export function AskQuestionsPage() {
  const [searchParams] = useSearchParams();
  const initialDocId = searchParams.get("documentId");

  const [documents, setDocuments] = useState<DocumentSummaryResponse[]>([]);
  const [loadingDocs, setLoadingDocs] = useState(true);
  const [docsError, setDocsError] = useState<string | null>(null);

  const [selectedDocIds, setSelectedDocIds] = useState<string[]>(
    initialDocId ? [initialDocId] : []
  );
  const [question, setQuestion] = useState("");
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [topK, setTopK] = useState<string>("");
  const [minSimilarity, setMinSimilarity] = useState<string>("");

  const [submitting, setSubmitting] = useState(false);
  const [answerError, setAnswerError] = useState<string | null>(null);
  const [answerResponse, setAnswerResponse] = useState<AnswerResponse | null>(null);

  const loadDocuments = useCallback(async () => {
    setLoadingDocs(true);
    setDocsError(null);
    try {
      const res = await listDocuments({ page: 1, page_size: 100 });
      setDocuments(res.items);
    } catch (err) {
      setDocsError(normalizeApiError(err).message);
    } finally {
      setLoadingDocs(false);
    }
  }, []);

  useEffect(() => {
    void loadDocuments();
  }, [loadDocuments]);

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault();
    const trimmed = question.trim();
    if (!trimmed) {
      return;
    }

    setSubmitting(true);
    setAnswerError(null);

    const payload: AnswerRequest = {
      question: trimmed,
    };

    if (selectedDocIds.length > 0) {
      payload.document_ids = selectedDocIds;
    }

    if (topK.trim() !== "") {
      const parsedTopK = Number(topK);
      if (Number.isInteger(parsedTopK) && parsedTopK >= 1 && parsedTopK <= 20) {
        payload.top_k = parsedTopK;
      }
    }

    if (minSimilarity.trim() !== "") {
      const parsedSim = Number(minSimilarity);
      if (Number.isFinite(parsedSim) && parsedSim >= 0 && parsedSim <= 1) {
        payload.min_similarity = parsedSim;
      }
    }

    try {
      const result = await generateAnswer(payload);
      setAnswerResponse(result);
    } catch (err) {
      setAnswerError(normalizeApiError(err).message);
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="space-y-6">
      <header>
        <h1 className="text-2xl font-bold tracking-tight text-slate-900">Ask Questions</h1>
        <p className="mt-1 text-sm text-slate-600">
          Query your indexed documents and inspect server-verified citations for every answer.
        </p>
      </header>

      {docsError && (
        <ErrorBanner
          title="Could not load document list"
          message={docsError}
          onRetry={() => void loadDocuments()}
        />
      )}

      <div className="grid gap-6 lg:grid-cols-3">
        {/* Left: Question Form + Answer */}
        <div className="space-y-6 lg:col-span-2">
          <form
            onSubmit={(e) => void handleSubmit(e)}
            className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs"
          >
            <label
              htmlFor="question-input"
              className="block text-sm font-semibold text-slate-900"
            >
              Your Question
            </label>
            <textarea
              id="question-input"
              rows={3}
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              disabled={submitting}
              placeholder="Ask a specific question grounded in your uploaded documents..."
              className="mt-2 w-full resize-y rounded-lg border border-slate-300 bg-white px-3.5 py-2.5 text-sm text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-200 disabled:bg-slate-50"
            />

            <div className="mt-3 flex flex-wrap items-center justify-between gap-3">
              <button
                type="button"
                onClick={() => setShowAdvanced((prev) => !prev)}
                aria-expanded={showAdvanced}
                className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-600 hover:text-indigo-600"
              >
                <SlidersHorizontal className="h-3.5 w-3.5" aria-hidden="true" />
                {showAdvanced ? "Hide retrieval options" : "Retrieval options"}
              </button>

              <button
                type="submit"
                disabled={submitting || question.trim().length === 0}
                className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white shadow-xs transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-60"
              >
                {submitting ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                    Generating Answer...
                  </>
                ) : (
                  <>
                    <Send className="h-4 w-4" aria-hidden="true" />
                    Ask Question
                  </>
                )}
              </button>
            </div>

            {showAdvanced && (
              <div className="mt-4 grid gap-4 border-t border-slate-100 pt-4 sm:grid-cols-2">
                <div>
                  <label
                    htmlFor="top-k-input"
                    className="block text-xs font-medium text-slate-700"
                  >
                    Top-K Chunks (1–20, optional)
                  </label>
                  <input
                    id="top-k-input"
                    type="number"
                    min={1}
                    max={20}
                    step={1}
                    value={topK}
                    onChange={(e) => setTopK(e.target.value)}
                    placeholder="Backend default"
                    className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-1.5 text-xs text-slate-900 focus:border-indigo-500 focus:outline-none"
                  />
                </div>
                <div>
                  <label
                    htmlFor="min-similarity-input"
                    className="block text-xs font-medium text-slate-700"
                  >
                    Min Similarity (0.0–1.0, optional)
                  </label>
                  <input
                    id="min-similarity-input"
                    type="number"
                    min={0}
                    max={1}
                    step={0.05}
                    value={minSimilarity}
                    onChange={(e) => setMinSimilarity(e.target.value)}
                    placeholder="Backend default"
                    className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-1.5 text-xs text-slate-900 focus:border-indigo-500 focus:outline-none"
                  />
                </div>
              </div>
            )}
          </form>

          {answerError && (
            <ErrorBanner title="Answer generation failed" message={answerError} />
          )}

          {submitting && (
            <div
              role="status"
              className="flex items-center gap-3 rounded-xl border border-indigo-200 bg-indigo-50/70 p-4 text-sm text-indigo-900"
            >
              <Loader2 className="h-5 w-5 animate-spin text-indigo-600" aria-hidden="true" />
              <span>Retrieving relevant chunks and generating a grounded answer...</span>
            </div>
          )}

          {!submitting && answerResponse && <AnswerPanel response={answerResponse} />}

          {!submitting && !answerResponse && !answerError && (
            <div className="rounded-xl border border-dashed border-slate-300 bg-white px-6 py-10 text-center">
              <MessageSquareQuote
                className="mx-auto h-7 w-7 text-slate-400"
                aria-hidden="true"
              />
              <p className="mt-3 text-sm font-medium text-slate-900">
                Ask a question to get a grounded answer
              </p>
              <p className="mt-1 text-xs text-slate-500">
                Answers are generated strictly from retrieved document chunks and verified against
                chunk metadata.
              </p>
            </div>
          )}
        </div>

        {/* Right: Document Selector */}
        <aside className="lg:col-span-1">
          <DocumentSelector
            documents={documents}
            selectedIds={selectedDocIds}
            loading={loadingDocs}
            onChange={setSelectedDocIds}
          />
        </aside>
      </div>
    </div>
  );
}
