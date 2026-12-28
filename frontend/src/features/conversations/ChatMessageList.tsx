import { useEffect, useRef } from "react";
import { AlertTriangle, Bot, Info, Loader2, MessageSquareQuote, User } from "lucide-react";
import type { ConversationMessageItem } from "../../types/api";
import { formatDateTime } from "../../utils/format";
import { PersistedCitationCard } from "./PersistedCitationCard";

interface ChatMessageListProps {
  messages: ConversationMessageItem[];
  loading: boolean;
  sending: boolean;
  hasAttachedDocs: boolean;
}

export function ChatMessageList({
  messages,
  loading,
  sending,
  hasAttachedDocs,
}: ChatMessageListProps) {
  const bottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (typeof bottomRef.current?.scrollIntoView === "function") {
      bottomRef.current.scrollIntoView({ behavior: "smooth", block: "end" });
    }
  }, [messages.length, sending]);

  if (loading) {
    return (
      <div className="flex flex-1 items-center justify-center p-8 text-sm text-slate-500">
        <Loader2 className="mr-2 h-4 w-4 animate-spin text-indigo-600" aria-hidden="true" />
        Loading conversation history...
      </div>
    );
  }

  if (messages.length === 0 && !sending) {
    return (
      <div className="flex flex-1 flex-col items-center justify-center px-6 py-12 text-center">
        <div className="rounded-full bg-indigo-50 p-3 text-indigo-600">
          <MessageSquareQuote className="h-6 w-6" aria-hidden="true" />
        </div>
        <h3 className="mt-3 text-sm font-semibold text-slate-900">Start asking questions</h3>
        <p className="mt-1 max-w-sm text-xs text-slate-500">
          {hasAttachedDocs
            ? "Ask a question about the attached documents. Each answer is grounded in retrieved chunks and saved with verified citations."
            : "Attach at least one completed document in the Document Scope panel before asking questions."}
        </p>
      </div>
    );
  }

  return (
    <div
      role="log"
      aria-label="Conversation messages"
      className="flex-1 space-y-5 overflow-y-auto px-4 py-5 sm:px-6"
    >
      {messages.map((msg) => {
        const isUser = msg.role === "user";
        const isInsufficient = msg.status === "insufficient_evidence";
        const reason =
          typeof msg.metadata?.insufficient_evidence_reason === "string"
            ? msg.metadata.insufficient_evidence_reason
            : null;
        const rejectedCount =
          typeof msg.metadata?.rejected_citations_count === "number"
            ? msg.metadata.rejected_citations_count
            : 0;

        if (isUser) {
          return (
            <div key={msg.id} className="flex justify-end">
              <div className="max-w-[85%] rounded-2xl rounded-br-sm bg-indigo-600 px-4 py-2.5 text-sm text-white shadow-xs">
                <div className="mb-1 flex items-center justify-end gap-1.5 text-[11px] text-indigo-100">
                  <span>You</span>
                  <User className="h-3 w-3" aria-hidden="true" />
                </div>
                <p className="whitespace-pre-wrap leading-relaxed">{msg.content}</p>
                <p className="mt-1 text-right text-[10px] text-indigo-200">
                  {formatDateTime(msg.created_at)}
                </p>
              </div>
            </div>
          );
        }

        return (
          <div key={msg.id} className="flex justify-start">
            <div
              className={`w-full max-w-[92%] rounded-2xl rounded-bl-sm border p-4 shadow-xs ${
                isInsufficient
                  ? "border-amber-200 bg-amber-50/70"
                  : "border-slate-200 bg-white"
              }`}
            >
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-[11px]">
                <div className="flex items-center gap-1.5 font-semibold text-slate-700">
                  {isInsufficient ? (
                    <AlertTriangle className="h-3.5 w-3.5 text-amber-600" aria-hidden="true" />
                  ) : (
                    <Bot className="h-3.5 w-3.5 text-indigo-600" aria-hidden="true" />
                  )}
                  <span>
                    {isInsufficient ? "Insufficient Evidence" : "Assistant"}
                  </span>
                </div>
                <div className="flex items-center gap-2 text-slate-400">
                  {msg.model_name && (
                    <span className="rounded bg-slate-100 px-1.5 py-0.5 text-[10px] font-medium text-slate-600">
                      {msg.model_name}
                    </span>
                  )}
                  <span>{formatDateTime(msg.created_at)}</span>
                </div>
              </div>

              <div className="whitespace-pre-wrap text-sm leading-relaxed text-slate-800">
                {msg.content}
              </div>

              {isInsufficient && reason && (
                <p className="mt-2 rounded border border-amber-200 bg-white/80 px-2.5 py-1.5 text-xs text-amber-900">
                  <strong>Reason:</strong> {reason}
                </p>
              )}

              {rejectedCount > 0 && (
                <p className="mt-2 flex items-center gap-1 text-[11px] text-amber-800">
                  <Info className="h-3 w-3 shrink-0" aria-hidden="true" />
                  {rejectedCount} unverified citation{rejectedCount === 1 ? " was" : "s were"}{" "}
                  stripped during validation.
                </p>
              )}

              {msg.citations.length > 0 && (
                <div className="mt-3 border-t border-slate-200/80 pt-3">
                  <p className="mb-2 text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                    Verified Citations ({msg.citations.length})
                  </p>
                  <div className="space-y-2">
                    {msg.citations.map((citation) => (
                      <PersistedCitationCard key={citation.id} citation={citation} />
                    ))}
                  </div>
                </div>
              )}
            </div>
          </div>
        );
      })}

      {sending && (
        <div className="flex justify-start" role="status">
          <div className="inline-flex items-center gap-2 rounded-2xl border border-indigo-200 bg-indigo-50/70 px-4 py-3 text-xs font-medium text-indigo-900">
            <Loader2 className="h-4 w-4 animate-spin text-indigo-600" aria-hidden="true" />
            Retrieving from attached documents and generating answer...
          </div>
        </div>
      )}

      <div ref={bottomRef} />
    </div>
  );
}
