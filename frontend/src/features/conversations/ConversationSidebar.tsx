import { useState, type FormEvent } from "react";
import {
  Check,
  ChevronLeft,
  ChevronRight,
  MessageSquarePlus,
  Pencil,
  Trash2,
  X,
} from "lucide-react";
import type { ConversationSummaryResponse } from "../../types/api";
import { formatDateTime } from "../../utils/format";
import { Skeleton } from "../../components/Skeleton";

interface ConversationSidebarProps {
  conversations: ConversationSummaryResponse[];
  activeId: string | null;
  loading: boolean;
  creating: boolean;
  page: number;
  totalPages: number;
  onSelect: (conversationId: string) => void;
  onCreate: (title?: string) => void;
  onRename: (conversationId: string, newTitle: string) => Promise<void>;
  onRequestDelete: (conversation: ConversationSummaryResponse) => void;
  onPageChange: (nextPage: number) => void;
}

export function ConversationSidebar({
  conversations,
  activeId,
  loading,
  creating,
  page,
  totalPages,
  onSelect,
  onCreate,
  onRename,
  onRequestDelete,
  onPageChange,
}: ConversationSidebarProps) {
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editingTitle, setEditingTitle] = useState("");
  const [renaming, setRenaming] = useState(false);

  const startEdit = (conv: ConversationSummaryResponse) => {
    setEditingId(conv.id);
    setEditingTitle(conv.title);
  };

  const cancelEdit = () => {
    setEditingId(null);
    setEditingTitle("");
  };

  const submitEdit = async (event: FormEvent, conversationId: string) => {
    event.preventDefault();
    const trimmed = editingTitle.trim();
    if (!trimmed || renaming) return;
    setRenaming(true);
    try {
      await onRename(conversationId, trimmed);
      setEditingId(null);
      setEditingTitle("");
    } finally {
      setRenaming(false);
    }
  };

  return (
    <aside
      aria-label="Conversation history"
      className="flex h-full flex-col rounded-xl border border-slate-200 bg-white shadow-xs"
    >
      <div className="flex items-center justify-between gap-2 border-b border-slate-200 px-3.5 py-3">
        <h2 className="text-sm font-semibold text-slate-900">Conversations</h2>
        <button
          type="button"
          onClick={() => onCreate()}
          disabled={creating}
          className="inline-flex items-center gap-1 rounded-lg bg-indigo-600 px-2.5 py-1.5 text-xs font-medium text-white shadow-xs transition hover:bg-indigo-700 disabled:opacity-60"
        >
          <MessageSquarePlus className="h-3.5 w-3.5" aria-hidden="true" />
          New Chat
        </button>
      </div>

      <div className="flex-1 overflow-y-auto p-2">
        {loading ? (
          <div className="space-y-2 p-1">
            <Skeleton className="h-14 w-full" />
            <Skeleton className="h-14 w-full" />
            <Skeleton className="h-14 w-full" />
          </div>
        ) : conversations.length === 0 ? (
          <p className="px-3 py-6 text-center text-xs text-slate-500">
            No conversations yet. Start a new chat to ask grounded questions.
          </p>
        ) : (
          <ul className="space-y-1">
            {conversations.map((conv) => {
              const isActive = conv.id === activeId;
              const isEditing = editingId === conv.id;
              const lastActivity = conv.last_message_at ?? conv.updated_at;

              return (
                <li
                  key={conv.id}
                  className={`group rounded-lg border p-2.5 transition ${
                    isActive
                      ? "border-indigo-300 bg-indigo-50/70"
                      : "border-transparent hover:border-slate-200 hover:bg-slate-50"
                  }`}
                >
                  {isEditing ? (
                    <form
                      onSubmit={(e) => void submitEdit(e, conv.id)}
                      className="flex items-center gap-1.5"
                    >
                      <input
                        type="text"
                        value={editingTitle}
                        onChange={(e) => setEditingTitle(e.target.value)}
                        aria-label="Edit conversation title"
                        maxLength={255}
                        autoFocus
                        disabled={renaming}
                        className="min-w-0 flex-1 rounded border border-indigo-300 bg-white px-2 py-1 text-xs text-slate-900 focus:outline-none focus:ring-1 focus:ring-indigo-400"
                      />
                      <button
                        type="submit"
                        disabled={renaming || !editingTitle.trim()}
                        aria-label="Save title"
                        className="rounded p-1 text-emerald-700 hover:bg-emerald-100 disabled:opacity-50"
                      >
                        <Check className="h-3.5 w-3.5" aria-hidden="true" />
                      </button>
                      <button
                        type="button"
                        onClick={cancelEdit}
                        disabled={renaming}
                        aria-label="Cancel rename"
                        className="rounded p-1 text-slate-500 hover:bg-slate-200"
                      >
                        <X className="h-3.5 w-3.5" aria-hidden="true" />
                      </button>
                    </form>
                  ) : (
                    <div className="flex items-start justify-between gap-2">
                      <button
                        type="button"
                        onClick={() => onSelect(conv.id)}
                        className="min-w-0 flex-1 text-left"
                      >
                        <p
                          className={`truncate text-xs font-semibold ${
                            isActive ? "text-indigo-900" : "text-slate-900"
                          }`}
                          title={conv.title}
                        >
                          {conv.title}
                        </p>
                        <p className="mt-1 text-[11px] text-slate-500">
                          {conv.message_count} msg{conv.message_count === 1 ? "" : "s"} ·{" "}
                          {conv.document_count} doc{conv.document_count === 1 ? "" : "s"}
                        </p>
                        <p className="mt-0.5 truncate text-[10px] text-slate-400">
                          {formatDateTime(lastActivity)}
                        </p>
                      </button>

                      <div className="flex shrink-0 items-center gap-0.5 opacity-80 sm:opacity-0 sm:group-hover:opacity-100 sm:focus-within:opacity-100">
                        <button
                          type="button"
                          onClick={() => startEdit(conv)}
                          aria-label={`Rename ${conv.title}`}
                          className="rounded p-1 text-slate-500 hover:bg-slate-200 hover:text-slate-800"
                        >
                          <Pencil className="h-3 w-3" aria-hidden="true" />
                        </button>
                        <button
                          type="button"
                          onClick={() => onRequestDelete(conv)}
                          aria-label={`Delete ${conv.title}`}
                          className="rounded p-1 text-rose-500 hover:bg-rose-100 hover:text-rose-700"
                        >
                          <Trash2 className="h-3 w-3" aria-hidden="true" />
                        </button>
                      </div>
                    </div>
                  )}
                </li>
              );
            })}
          </ul>
        )}
      </div>

      {totalPages > 1 && (
        <div className="flex items-center justify-between border-t border-slate-200 px-3 py-2 text-[11px] text-slate-600">
          <span>
            Page {page} of {totalPages}
          </span>
          <div className="inline-flex items-center gap-1">
            <button
              type="button"
              onClick={() => onPageChange(page - 1)}
              disabled={page <= 1}
              aria-label="Previous conversations page"
              className="rounded border border-slate-200 p-1 hover:bg-slate-100 disabled:opacity-40"
            >
              <ChevronLeft className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
            <button
              type="button"
              onClick={() => onPageChange(page + 1)}
              disabled={page >= totalPages}
              aria-label="Next conversations page"
              className="rounded border border-slate-200 p-1 hover:bg-slate-100 disabled:opacity-40"
            >
              <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          </div>
        </div>
      )}
    </aside>
  );
}
