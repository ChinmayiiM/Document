import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type FormEvent,
  type KeyboardEvent,
} from "react";
import { useNavigate, useParams } from "react-router-dom";
import {
  Loader2,
  MessageSquare,
  MessageSquarePlus,
  Paperclip,
  Send,
} from "lucide-react";
import {
  attachDocumentsToConversation,
  createConversation,
  deleteConversation,
  detachDocumentFromConversation,
  getConversationDetail,
  listConversationMessages,
  listConversations,
  renameConversation,
  sendConversationMessage,
} from "../api/conversations";
import { listDocuments } from "../api/documents";
import { normalizeApiError } from "../api/client";
import type {
  ConversationDetailResponse,
  ConversationMessageItem,
  ConversationSummaryResponse,
  DocumentSummaryResponse,
} from "../types/api";
import { ConversationSidebar } from "../features/conversations/ConversationSidebar";
import { AttachedDocumentsPanel } from "../features/conversations/AttachedDocumentsPanel";
import { ChatMessageList } from "../features/conversations/ChatMessageList";
import { ConfirmModal } from "../components/ConfirmModal";
import { ErrorBanner } from "../components/ErrorBanner";
import { useToast } from "../components/toastContext";

const CONVERSATIONS_PAGE_SIZE = 20;
const MESSAGES_PAGE_SIZE = 100;

export function ConversationsPage() {
  const { conversationId: routeConvId } = useParams<{ conversationId?: string }>();
  const navigate = useNavigate();
  const { addToast } = useToast();

  // Sidebar list state
  const [conversations, setConversations] = useState<ConversationSummaryResponse[]>([]);
  const [listPage, setListPage] = useState(1);
  const [listTotalPages, setListTotalPages] = useState(1);
  const [loadingList, setLoadingList] = useState(true);
  const [listError, setListError] = useState<string | null>(null);
  const [creating, setCreating] = useState(false);

  // Active conversation state
  const [activeDetail, setActiveDetail] = useState<ConversationDetailResponse | null>(null);
  const [messages, setMessages] = useState<ConversationMessageItem[]>([]);
  const [loadingChat, setLoadingChat] = useState(false);
  const [chatError, setChatError] = useState<string | null>(null);

  // Document library (for attaching completed docs)
  const [allDocuments, setAllDocuments] = useState<DocumentSummaryResponse[]>([]);
  const [loadingAllDocs, setLoadingAllDocs] = useState(true);
  const [mutatingDocs, setMutatingDocs] = useState(false);

  // Composer state
  const [question, setQuestion] = useState("");
  const [sending, setSending] = useState(false);
  const sendingRef = useRef(false);

  // Delete modal
  const [deleteTarget, setDeleteTarget] = useState<ConversationSummaryResponse | null>(null);
  const [deleting, setDeleting] = useState(false);

  // Mobile toggle for Document Scope panel
  const [mobileDocsOpen, setMobileDocsOpen] = useState(false);

  const loadConversations = useCallback(async (page: number) => {
    setLoadingList(true);
    setListError(null);
    try {
      const res = await listConversations({ page, page_size: CONVERSATIONS_PAGE_SIZE });
      setConversations(res.items);
      setListPage(res.page);
      setListTotalPages(Math.max(1, res.total_pages));
    } catch (err) {
      setListError(normalizeApiError(err).message);
    } finally {
      setLoadingList(false);
    }
  }, []);

  const loadAllDocuments = useCallback(async () => {
    setLoadingAllDocs(true);
    try {
      const res = await listDocuments({ page: 1, page_size: 100 });
      setAllDocuments(res.items);
    } catch {
      // Non-fatal; panel still displays attached documents.
    } finally {
      setLoadingAllDocs(false);
    }
  }, []);

  const loadActiveConversation = useCallback(async (id: string) => {
    setLoadingChat(true);
    setChatError(null);
    try {
      const [detailRes, msgRes] = await Promise.all([
        getConversationDetail(id),
        listConversationMessages(id, { page: 1, page_size: MESSAGES_PAGE_SIZE }),
      ]);
      setActiveDetail(detailRes);
      setMessages(msgRes.items);
    } catch (err) {
      setActiveDetail(null);
      setMessages([]);
      setChatError(normalizeApiError(err).message);
    } finally {
      setLoadingChat(false);
    }
  }, []);

  useEffect(() => {
    void loadConversations(listPage);
  }, [loadConversations, listPage]);

  useEffect(() => {
    void loadAllDocuments();
  }, [loadAllDocuments]);

  useEffect(() => {
    if (routeConvId) {
      void loadActiveConversation(routeConvId);
    } else {
      setActiveDetail(null);
      setMessages([]);
      setChatError(null);
    }
  }, [routeConvId, loadActiveConversation]);

  const handleSelectConversation = (id: string) => {
    if (id === routeConvId) return;
    navigate(`/conversations/${encodeURIComponent(id)}`);
  };

  const handleCreateConversation = async (title?: string) => {
    if (creating) return;
    setCreating(true);
    setChatError(null);
    try {
      const created = await createConversation({ title: title ?? "New Conversation" });
      addToast({
        variant: "success",
        title: "Conversation created",
        description: `Created "${created.title}".`,
      });
      await loadConversations(1);
      setListPage(1);
      navigate(`/conversations/${encodeURIComponent(created.id)}`);
    } catch (err) {
      addToast({
        variant: "error",
        title: "Failed to create conversation",
        description: normalizeApiError(err).message,
      });
    } finally {
      setCreating(false);
    }
  };

  const handleRenameConversation = async (id: string, newTitle: string) => {
    try {
      const updated = await renameConversation(id, { title: newTitle });
      if (activeDetail?.id === id) {
        setActiveDetail(updated);
      }
      await loadConversations(listPage);
      addToast({
        variant: "success",
        title: "Conversation renamed",
        description: `Renamed to "${updated.title}".`,
      });
    } catch (err) {
      addToast({
        variant: "error",
        title: "Rename failed",
        description: normalizeApiError(err).message,
      });
      throw err;
    }
  };

  const handleConfirmDelete = async () => {
    if (!deleteTarget) return;
    setDeleting(true);
    try {
      await deleteConversation(deleteTarget.id);
      addToast({
        variant: "success",
        title: "Conversation deleted",
        description: `"${deleteTarget.title}" was deleted. Original documents were preserved.`,
      });
      const deletedId = deleteTarget.id;
      setDeleteTarget(null);
      const nextPage = conversations.length === 1 && listPage > 1 ? listPage - 1 : listPage;
      setListPage(nextPage);
      await loadConversations(nextPage);
      if (routeConvId === deletedId) {
        navigate("/conversations");
      }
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

  const handleAttachDocument = async (documentId: string) => {
    if (!activeDetail) return;
    setMutatingDocs(true);
    setChatError(null);
    try {
      const res = await attachDocumentsToConversation(activeDetail.id, {
        document_ids: [documentId],
      });
      setActiveDetail((prev) =>
        prev
          ? {
              ...prev,
              attached_documents: res.documents,
              document_count: res.total,
            }
          : prev
      );
      await loadConversations(listPage);
      addToast({
        variant: "success",
        title: "Document attached",
        description: "Document added to conversation scope.",
      });
    } catch (err) {
      const message = normalizeApiError(err).message;
      setChatError(message);
      addToast({
        variant: "error",
        title: "Could not attach document",
        description: message,
      });
    } finally {
      setMutatingDocs(false);
    }
  };

  const handleDetachDocument = async (documentId: string) => {
    if (!activeDetail) return;
    setMutatingDocs(true);
    setChatError(null);
    try {
      await detachDocumentFromConversation(activeDetail.id, documentId);
      setActiveDetail((prev) => {
        if (!prev) return prev;
        const remaining = prev.attached_documents.filter((d) => d.id !== documentId);
        return {
          ...prev,
          attached_documents: remaining,
          document_count: remaining.length,
        };
      });
      await loadConversations(listPage);
      addToast({
        variant: "info",
        title: "Document detached",
        description: "Original document remains safely in your library.",
      });
    } catch (err) {
      const message = normalizeApiError(err).message;
      setChatError(message);
      addToast({
        variant: "error",
        title: "Could not detach document",
        description: message,
      });
    } finally {
      setMutatingDocs(false);
    }
  };

  const submitQuestion = async () => {
    if (!activeDetail || sendingRef.current) return;
    const trimmed = question.trim();
    if (!trimmed) return;

    sendingRef.current = true;
    setSending(true);
    setChatError(null);
    try {
      const res = await sendConversationMessage(activeDetail.id, {
        question: trimmed,
      });
      setMessages((prev) => [...prev, res.user_message, res.assistant_message]);
      setQuestion("");
      setActiveDetail((prev) =>
        prev
          ? {
              ...prev,
              message_count: prev.message_count + 2,
              last_message_at: res.assistant_message.created_at,
            }
          : prev
      );
      await loadConversations(listPage);
    } catch (err) {
      setChatError(normalizeApiError(err).message);
    } finally {
      sendingRef.current = false;
      setSending(false);
    }
  };

  const handleFormSubmit = (event: FormEvent) => {
    event.preventDefault();
    void submitQuestion();
  };

  const handleComposerKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      void submitQuestion();
    }
  };

  return (
    <div className="space-y-4">
      <header className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">Conversations</h1>
          <p className="mt-0.5 text-sm text-slate-600">
            Persistent multi-turn Document Q&amp;A with verified source citations.
          </p>
        </div>

        {activeDetail && (
          <button
            type="button"
            onClick={() => setMobileDocsOpen((open) => !open)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 xl:hidden"
          >
            <Paperclip className="h-3.5 w-3.5 text-indigo-600" aria-hidden="true" />
            Documents ({activeDetail.attached_documents.length})
          </button>
        )}
      </header>

      {listError && (
        <ErrorBanner
          title="Could not load conversations"
          message={listError}
          onRetry={() => void loadConversations(listPage)}
        />
      )}

      <div className="grid gap-4 lg:grid-cols-[260px_1fr] xl:grid-cols-[260px_1fr_270px]">
        {/* Left: Conversation history sidebar */}
        <div className="max-h-[420px] lg:h-[calc(100vh-11rem)] lg:max-h-none">
          <ConversationSidebar
            conversations={conversations}
            activeId={routeConvId ?? null}
            loading={loadingList}
            creating={creating}
            page={listPage}
            totalPages={listTotalPages}
            onSelect={handleSelectConversation}
            onCreate={(title) => void handleCreateConversation(title)}
            onRename={handleRenameConversation}
            onRequestDelete={(conv) => setDeleteTarget(conv)}
            onPageChange={setListPage}
          />
        </div>

        {/* Center: Main chat thread + composer */}
        <section
          aria-label="Conversation workspace"
          className="flex min-h-[520px] flex-col overflow-hidden rounded-xl border border-slate-200 bg-slate-50/50 shadow-xs lg:h-[calc(100vh-11rem)]"
        >
          {!routeConvId ? (
            <div className="flex flex-1 flex-col items-center justify-center px-6 py-12 text-center">
              <div className="rounded-full bg-indigo-50 p-4 text-indigo-600">
                <MessageSquare className="h-8 w-8" aria-hidden="true" />
              </div>
              <h2 className="mt-4 text-base font-semibold text-slate-900">
                Select or start a conversation
              </h2>
              <p className="mt-1.5 max-w-md text-sm text-slate-600">
                Keep follow-up questions, attached documents, and verified citations organized in
                persistent threads.
              </p>
              <button
                type="button"
                onClick={() => void handleCreateConversation()}
                disabled={creating}
                className="mt-5 inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white shadow-xs hover:bg-indigo-700 disabled:opacity-60"
              >
                <MessageSquarePlus className="h-4 w-4" aria-hidden="true" />
                {creating ? "Creating..." : "Start New Conversation"}
              </button>
            </div>
          ) : (
            <>
              {/* Active conversation header */}
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 bg-white px-4 py-3">
                <div className="min-w-0">
                  <h2 className="truncate text-sm font-semibold text-slate-900">
                    {activeDetail?.title ?? "Loading conversation..."}
                  </h2>
                  {activeDetail && (
                    <p className="text-[11px] text-slate-500">
                      Scoped to {activeDetail.attached_documents.length} document
                      {activeDetail.attached_documents.length === 1 ? "" : "s"} ·{" "}
                      {activeDetail.message_count} message
                      {activeDetail.message_count === 1 ? "" : "s"}
                    </p>
                  )}
                </div>
              </div>

              {chatError && (
                <div className="p-3 pb-0">
                  <ErrorBanner title="Conversation error" message={chatError} />
                </div>
              )}

              {/* Mobile collapsible Document Scope panel */}
              {mobileDocsOpen && activeDetail && (
                <div className="border-b border-slate-200 bg-white p-3 xl:hidden">
                  <AttachedDocumentsPanel
                    attachedDocuments={activeDetail.attached_documents}
                    allDocuments={allDocuments}
                    loadingAllDocs={loadingAllDocs}
                    mutating={mutatingDocs}
                    onAttach={handleAttachDocument}
                    onDetach={handleDetachDocument}
                  />
                </div>
              )}

              {/* Chronological message history */}
              <ChatMessageList
                messages={messages}
                loading={loadingChat}
                sending={sending}
                hasAttachedDocs={Boolean(activeDetail && activeDetail.attached_documents.length > 0)}
              />

              {/* Question composer */}
              <form
                onSubmit={handleFormSubmit}
                className="border-t border-slate-200 bg-white p-3 sm:p-4"
              >
                <div className="flex items-end gap-2">
                  <div className="min-w-0 flex-1">
                    <label htmlFor="conversation-question-input" className="sr-only">
                      Ask a question
                    </label>
                    <textarea
                      id="conversation-question-input"
                      rows={2}
                      value={question}
                      onChange={(e) => setQuestion(e.target.value)}
                      onKeyDown={handleComposerKeyDown}
                      disabled={sending || loadingChat || !activeDetail}
                      placeholder={
                        activeDetail && activeDetail.attached_documents.length === 0
                          ? "Attach a document first, or ask to see scope notice..."
                          : "Ask a question (Enter to send, Shift+Enter for new line)..."
                      }
                      className="w-full resize-none rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-200 disabled:bg-slate-50"
                    />
                  </div>
                  <button
                    type="submit"
                    disabled={sending || loadingChat || !activeDetail || question.trim().length === 0}
                    aria-label="Send message"
                    className="inline-flex h-10 shrink-0 items-center justify-center gap-1.5 rounded-lg bg-indigo-600 px-4 text-sm font-medium text-white shadow-xs transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-60"
                  >
                    {sending ? (
                      <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                    ) : (
                      <Send className="h-4 w-4" aria-hidden="true" />
                    )}
                    <span className="hidden sm:inline">{sending ? "Sending" : "Send"}</span>
                  </button>
                </div>
              </form>
            </>
          )}
        </section>

        {/* Right: Desktop attached documents panel */}
        <div className="hidden xl:block">
          {activeDetail ? (
            <AttachedDocumentsPanel
              attachedDocuments={activeDetail.attached_documents}
              allDocuments={allDocuments}
              loadingAllDocs={loadingAllDocs}
              mutating={mutatingDocs}
              onAttach={handleAttachDocument}
              onDetach={handleDetachDocument}
            />
          ) : (
            <aside className="rounded-xl border border-dashed border-slate-300 bg-white p-4 text-center text-xs text-slate-500">
              Select a conversation to view and manage its attached documents.
            </aside>
          )}
        </div>
      </div>

      <ConfirmModal
        open={Boolean(deleteTarget)}
        title="Delete conversation?"
        description={
          deleteTarget
            ? `Permanently delete "${deleteTarget.title}" and its message history? Original documents and embeddings will be preserved.`
            : ""
        }
        confirmLabel="Delete Conversation"
        destructive
        loading={deleting}
        onConfirm={() => void handleConfirmDelete()}
        onCancel={() => setDeleteTarget(null)}
      />
    </div>
  );
}
