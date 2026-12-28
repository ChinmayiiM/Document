import { describe, expect, it, vi, beforeEach } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { ConversationsPage } from "../pages/ConversationsPage";
import { ToastProvider } from "../components/ToastProvider";
import { ApiClientError } from "../api/client";
import * as conversationsApi from "../api/conversations";
import * as documentsApi from "../api/documents";
import type {
  ConversationDetailResponse,
  ConversationMessageItem,
  ConversationSummaryResponse,
  DocumentSummaryResponse,
} from "../types/api";

vi.mock("../api/conversations");
vi.mock("../api/documents");

const completedDoc: DocumentSummaryResponse = {
  id: "doc-pdf-1",
  original_filename: "policy.pdf",
  file_type: "pdf",
  mime_type: "application/pdf",
  file_size_bytes: 12000,
  checksum_sha256: "abc",
  status: "completed",
  page_count: 5,
  chunk_count: 10,
  title: null,
  author: null,
  extraction_method: "pymupdf",
  indexing_status: "completed",
  embedding_model: "sentence-transformers/all-MiniLM-L6-v2",
  needs_ocr: false,
  warnings: [],
  error_message: null,
  created_at: "2026-12-20T10:00:00Z",
  updated_at: "2026-12-20T10:01:00Z",
  processed_at: "2026-12-20T10:01:00Z",
};

const processingDoc: DocumentSummaryResponse = {
  ...completedDoc,
  id: "doc-proc-1",
  original_filename: "draft.docx",
  file_type: "docx",
  status: "processing",
  chunk_count: 0,
};

const sampleSummary: ConversationSummaryResponse = {
  id: "conv-1",
  title: "Policy Q&A",
  scope_all_documents: false,
  document_count: 1,
  message_count: 2,
  last_message_at: "2026-12-28T10:05:00Z",
  created_at: "2026-12-28T10:00:00Z",
  updated_at: "2026-12-28T10:05:00Z",
};

const sampleDetail: ConversationDetailResponse = {
  ...sampleSummary,
  attached_documents: [
    {
      id: completedDoc.id,
      original_filename: completedDoc.original_filename,
      file_type: "pdf",
      status: "completed",
      page_count: 5,
      chunk_count: 10,
      created_at: completedDoc.created_at,
    },
  ],
};

const sampleMessages: ConversationMessageItem[] = [
  {
    id: "m1",
    conversation_id: "conv-1",
    role: "user",
    content: "What is the refund window?",
    sequence_number: 1,
    status: "completed",
    model_name: null,
    metadata: {},
    citations: [],
    created_at: "2026-12-28T10:04:00Z",
  },
  {
    id: "m2",
    conversation_id: "conv-1",
    role: "assistant",
    content: "The refund window is 30 days [S1].",
    sequence_number: 2,
    status: "completed",
    model_name: "gemini-3.5-flash-lite",
    metadata: {},
    citations: [
      {
        id: "c1",
        citation_index: 1,
        source_id: "S1",
        document_id: "doc-pdf-1",
        chunk_id: "chunk-1",
        document_name: "policy.pdf",
        source_page_number: 2,
        source_locator: "page:2",
        section_title: "Refunds",
        supporting_passage: "Customers may request a refund within 30 days.",
        relevance_score: 0.91,
        is_verified: true,
        created_at: "2026-12-28T10:05:00Z",
      },
    ],
    created_at: "2026-12-28T10:05:00Z",
  },
];

function renderConversations(initialPath = "/conversations") {
  return render(
    <MemoryRouter initialEntries={[initialPath]}>
      <ToastProvider>
        <Routes>
          <Route path="/conversations" element={<ConversationsPage />} />
          <Route path="/conversations/:conversationId" element={<ConversationsPage />} />
          <Route path="/documents/:documentId" element={<div>Document Detail Viewer</div>} />
        </Routes>
      </ToastProvider>
    </MemoryRouter>
  );
}

describe("ConversationsPage", () => {
  beforeEach(() => {
    vi.resetAllMocks();
    vi.mocked(documentsApi.listDocuments).mockResolvedValue({
      items: [completedDoc, processingDoc],
      total: 2,
      page: 1,
      page_size: 100,
      total_pages: 1,
    });
  });

  it("renders conversation list and creates a new conversation", async () => {
    const user = userEvent.setup();
    vi.mocked(conversationsApi.listConversations).mockResolvedValue({
      items: [sampleSummary],
      total: 1,
      page: 1,
      page_size: 20,
      total_pages: 1,
    });
    vi.mocked(conversationsApi.createConversation).mockResolvedValue({
      ...sampleDetail,
      id: "conv-new",
      title: "New Conversation",
      attached_documents: [],
      document_count: 0,
      message_count: 0,
    });
    vi.mocked(conversationsApi.getConversationDetail).mockResolvedValue({
      ...sampleDetail,
      id: "conv-new",
      title: "New Conversation",
      attached_documents: [],
      document_count: 0,
      message_count: 0,
    });
    vi.mocked(conversationsApi.listConversationMessages).mockResolvedValue({
      conversation_id: "conv-new",
      items: [],
      total: 0,
      page: 1,
      page_size: 100,
      total_pages: 0,
    });

    renderConversations();

    expect(await screen.findByText("Policy Q&A")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "New Chat" }));

    await waitFor(() => {
      expect(conversationsApi.createConversation).toHaveBeenCalledTimes(1);
    });
  });

  it("opens conversation history, renders verified citation, and navigates to source detail", async () => {
    const user = userEvent.setup();
    vi.mocked(conversationsApi.listConversations).mockResolvedValue({
      items: [sampleSummary],
      total: 1,
      page: 1,
      page_size: 20,
      total_pages: 1,
    });
    vi.mocked(conversationsApi.getConversationDetail).mockResolvedValue(sampleDetail);
    vi.mocked(conversationsApi.listConversationMessages).mockResolvedValue({
      conversation_id: "conv-1",
      items: sampleMessages,
      total: 2,
      page: 1,
      page_size: 100,
      total_pages: 1,
    });

    renderConversations("/conversations/conv-1");

    expect(await screen.findByText("What is the refund window?")).toBeInTheDocument();
    expect(screen.getByText("The refund window is 30 days [S1].")).toBeInTheDocument();
    expect(screen.getByText("Page 2 · Refunds")).toBeInTheDocument();
    expect(screen.getByText("Verified")).toBeInTheDocument();

    await user.click(screen.getByRole("link", { name: /View source/i }));
    expect(await screen.findByText("Document Detail Viewer")).toBeInTheDocument();
  });

  it("renames and deletes a conversation with confirmation modal", async () => {
    const user = userEvent.setup();
    vi.mocked(conversationsApi.listConversations).mockResolvedValue({
      items: [sampleSummary],
      total: 1,
      page: 1,
      page_size: 20,
      total_pages: 1,
    });
    vi.mocked(conversationsApi.getConversationDetail).mockResolvedValue(sampleDetail);
    vi.mocked(conversationsApi.listConversationMessages).mockResolvedValue({
      conversation_id: "conv-1",
      items: [],
      total: 0,
      page: 1,
      page_size: 100,
      total_pages: 0,
    });
    vi.mocked(conversationsApi.renameConversation).mockResolvedValue({
      ...sampleDetail,
      title: "Updated Policy Chat",
    });
    vi.mocked(conversationsApi.deleteConversation).mockResolvedValue({
      id: "conv-1",
      deleted: true,
      message: "Deleted",
    });

    renderConversations("/conversations/conv-1");

    expect(await screen.findByRole("button", { name: "Rename Policy Q&A" })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Rename Policy Q&A" }));
    const input = screen.getByLabelText("Edit conversation title");
    await user.clear(input);
    await user.type(input, "Updated Policy Chat");
    await user.click(screen.getByRole("button", { name: "Save title" }));

    await waitFor(() => {
      expect(conversationsApi.renameConversation).toHaveBeenCalledWith("conv-1", {
        title: "Updated Policy Chat",
      });
    });

    await user.click(screen.getByRole("button", { name: "Delete Policy Q&A" }));
    expect(screen.getByRole("dialog")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Delete Conversation" }));

    await waitFor(() => {
      expect(conversationsApi.deleteConversation).toHaveBeenCalledWith("conv-1");
    });
  });

  it("validates incomplete attachment, attaches completed doc, and detaches doc", async () => {
    const user = userEvent.setup();
    vi.mocked(conversationsApi.listConversations).mockResolvedValue({
      items: [{ ...sampleSummary, document_count: 0 }],
      total: 1,
      page: 1,
      page_size: 20,
      total_pages: 1,
    });
    vi.mocked(conversationsApi.getConversationDetail).mockResolvedValue({
      ...sampleDetail,
      attached_documents: [],
      document_count: 0,
    });
    vi.mocked(conversationsApi.listConversationMessages).mockResolvedValue({
      conversation_id: "conv-1",
      items: [],
      total: 0,
      page: 1,
      page_size: 100,
      total_pages: 0,
    });
    vi.mocked(conversationsApi.attachDocumentsToConversation).mockResolvedValue({
      conversation_id: "conv-1",
      documents: sampleDetail.attached_documents,
      total: 1,
    });
    vi.mocked(conversationsApi.detachDocumentFromConversation).mockResolvedValue({
      conversation_id: "conv-1",
      document_id: "doc-pdf-1",
      detached: true,
      message: "Detached",
    });

    renderConversations("/conversations/conv-1");

    const select = await screen.findByLabelText("Attach Document");
    // Attempting to attach an incomplete document is blocked client-side.
    await user.selectOptions(select, "doc-proc-1");
    await user.click(screen.getByRole("button", { name: "Attach Document" }));
    expect(await screen.findByRole("alert")).toHaveTextContent(
      /Only completed, indexed documents can be attached/i
    );
    expect(conversationsApi.attachDocumentsToConversation).not.toHaveBeenCalled();

    // Attaching a completed document succeeds.
    await user.selectOptions(select, "doc-pdf-1");
    await user.click(screen.getByRole("button", { name: "Attach Document" }));
    await waitFor(() => {
      expect(conversationsApi.attachDocumentsToConversation).toHaveBeenCalledWith("conv-1", {
        document_ids: ["doc-pdf-1"],
      });
    });

    // Detaching preserves library copy.
    await user.click(await screen.findByRole("button", { name: "Detach policy.pdf" }));
    await waitFor(() => {
      expect(conversationsApi.detachDocumentFromConversation).toHaveBeenCalledWith(
        "conv-1",
        "doc-pdf-1"
      );
    });
  });

  it("sends a message, prevents duplicate submission, and handles insufficient evidence", async () => {
    const user = userEvent.setup();
    vi.mocked(conversationsApi.listConversations).mockResolvedValue({
      items: [sampleSummary],
      total: 1,
      page: 1,
      page_size: 20,
      total_pages: 1,
    });
    vi.mocked(conversationsApi.getConversationDetail).mockResolvedValue(sampleDetail);
    vi.mocked(conversationsApi.listConversationMessages).mockResolvedValue({
      conversation_id: "conv-1",
      items: [],
      total: 0,
      page: 1,
      page_size: 100,
      total_pages: 0,
    });

    let resolveSend!: (value: Awaited<ReturnType<typeof conversationsApi.sendConversationMessage>>) => void;
    vi.mocked(conversationsApi.sendConversationMessage).mockImplementation(
      () =>
        new Promise((resolve) => {
          resolveSend = resolve;
        })
    );

    renderConversations("/conversations/conv-1");

    const input = await screen.findByLabelText("Ask a question");
    await user.type(input, "What is the CEO birthday?");
    const sendBtn = screen.getByRole("button", { name: "Send message" });
    await user.click(sendBtn);

    // Send button is disabled while in-flight to prevent duplicate submissions.
    expect(sendBtn).toBeDisabled();
    expect(conversationsApi.sendConversationMessage).toHaveBeenCalledTimes(1);

    resolveSend({
      conversation_id: "conv-1",
      user_message: {
        id: "u1",
        conversation_id: "conv-1",
        role: "user",
        content: "What is the CEO birthday?",
        sequence_number: 1,
        status: "completed",
        model_name: null,
        metadata: {},
        citations: [],
        created_at: "2026-12-28T10:10:00Z",
      },
      assistant_message: {
        id: "a1",
        conversation_id: "conv-1",
        role: "assistant",
        content: "Not enough information in the attached documents.",
        sequence_number: 2,
        status: "insufficient_evidence",
        model_name: "gemini-3.5-flash-lite",
        metadata: { insufficient_evidence_reason: "no_relevant_chunks" },
        citations: [],
        created_at: "2026-12-28T10:10:01Z",
      },
      rejected_citations: [],
      insufficient_evidence_reason: "no_relevant_chunks",
      retrieval: {
        top_k: 5,
        min_similarity: 0.2,
        retrieved_chunks_count: 0,
        context_chunks_count: 0,
        context_chars: 0,
        truncated_chunks_count: 0,
        embedding_model: "sentence-transformers/all-MiniLM-L6-v2",
      },
      provider: {
        provider: "gemini",
        model: "gemini-3.5-flash-lite",
        llm_called: false,
        prompt_tokens: null,
        completion_tokens: null,
        latency_ms: null,
      },
    });

    expect(await screen.findByText("Insufficient Evidence")).toBeInTheDocument();
    expect(screen.getByText(/no_relevant_chunks/i)).toBeInTheDocument();
  });

  it("displays sanitized error banner when sending a message fails", async () => {
    const user = userEvent.setup();
    vi.mocked(conversationsApi.listConversations).mockResolvedValue({
      items: [sampleSummary],
      total: 1,
      page: 1,
      page_size: 20,
      total_pages: 1,
    });
    vi.mocked(conversationsApi.getConversationDetail).mockResolvedValue(sampleDetail);
    vi.mocked(conversationsApi.listConversationMessages).mockResolvedValue({
      conversation_id: "conv-1",
      items: [],
      total: 0,
      page: 1,
      page_size: 100,
      total_pages: 0,
    });
    vi.mocked(conversationsApi.sendConversationMessage).mockRejectedValue(
      new ApiClientError({
        message: "Rate limit reached on the answer generation service.",
        status: 429,
        errorCode: "llm_rate_limited",
      })
    );

    renderConversations("/conversations/conv-1");

    const input = await screen.findByLabelText("Ask a question");
    await user.type(input, "Hello?");
    await user.click(screen.getByRole("button", { name: "Send message" }));

    expect(await screen.findByRole("alert")).toHaveTextContent(/Rate limit reached/i);
  });
});
