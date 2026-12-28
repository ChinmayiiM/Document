import { describe, expect, it, vi, beforeEach } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { AskQuestionsPage } from "../pages/AskQuestionsPage";
import { ApiClientError } from "../api/client";
import * as documentsApi from "../api/documents";
import * as answersApi from "../api/answers";
import type { AnswerResponse, DocumentSummaryResponse } from "../types/api";

vi.mock("../api/documents");
vi.mock("../api/answers");

const completedDocs: DocumentSummaryResponse[] = [
  {
    id: "doc-pdf-1",
    original_filename: "handbook.pdf",
    file_type: "pdf",
    mime_type: "application/pdf",
    file_size_bytes: 50000,
    checksum_sha256: "h1",
    status: "completed",
    page_count: 10,
    chunk_count: 15,
    title: null,
    author: null,
    extraction_method: "pymupdf",
    indexing_status: "completed",
    embedding_model: "sentence-transformers/all-MiniLM-L6-v2",
    needs_ocr: false,
    warnings: [],
    error_message: null,
    created_at: "2026-12-20T10:00:00Z",
    updated_at: "2026-12-20T10:00:05Z",
    processed_at: "2026-12-20T10:00:05Z",
  },
  {
    id: "doc-txt-1",
    original_filename: "runbook.txt",
    file_type: "txt",
    mime_type: "text/plain",
    file_size_bytes: 4000,
    checksum_sha256: "h2",
    status: "completed",
    page_count: 1,
    chunk_count: 3,
    title: null,
    author: null,
    extraction_method: "plain_text",
    indexing_status: "completed",
    embedding_model: "sentence-transformers/all-MiniLM-L6-v2",
    needs_ocr: false,
    warnings: [],
    error_message: null,
    created_at: "2026-12-20T10:00:00Z",
    updated_at: "2026-12-20T10:00:05Z",
    processed_at: "2026-12-20T10:00:05Z",
  },
];

describe("AskQuestionsPage", () => {
  beforeEach(() => {
    vi.resetAllMocks();
    vi.mocked(documentsApi.listDocuments).mockResolvedValue({
      items: completedDocs,
      total: 2,
      page: 1,
      page_size: 100,
      total_pages: 1,
    });
  });

  it("submits a question with selected documents and renders verified citations", async () => {
    const user = userEvent.setup();
    const mockAnswer: AnswerResponse = {
      question: "What is the escalation SLA?",
      answer: "Critical incidents must be escalated within 15 minutes [S1].",
      status: "answered",
      citations: [
        {
          source_id: "S1",
          chunk_id: "chunk-1",
          document_id: "doc-pdf-1",
          filename: "handbook.pdf",
          chunk_index: 2,
          source_page_number: 4,
          source_locator: "page:4",
          section_title: "Incident Response",
          char_start: 100,
          char_end: 250,
          similarity: 0.87,
          excerpt: "Critical incidents must be escalated within 15 minutes.",
        },
        {
          source_id: "S2",
          chunk_id: "chunk-2",
          document_id: "doc-txt-1",
          filename: "runbook.txt",
          chunk_index: 0,
          source_page_number: null,
          source_locator: "lines:12-24",
          section_title: null,
          char_start: 20,
          char_end: 140,
          similarity: 0.79,
          excerpt: "Notify on-call engineer immediately.",
        },
      ],
      rejected_citations: [],
      insufficient_evidence_reason: null,
      retrieval: {
        top_k: 5,
        min_similarity: 0.25,
        retrieved_chunks_count: 2,
        context_chunks_count: 2,
        context_chars: 400,
        truncated_chunks_count: 0,
        embedding_model: "sentence-transformers/all-MiniLM-L6-v2",
      },
      provider: {
        provider: "gemini",
        model: "gemini-3.5-flash-lite",
        llm_called: true,
        prompt_tokens: 180,
        completion_tokens: 24,
        latency_ms: 420,
      },
    };

    vi.mocked(answersApi.generateAnswer).mockResolvedValue(mockAnswer);

    render(
      <MemoryRouter>
        <AskQuestionsPage />
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByText("handbook.pdf")).toBeInTheDocument();
    });

    await user.click(screen.getByText("handbook.pdf"));
    await user.type(screen.getByLabelText("Your Question"), "What is the escalation SLA?");
    await user.click(screen.getByRole("button", { name: "Ask Question" }));

    await waitFor(() => {
      expect(screen.getByText("Grounded Answer")).toBeInTheDocument();
    });

    expect(answersApi.generateAnswer).toHaveBeenCalledWith({
      question: "What is the escalation SLA?",
      document_ids: ["doc-pdf-1"],
    });
    expect(screen.getByText("[S1]")).toBeInTheDocument();
    expect(screen.getByText("Page 4 · Incident Response")).toBeInTheDocument();
    expect(screen.getByText("lines:12-24")).toBeInTheDocument();
    expect(screen.getByText(/does not independently guarantee semantic entailment/i)).toBeInTheDocument();
  });

  it("renders insufficient evidence state cleanly", async () => {
    const user = userEvent.setup();
    vi.mocked(answersApi.generateAnswer).mockResolvedValue({
      question: "What is the CEO's favorite color?",
      answer: "I do not have enough information in the provided documents to answer this question.",
      status: "insufficient_evidence",
      citations: [],
      rejected_citations: [],
      insufficient_evidence_reason: "no_relevant_chunks",
      retrieval: {
        top_k: 5,
        min_similarity: 0.25,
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

    render(
      <MemoryRouter>
        <AskQuestionsPage />
      </MemoryRouter>
    );

    await screen.findByText("handbook.pdf");
    await user.type(screen.getByLabelText("Your Question"), "What is the CEO's favorite color?");
    await user.click(screen.getByRole("button", { name: "Ask Question" }));

    await waitFor(() => {
      expect(screen.getByText("Insufficient Evidence")).toBeInTheDocument();
    });
    expect(screen.getByText(/no_relevant_chunks/i)).toBeInTheDocument();
  });

  it("shows a sanitized error banner on 429 rate-limit failure", async () => {
    const user = userEvent.setup();
    vi.mocked(answersApi.generateAnswer).mockRejectedValue(
      new ApiClientError({
        message: "Rate limit reached on the answer generation service. Please wait a moment and try again.",
        status: 429,
        errorCode: "llm_rate_limited",
      })
    );

    render(
      <MemoryRouter>
        <AskQuestionsPage />
      </MemoryRouter>
    );

    await screen.findByText("handbook.pdf");
    await user.type(screen.getByLabelText("Your Question"), "Summarize section 1");
    await user.click(screen.getByRole("button", { name: "Ask Question" }));

    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(/Rate limit reached/i);
    });
  });
});
