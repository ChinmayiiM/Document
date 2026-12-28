import { describe, expect, it, vi, beforeEach } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { DocumentDetailPage } from "../pages/DocumentDetailPage";
import { ToastProvider } from "../components/ToastProvider";
import * as documentsApi from "../api/documents";

vi.mock("../api/documents");

describe("DocumentDetailPage", () => {
  beforeEach(() => {
    vi.resetAllMocks();
  });

  it("renders DOCX source_locator without inventing page numbers and highlights cited unit", async () => {
    vi.mocked(documentsApi.getDocumentDetail).mockResolvedValue({
      id: "doc-docx-1",
      original_filename: "policy.docx",
      file_type: "docx",
      mime_type: "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
      file_size_bytes: 18500,
      checksum_sha256: "hash-1",
      status: "completed",
      page_count: 2,
      chunk_count: 4,
      title: "Policy",
      author: null,
      extraction_method: "python-docx",
      indexing_status: "completed",
      embedding_model: "sentence-transformers/all-MiniLM-L6-v2",
      needs_ocr: false,
      warnings: ["Skipped 1 embedded image"],
      error_message: null,
      created_at: "2026-12-20T10:00:00Z",
      updated_at: "2026-12-20T10:00:05Z",
      processed_at: "2026-12-20T10:00:05Z",
      metadata: {},
      pages: [
        {
          id: "u1",
          page_number: 1,
          source_page_number: null,
          source_locator: "section:1:paragraphs:0-2",
          section_title: "Overview",
          raw_text: "Overview paragraph text.",
          cleaned_text: "Overview paragraph text.",
          char_count: 24,
          extraction_method: "python-docx",
          needs_ocr: false,
          extraction_warnings: [],
          metadata: {},
          created_at: "2026-12-20T10:00:02Z",
        },
        {
          id: "u2",
          page_number: 2,
          source_page_number: null,
          source_locator: "section:2:paragraphs:3-5",
          section_title: "Retention Policy",
          raw_text: "Data is retained for 30 days.",
          cleaned_text: "Data is retained for 30 days.",
          char_count: 29,
          extraction_method: "python-docx",
          needs_ocr: false,
          extraction_warnings: [],
          metadata: {},
          created_at: "2026-12-20T10:00:03Z",
        },
      ],
    });

    render(
      <MemoryRouter initialEntries={["/documents/doc-docx-1?locator=section:2:paragraphs:3-5"]}>
        <ToastProvider>
          <Routes>
            <Route path="/documents/:documentId" element={<DocumentDetailPage />} />
          </Routes>
        </ToastProvider>
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "policy.docx" })).toBeInTheDocument();
    });

    expect(screen.getByText("Retention Policy (section:2:paragraphs:3-5)")).toBeInTheDocument();
    expect(screen.getByText("Cited Source")).toBeInTheDocument();
    expect(screen.getByText("Skipped 1 embedded image")).toBeInTheDocument();
    expect(screen.queryByText(/Page 2/i)).not.toBeInTheDocument();
  });
});
