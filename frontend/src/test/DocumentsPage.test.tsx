import { describe, expect, it, vi, beforeEach } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { DocumentsPage } from "../pages/DocumentsPage";
import { ToastProvider } from "../components/ToastProvider";
import { ApiClientError } from "../api/client";
import * as documentsApi from "../api/documents";
import type { DocumentSummaryResponse, DocumentUploadResponse } from "../types/api";

vi.mock("../api/documents");

const processingDoc: DocumentSummaryResponse = {
  id: "doc-proc",
  original_filename: "architecture.docx",
  file_type: "docx",
  mime_type: "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
  file_size_bytes: 12000,
  checksum_sha256: "def456",
  status: "processing",
  page_count: null,
  chunk_count: 0,
  title: null,
  author: null,
  extraction_method: null,
  indexing_status: "processing",
  embedding_model: null,
  needs_ocr: false,
  warnings: [],
  error_message: null,
  created_at: "2026-12-21T09:00:00Z",
  updated_at: "2026-12-21T09:00:00Z",
  processed_at: null,
};

function renderPage() {
  return render(
    <MemoryRouter>
      <ToastProvider>
        <DocumentsPage />
      </ToastProvider>
    </MemoryRouter>
  );
}

describe("DocumentsPage", () => {
  beforeEach(() => {
    vi.resetAllMocks();
  });

  it("renders empty state when no documents exist", async () => {
    vi.mocked(documentsApi.listDocuments).mockResolvedValue({
      items: [],
      total: 0,
      page: 1,
      page_size: 20,
      total_pages: 0,
    });

    renderPage();

    await waitFor(() => {
      expect(screen.getByText("Your document library is empty")).toBeInTheDocument();
    });
  });

  it("validates unsupported file types before calling the upload API", async () => {
    vi.mocked(documentsApi.listDocuments).mockResolvedValue({
      items: [],
      total: 0,
      page: 1,
      page_size: 20,
      total_pages: 0,
    });

    renderPage();

    const input = document.getElementById("document-upload-input") as HTMLInputElement;
    const badFile = new File(["hello"], "notes.exe", { type: "application/octet-stream" });
    fireEvent.change(input, { target: { files: [badFile] } });

    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(/Unsupported file type/i);
    });
    expect(documentsApi.uploadDocument).not.toHaveBeenCalled();
  });

  it("uploads a valid file and refreshes the document list after backend confirms", async () => {
    const uploadResponse: DocumentUploadResponse = {
      id: "doc-new",
      original_filename: "manual.pdf",
      file_type: "pdf",
      mime_type: "application/pdf",
      file_size_bytes: 1024,
      checksum_sha256: "xyz",
      status: "completed",
      page_count: 3,
      chunk_count: 6,
      extraction_method: "pymupdf",
      indexing_status: "completed",
      embedding_model: "sentence-transformers/all-MiniLM-L6-v2",
      needs_ocr: false,
      warnings: [],
      error_message: null,
      created_at: "2026-12-22T10:00:00Z",
      processed_at: "2026-12-22T10:00:02Z",
    };

    vi.mocked(documentsApi.listDocuments).mockResolvedValue({
      items: [],
      total: 0,
      page: 1,
      page_size: 20,
      total_pages: 0,
    });
    vi.mocked(documentsApi.uploadDocument).mockResolvedValue(uploadResponse);

    renderPage();

    const input = document.getElementById("document-upload-input") as HTMLInputElement;
    const validFile = new File(["%PDF-1.4"], "manual.pdf", { type: "application/pdf" });
    fireEvent.change(input, { target: { files: [validFile] } });

    await waitFor(() => {
      expect(documentsApi.uploadDocument).toHaveBeenCalledTimes(1);
    });
    expect(screen.getByText(/Indexed 6 chunks/i)).toBeInTheDocument();
  });

  it("handles processing status refresh and document deletion with confirmation modal", async () => {
    const user = userEvent.setup();

    vi.mocked(documentsApi.listDocuments).mockResolvedValue({
      items: [processingDoc],
      total: 1,
      page: 1,
      page_size: 20,
      total_pages: 1,
    });

    vi.mocked(documentsApi.getDocumentStatus).mockResolvedValue({
      id: "doc-proc",
      status: "completed",
      page_count: 2,
      chunk_count: 8,
      extraction_method: "python-docx",
      indexing_status: "completed",
      embedding_model: "sentence-transformers/all-MiniLM-L6-v2",
      needs_ocr: false,
      warnings: [],
      error_message: null,
      created_at: processingDoc.created_at,
      updated_at: "2026-12-21T09:01:00Z",
      processed_at: "2026-12-21T09:01:00Z",
    });

    vi.mocked(documentsApi.deleteDocument).mockResolvedValue({
      id: "doc-proc",
      deleted: true,
      message: "Deleted",
    });

    renderPage();

    await waitFor(() => {
      expect(screen.getByText("architecture.docx")).toBeInTheDocument();
    });

    // Refresh processing status
    await user.click(screen.getByRole("button", { name: /Refresh status for architecture.docx/i }));
    await waitFor(() => {
      expect(documentsApi.getDocumentStatus).toHaveBeenCalledWith("doc-proc");
    });
    expect(screen.getByText("8 chunks")).toBeInTheDocument();

    // Open delete confirmation modal
    await user.click(screen.getByRole("button", { name: /Delete architecture.docx/i }));
    expect(screen.getByRole("dialog")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Delete Document" }));
    await waitFor(() => {
      expect(documentsApi.deleteDocument).toHaveBeenCalledWith("doc-proc");
    });
  });

  it("shows API error message when upload fails on the backend", async () => {
    vi.mocked(documentsApi.listDocuments).mockResolvedValue({
      items: [],
      total: 0,
      page: 1,
      page_size: 20,
      total_pages: 0,
    });
    vi.mocked(documentsApi.uploadDocument).mockRejectedValue(
      new ApiClientError({
        message: "The uploaded file exceeds the maximum allowed size (25 MB).",
        status: 413,
        errorCode: "file_too_large",
      })
    );

    renderPage();

    const input = document.getElementById("document-upload-input") as HTMLInputElement;
    const file = new File(["content"], "report.txt", { type: "text/plain" });
    fireEvent.change(input, { target: { files: [file] } });

    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(/exceeds the maximum allowed size/i);
    });
  });
});
