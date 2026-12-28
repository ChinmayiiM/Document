import { describe, expect, it, vi, beforeEach } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { DashboardPage } from "../pages/DashboardPage";
import { ApiClientError } from "../api/client";
import * as documentsApi from "../api/documents";
import * as healthApi from "../api/health";
import type { DocumentSummaryResponse } from "../types/api";

vi.mock("../api/documents");
vi.mock("../api/health");

const sampleDoc: DocumentSummaryResponse = {
  id: "doc-1",
  original_filename: "quarterly-report.pdf",
  file_type: "pdf",
  mime_type: "application/pdf",
  file_size_bytes: 204800,
  checksum_sha256: "abc123",
  status: "completed",
  page_count: 12,
  chunk_count: 24,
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

describe("DashboardPage", () => {
  beforeEach(() => {
    vi.resetAllMocks();
  });

  it("renders real backend-derived document metrics and readiness", async () => {
    vi.mocked(documentsApi.listDocuments).mockImplementation(async (params) => {
      if (!params?.status) {
        return { items: [sampleDoc], total: 5, page: 1, page_size: 5, total_pages: 1 };
      }
      if (params.status === "completed") {
        return { items: [], total: 3, page: 1, page_size: 1, total_pages: 3 };
      }
      if (params.status === "processing") {
        return { items: [], total: 1, page: 1, page_size: 1, total_pages: 1 };
      }
      if (params.status === "uploaded") {
        return { items: [], total: 0, page: 1, page_size: 1, total_pages: 0 };
      }
      return { items: [], total: 1, page: 1, page_size: 1, total_pages: 1 };
    });

    vi.mocked(healthApi.fetchReadiness).mockResolvedValue({
      status: "ready",
      checks: {
        database_connected: true,
        pgvector_installed: true,
        pgvector_version: "0.7.4",
        schema_ready: true,
        missing_tables: [],
        embedding_dimension_match: true,
        expected_embedding_dimension: 384,
        actual_embedding_dimension: 384,
        storage_writable: true,
      },
    });

    render(
      <MemoryRouter>
        <DashboardPage />
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByText("quarterly-report.pdf")).toBeInTheDocument();
    });

    expect(screen.getByText("5")).toBeInTheDocument();
    expect(screen.getByText("3")).toBeInTheDocument();
    expect(screen.getByText("0.7.4")).toBeInTheDocument();
    expect(screen.getByText("384 / 384")).toBeInTheDocument();
  });

  it("displays an error banner when the documents API fails", async () => {
    vi.mocked(documentsApi.listDocuments).mockRejectedValue(
      new ApiClientError({
        message: "Unable to reach the backend server.",
        status: null,
        errorCode: "network_error",
        isNetworkError: true,
      })
    );
    vi.mocked(healthApi.fetchReadiness).mockRejectedValue(new Error("offline"));

    render(
      <MemoryRouter>
        <DashboardPage />
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent("Unable to reach the backend server.");
    });
  });
});
