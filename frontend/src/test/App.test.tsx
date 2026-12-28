import { describe, expect, it, vi, beforeEach } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { ToastProvider } from "../components/ToastProvider";
import { AppRoutes } from "../routes/AppRoutes";
import * as documentsApi from "../api/documents";
import * as healthApi from "../api/health";

vi.mock("../api/documents");
vi.mock("../api/health");

const emptyList = {
  items: [],
  total: 0,
  page: 1,
  page_size: 20,
  total_pages: 0,
};

describe("Navigation & App Shell", () => {
  beforeEach(() => {
    vi.resetAllMocks();
    vi.mocked(documentsApi.listDocuments).mockResolvedValue(emptyList);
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
  });

  it("navigates between Dashboard, Documents, and Ask Questions", async () => {
    const user = userEvent.setup();
    render(
      <MemoryRouter initialEntries={["/"]}>
        <ToastProvider>
          <AppRoutes />
        </ToastProvider>
      </MemoryRouter>
    );

    expect(screen.getByRole("heading", { name: "Dashboard" })).toBeInTheDocument();
    await waitFor(() => {
      expect(screen.getByText("Backend ready")).toBeInTheDocument();
    });

    await user.click(screen.getByRole("link", { name: "Documents" }));
    expect(screen.getByRole("heading", { name: "Document Library" })).toBeInTheDocument();

    await user.click(screen.getByRole("link", { name: "Ask Questions" }));
    expect(screen.getByRole("heading", { name: "Ask Questions" })).toBeInTheDocument();
  });
});
