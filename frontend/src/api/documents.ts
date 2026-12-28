import { apiClient } from "./client";
import type {
  DocumentDeleteResponse,
  DocumentDetailResponse,
  DocumentListResponse,
  DocumentStatus,
  DocumentStatusResponse,
  DocumentUploadResponse,
} from "../types/api";

export interface ListDocumentsParams {
  page?: number;
  page_size?: number;
  status?: DocumentStatus;
}

export async function listDocuments(
  params: ListDocumentsParams = {}
): Promise<DocumentListResponse> {
  const { data } = await apiClient.get<DocumentListResponse>("/api/v1/documents", {
    params,
  });
  return data;
}

export async function uploadDocument(
  file: File,
  onUploadProgress?: (percent: number) => void
): Promise<DocumentUploadResponse> {
  const formData = new FormData();
  formData.append("file", file);

  const { data } = await apiClient.post<DocumentUploadResponse>(
    "/api/v1/documents/upload",
    formData,
    {
      headers: {
        "Content-Type": "multipart/form-data",
      },
      timeout: 120_000,
      onUploadProgress: (event) => {
        if (!onUploadProgress || !event.total) {
          return;
        }
        const pct = Math.min(100, Math.round((event.loaded * 100) / event.total));
        onUploadProgress(pct);
      },
    }
  );
  return data;
}

export async function getDocumentDetail(
  documentId: string,
  includeText = true
): Promise<DocumentDetailResponse> {
  const { data } = await apiClient.get<DocumentDetailResponse>(
    `/api/v1/documents/${encodeURIComponent(documentId)}`,
    {
      params: { include_text: includeText },
    }
  );
  return data;
}

export async function getDocumentStatus(documentId: string): Promise<DocumentStatusResponse> {
  const { data } = await apiClient.get<DocumentStatusResponse>(
    `/api/v1/documents/${encodeURIComponent(documentId)}/status`
  );
  return data;
}

export async function reindexDocument(documentId: string): Promise<DocumentStatusResponse> {
  const { data } = await apiClient.post<DocumentStatusResponse>(
    `/api/v1/documents/${encodeURIComponent(documentId)}/reindex`,
    undefined,
    { timeout: 120_000 }
  );
  return data;
}

export async function deleteDocument(documentId: string): Promise<DocumentDeleteResponse> {
  const { data } = await apiClient.delete<DocumentDeleteResponse>(
    `/api/v1/documents/${encodeURIComponent(documentId)}`
  );
  return data;
}
