import { apiClient } from "./client";
import type {
  AttachDocumentsRequest,
  ConversationCreateRequest,
  ConversationDeleteResponse,
  ConversationDetailResponse,
  ConversationDocumentDetachResponse,
  ConversationDocumentListResponse,
  ConversationListResponse,
  ConversationMessageCreateResponse,
  ConversationMessageListResponse,
  ConversationMessageRequest,
  ConversationRenameRequest,
} from "../types/api";

export interface PaginationParams {
  page?: number;
  page_size?: number;
}

export async function createConversation(
  payload: ConversationCreateRequest = {}
): Promise<ConversationDetailResponse> {
  const { data } = await apiClient.post<ConversationDetailResponse>(
    "/api/v1/conversations",
    payload
  );
  return data;
}

export async function listConversations(
  params: PaginationParams = {}
): Promise<ConversationListResponse> {
  const { data } = await apiClient.get<ConversationListResponse>("/api/v1/conversations", {
    params,
  });
  return data;
}

export async function getConversationDetail(
  conversationId: string
): Promise<ConversationDetailResponse> {
  const { data } = await apiClient.get<ConversationDetailResponse>(
    `/api/v1/conversations/${encodeURIComponent(conversationId)}`
  );
  return data;
}

export async function renameConversation(
  conversationId: string,
  payload: ConversationRenameRequest
): Promise<ConversationDetailResponse> {
  const { data } = await apiClient.patch<ConversationDetailResponse>(
    `/api/v1/conversations/${encodeURIComponent(conversationId)}`,
    payload
  );
  return data;
}

export async function deleteConversation(
  conversationId: string
): Promise<ConversationDeleteResponse> {
  const { data } = await apiClient.delete<ConversationDeleteResponse>(
    `/api/v1/conversations/${encodeURIComponent(conversationId)}`
  );
  return data;
}

export async function listAttachedDocuments(
  conversationId: string
): Promise<ConversationDocumentListResponse> {
  const { data } = await apiClient.get<ConversationDocumentListResponse>(
    `/api/v1/conversations/${encodeURIComponent(conversationId)}/documents`
  );
  return data;
}

export async function attachDocumentsToConversation(
  conversationId: string,
  payload: AttachDocumentsRequest
): Promise<ConversationDocumentListResponse> {
  const { data } = await apiClient.post<ConversationDocumentListResponse>(
    `/api/v1/conversations/${encodeURIComponent(conversationId)}/documents`,
    payload
  );
  return data;
}

export async function detachDocumentFromConversation(
  conversationId: string,
  documentId: string
): Promise<ConversationDocumentDetachResponse> {
  const { data } = await apiClient.delete<ConversationDocumentDetachResponse>(
    `/api/v1/conversations/${encodeURIComponent(conversationId)}/documents/${encodeURIComponent(documentId)}`
  );
  return data;
}

export async function listConversationMessages(
  conversationId: string,
  params: PaginationParams = {}
): Promise<ConversationMessageListResponse> {
  const { data } = await apiClient.get<ConversationMessageListResponse>(
    `/api/v1/conversations/${encodeURIComponent(conversationId)}/messages`,
    { params }
  );
  return data;
}

export async function sendConversationMessage(
  conversationId: string,
  payload: ConversationMessageRequest
): Promise<ConversationMessageCreateResponse> {
  const { data } = await apiClient.post<ConversationMessageCreateResponse>(
    `/api/v1/conversations/${encodeURIComponent(conversationId)}/messages`,
    payload,
    { timeout: 75_000 }
  );
  return data;
}
