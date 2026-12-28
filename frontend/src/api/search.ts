import { apiClient } from "./client";
import type { SearchRequest, SearchResponse } from "../types/api";

export async function searchDocuments(payload: SearchRequest): Promise<SearchResponse> {
  const { data } = await apiClient.post<SearchResponse>("/api/v1/search", payload);
  return data;
}
