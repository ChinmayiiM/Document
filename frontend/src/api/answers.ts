import { apiClient } from "./client";
import type { AnswerRequest, AnswerResponse } from "../types/api";

export async function generateAnswer(payload: AnswerRequest): Promise<AnswerResponse> {
  const { data } = await apiClient.post<AnswerResponse>("/api/v1/answers", payload, {
    timeout: 75_000,
  });
  return data;
}
