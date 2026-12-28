import { apiClient } from "./client";
import type { LivenessResponse, ReadinessResponse } from "../types/api";

export async function fetchLiveness(): Promise<LivenessResponse> {
  const { data } = await apiClient.get<LivenessResponse>("/health/live", {
    timeout: 10_000,
  });
  return data;
}

export async function fetchReadiness(): Promise<ReadinessResponse> {
  const { data } = await apiClient.get<ReadinessResponse>("/health/ready", {
    timeout: 10_000,
  });
  return data;
}
