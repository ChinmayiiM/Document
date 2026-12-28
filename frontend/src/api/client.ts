import axios, { AxiosError, AxiosInstance } from "axios";
import type { ErrorResponse } from "../types/api";

const DEFAULT_API_BASE_URL = ["http:", "", "localhost:8003"].join("/");

export function getApiBaseUrl(): string {
  const configured = import.meta.env.VITE_API_BASE_URL;
  if (typeof configured === "string" && configured.trim().length > 0) {
    return configured.trim().replace(/\/+$/, "");
  }
  return DEFAULT_API_BASE_URL;
}

export class ApiClientError extends Error {
  public readonly status: number | null;
  public readonly errorCode: string;
  public readonly details: Record<string, unknown> | null;
  public readonly isNetworkError: boolean;

  constructor(params: {
    message: string;
    status: number | null;
    errorCode: string;
    details?: Record<string, unknown> | null;
    isNetworkError?: boolean;
  }) {
    super(params.message);
    this.name = "ApiClientError";
    this.status = params.status;
    this.errorCode = params.errorCode;
    this.details = params.details ?? null;
    this.isNetworkError = Boolean(params.isNetworkError);
  }
}

const FALLBACK_MESSAGES: Record<number, string> = {
  400: "The request could not be processed. Please check your input and try again.",
  404: "The requested resource could not be found.",
  413: "The uploaded file exceeds the maximum allowed size (25 MB).",
  415: "Unsupported file format. Please upload a PDF, DOCX, or TXT file.",
  422: "Some fields failed validation. Please review your input and try again.",
  429: "Rate limit reached on the answer generation service. Please wait a moment and try again.",
  500: "An unexpected server error occurred. Please try again later.",
  502: "The language model returned an invalid response. Please try asking again.",
  503: "The backend or language model service is temporarily unavailable. Please try again shortly.",
};

function isErrorEnvelope(data: unknown): data is ErrorResponse {
  return (
    typeof data === "object" &&
    data !== null &&
    typeof (data as ErrorResponse).message === "string" &&
    typeof (data as ErrorResponse).error_code === "string"
  );
}

export function normalizeApiError(error: unknown): ApiClientError {
  if (error instanceof ApiClientError) {
    return error;
  }

  if (axios.isAxiosError(error)) {
    const axiosErr = error as AxiosError<unknown>;

    if (!axiosErr.response) {
      if (axiosErr.code === "ECONNABORTED") {
        return new ApiClientError({
          message: "The request timed out while waiting for the backend. Please try again.",
          status: null,
          errorCode: "request_timeout",
          isNetworkError: true,
        });
      }
      return new ApiClientError({
        message:
          "Unable to reach the backend server. Please confirm the backend is running and accessible.",
        status: null,
        errorCode: "network_error",
        isNetworkError: true,
      });
    }

    const status = axiosErr.response.status;
    const payload = axiosErr.response.data;

    if (isErrorEnvelope(payload)) {
      const message =
        status >= 500 && !payload.message.trim()
          ? FALLBACK_MESSAGES[status] ?? FALLBACK_MESSAGES[500]
          : payload.message;
      return new ApiClientError({
        message,
        status,
        errorCode: payload.error_code,
        details: payload.details ?? null,
      });
    }

    return new ApiClientError({
      message: FALLBACK_MESSAGES[status] ?? "An unexpected error occurred.",
      status,
      errorCode: `http_${status}`,
    });
  }

  return new ApiClientError({
    message: "An unexpected client error occurred.",
    status: null,
    errorCode: "unexpected_error",
  });
}

export const apiClient: AxiosInstance = axios.create({
  baseURL: getApiBaseUrl(),
  timeout: 65_000,
  headers: {
    Accept: "application/json",
  },
});

apiClient.interceptors.response.use(
  (response) => response,
  (error: unknown) => Promise.reject(normalizeApiError(error))
);
