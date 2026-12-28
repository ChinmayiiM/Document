/**
 * TypeScript interfaces mirroring the authoritative FastAPI backend schemas.
 * Never invent fields that do not exist in backend Pydantic models.
 */

export type DocumentStatus = "uploaded" | "processing" | "completed" | "failed";

export interface ErrorResponse {
  error_code: string;
  message: string;
  details?: Record<string, unknown> | null;
}

export interface LivenessResponse {
  status: "ok";
  service: string;
  version: string;
  environment: string;
}

export interface ReadinessChecks {
  database_connected: boolean;
  pgvector_installed: boolean;
  pgvector_version: string | null;
  schema_ready: boolean;
  missing_tables: string[];
  embedding_dimension_match: boolean;
  expected_embedding_dimension: number;
  actual_embedding_dimension: number | null;
  storage_writable: boolean;
}

export interface ReadinessResponse {
  status: "ready" | "not_ready";
  checks: ReadinessChecks;
}

export interface DocumentPageResponse {
  id: string;
  page_number: number;
  /** Actual 1-based PDF page number when supported (PDF only); null for DOCX/TXT. */
  source_page_number: number | null;
  /** Stable source locator such as 'page:1', 'section:1:paragraphs:0-2', 'lines:1-50'. */
  source_locator: string | null;
  section_title: string | null;
  raw_text: string | null;
  cleaned_text: string | null;
  char_count: number;
  extraction_method: string;
  needs_ocr: boolean;
  extraction_warnings: string[];
  metadata: Record<string, unknown>;
  created_at: string;
}

export interface DocumentUploadResponse {
  id: string;
  original_filename: string;
  file_type: string;
  mime_type: string;
  file_size_bytes: number;
  checksum_sha256: string;
  status: DocumentStatus;
  page_count: number | null;
  chunk_count: number;
  extraction_method: string | null;
  indexing_status: string | null;
  embedding_model: string | null;
  needs_ocr: boolean;
  warnings: string[];
  error_message: string | null;
  created_at: string;
  processed_at: string | null;
}

export interface DocumentSummaryResponse {
  id: string;
  original_filename: string;
  file_type: string;
  mime_type: string;
  file_size_bytes: number;
  checksum_sha256: string;
  status: DocumentStatus;
  page_count: number | null;
  chunk_count: number;
  title: string | null;
  author: string | null;
  extraction_method: string | null;
  indexing_status: string | null;
  embedding_model: string | null;
  needs_ocr: boolean;
  warnings: string[];
  error_message: string | null;
  created_at: string;
  updated_at: string;
  processed_at: string | null;
}

export interface DocumentListResponse {
  items: DocumentSummaryResponse[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
}

export interface DocumentDetailResponse extends DocumentSummaryResponse {
  metadata: Record<string, unknown>;
  pages: DocumentPageResponse[];
}

export interface DocumentStatusResponse {
  id: string;
  status: DocumentStatus;
  page_count: number | null;
  chunk_count: number;
  extraction_method: string | null;
  indexing_status: string | null;
  embedding_model: string | null;
  needs_ocr: boolean;
  warnings: string[];
  error_message: string | null;
  created_at: string;
  updated_at: string;
  processed_at: string | null;
}

export interface DocumentDeleteResponse {
  id: string;
  deleted: boolean;
  message: string;
}

export interface SearchRequest {
  query: string;
  top_k?: number | null;
  min_similarity?: number | null;
  document_ids?: string[];
  include_neighbors?: boolean;
}

export interface NeighborChunkItem {
  chunk_id: string;
  chunk_index: number;
  text: string;
  source_page_number: number | null;
  source_locator: string | null;
}

export interface SearchResultItem {
  chunk_id: string;
  document_id: string;
  filename: string;
  chunk_index: number;
  text: string;
  similarity: number;
  token_count: number;
  source_page_number: number | null;
  source_locator: string | null;
  section_title: string | null;
  char_start: number | null;
  char_end: number | null;
  metadata: Record<string, unknown>;
  neighbors: NeighborChunkItem[];
}

export interface SearchResponse {
  query: string;
  results: SearchResultItem[];
  total_results: number;
  top_k: number;
  min_similarity: number;
  embedding_model: string;
}

export interface AnswerRequest {
  question: string;
  document_ids?: string[];
  top_k?: number | null;
  min_similarity?: number | null;
}

export interface VerifiedCitationItem {
  source_id: string;
  chunk_id: string;
  document_id: string;
  filename: string;
  chunk_index: number;
  source_page_number: number | null;
  source_locator: string | null;
  section_title: string | null;
  char_start: number | null;
  char_end: number | null;
  similarity: number;
  excerpt: string | null;
}

export interface RejectedCitationItem {
  reason: string;
  raw_source_id: string | null;
  raw_document_id: string | null;
  raw_chunk_id: string | null;
  raw_source_page_number: unknown;
  raw_source_locator: string | null;
}

export interface RetrievalMetadataItem {
  top_k: number;
  min_similarity: number;
  retrieved_chunks_count: number;
  context_chunks_count: number;
  context_chars: number;
  truncated_chunks_count: number;
  embedding_model: string;
}

export interface ProviderMetadataItem {
  provider: string;
  model: string;
  llm_called: boolean;
  prompt_tokens: number | null;
  completion_tokens: number | null;
  latency_ms: number | null;
}

export interface AnswerResponse {
  question: string;
  answer: string;
  status: "answered" | "insufficient_evidence";
  citations: VerifiedCitationItem[];
  rejected_citations: RejectedCitationItem[];
  insufficient_evidence_reason: string | null;
  retrieval: RetrievalMetadataItem;
  provider: ProviderMetadataItem;
}

/* ── Phase 8: Persistent Conversations & Chat History ───────────────────── */

export interface ConversationCreateRequest {
  title?: string | null;
  document_ids?: string[];
}

export interface ConversationRenameRequest {
  title: string;
}

export interface AttachDocumentsRequest {
  document_ids: string[];
}

export interface ConversationMessageRequest {
  question: string;
  top_k?: number | null;
  min_similarity?: number | null;
}

export interface ConversationDocumentItem {
  id: string;
  original_filename: string;
  file_type: string;
  status: string;
  page_count: number | null;
  chunk_count: number;
  created_at: string;
}

export interface ConversationSummaryResponse {
  id: string;
  title: string;
  scope_all_documents: boolean;
  document_count: number;
  message_count: number;
  last_message_at: string | null;
  created_at: string;
  updated_at: string;
}

export interface ConversationListResponse {
  items: ConversationSummaryResponse[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
}

export interface ConversationDetailResponse {
  id: string;
  title: string;
  scope_all_documents: boolean;
  document_count: number;
  message_count: number;
  last_message_at: string | null;
  attached_documents: ConversationDocumentItem[];
  created_at: string;
  updated_at: string;
}

export interface ConversationDeleteResponse {
  id: string;
  deleted: boolean;
  message: string;
}

export interface ConversationDocumentListResponse {
  conversation_id: string;
  documents: ConversationDocumentItem[];
  total: number;
}

export interface ConversationDocumentDetachResponse {
  conversation_id: string;
  document_id: string;
  detached: boolean;
  message: string;
}

export interface MessageCitationItem {
  id: string;
  citation_index: number;
  source_id: string | null;
  document_id: string;
  chunk_id: string;
  document_name: string;
  source_page_number: number | null;
  source_locator: string | null;
  section_title: string | null;
  supporting_passage: string;
  relevance_score: number | null;
  is_verified: boolean;
  created_at: string;
}

export interface ConversationMessageItem {
  id: string;
  conversation_id: string;
  role: "user" | "assistant" | "system";
  content: string;
  sequence_number: number;
  status: "completed" | "insufficient_evidence" | "error";
  model_name: string | null;
  metadata: Record<string, unknown>;
  citations: MessageCitationItem[];
  created_at: string;
}

export interface ConversationMessageListResponse {
  conversation_id: string;
  items: ConversationMessageItem[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
}

export interface ConversationMessageCreateResponse {
  conversation_id: string;
  user_message: ConversationMessageItem;
  assistant_message: ConversationMessageItem;
  rejected_citations: RejectedCitationItem[];
  insufficient_evidence_reason: string | null;
  retrieval: RetrievalMetadataItem;
  provider: ProviderMetadataItem;
}
