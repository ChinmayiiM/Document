/**
 * Helpers for formatting source locations while strictly preserving the backend's
 * distinction between PDF page numbers and non-paginated DOCX/TXT locators.
 * Never invent a page number for DOCX or TXT documents.
 */

export function formatSourceLocation(params: {
  sourcePageNumber: number | null | undefined;
  sourceLocator: string | null | undefined;
  sectionTitle?: string | null;
}): string {
  const { sourcePageNumber, sourceLocator, sectionTitle } = params;

  if (typeof sourcePageNumber === "number" && Number.isFinite(sourcePageNumber)) {
    const base = `Page ${sourcePageNumber}`;
    return sectionTitle ? `${base} · ${sectionTitle}` : base;
  }

  if (sourceLocator && sourceLocator.trim().length > 0) {
    return sectionTitle ? `${sectionTitle} (${sourceLocator})` : sourceLocator;
  }

  if (sectionTitle && sectionTitle.trim().length > 0) {
    return sectionTitle;
  }

  return "Source location unavailable";
}

export function buildDocumentCitationUrl(params: {
  documentId: string;
  sourcePageNumber: number | null | undefined;
  sourceLocator: string | null | undefined;
}): string {
  const search = new URLSearchParams();
  if (typeof params.sourcePageNumber === "number") {
    search.set("page", String(params.sourcePageNumber));
  }
  if (params.sourceLocator) {
    search.set("locator", params.sourceLocator);
  }
  const qs = search.toString();
  return `/documents/${encodeURIComponent(params.documentId)}${qs ? `?${qs}` : ""}`;
}
