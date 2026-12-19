import type {
  Analysis,
  RagResponse,
  SearchResponse,
  Ticket,
} from "./types";

/** Base API URL: VITE_API_URL if set, else local API in dev, hosted API in prod. */
const DEFAULT_API_URL = import.meta.env.DEV
  ? "http://127.0.0.1:8000"
  : "https://customer-support-ai-0obz.onrender.com";

export const API_URL = (import.meta.env.VITE_API_URL || DEFAULT_API_URL).replace(
  /\/+$/,
  "",
);

/** Error thrown for non-2xx API responses; carries the HTTP status and detail. */
export class ApiError extends Error {
  status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

/** Turn a FastAPI ``detail`` (string or validation array) into one message. */
function describeDetail(detail: unknown): string | null {
  if (typeof detail === "string") {
    return detail;
  }

  if (Array.isArray(detail)) {
    const messages = detail
      .map((item) => {
        if (item && typeof item === "object" && "msg" in item) {
          return String((item as { msg: unknown }).msg);
        }
        return null;
      })
      .filter((message): message is string => Boolean(message));

    return messages.length > 0 ? messages.join("; ") : null;
  }

  return null;
}

/** Fetch JSON from the API and throw ``ApiError`` with the server detail on failure. */
async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_URL}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
  });

  if (!response.ok) {
    let message = `Request failed (${response.status})`;

    try {
      const body = (await response.json()) as { detail?: unknown };
      message = describeDetail(body.detail) ?? message;
    } catch {
      // The body was not JSON; keep the status-based message.
    }

    throw new ApiError(message, response.status);
  }

  return (await response.json()) as T;
}

/** Read-only API client: list/fetch tickets, semantic search, analyze, and RAG ask. */
export const api = {
  tickets: () => request<Ticket[]>("/tickets"),

  ticket: (id: number) => request<Ticket>(`/tickets/${id}`),

  search: (query: string, topK: number) =>
    request<SearchResponse>("/tickets/search", {
      method: "POST",
      body: JSON.stringify({ query, top_k: topK }),
    }),

  analyze: (text: string, topK: number) =>
    request<Analysis>("/tickets/analyze", {
      method: "POST",
      body: JSON.stringify({
        text,
        top_k: topK,
        intent_model: "svc",
        sentiment_model: "svc",
        priority_model: "svc",
      }),
    }),

  ask: (query: string, topK: number) =>
    request<RagResponse>("/tickets/ask", {
      method: "POST",
      body: JSON.stringify({ query, top_k: topK }),
    }),
};
