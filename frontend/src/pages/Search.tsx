import { useState } from "preact/hooks";

import { api } from "../api";
import { SimilarTickets } from "../components/SimilarTickets";
import { SourceList } from "../components/SourceList";
import { ErrorState, LoadingState } from "../components/States";
import type { RagResponse, SearchResponse } from "../types";

type Mode = "search" | "ask";

/** Search page with two tabs: semantic search results or a grounded RAG answer with sources. */
export function Search() {
  const [mode, setMode] = useState<Mode>("search");
  const [query, setQuery] = useState("");
  const [topK, setTopK] = useState(5);
  const [searchResult, setSearchResult] = useState<SearchResponse | null>(null);
  const [ragResult, setRagResult] = useState<RagResponse | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  function switchMode(nextMode: Mode) {
    setMode(nextMode);
    setError("");
    setSearchResult(null);
    setRagResult(null);
  }

  async function handleSubmit(event: Event) {
    event.preventDefault();

    const trimmed = query.trim();

    if (trimmed.length < 3) {
      setError("Enter at least 3 characters.");
      return;
    }

    setLoading(true);
    setError("");
    setSearchResult(null);
    setRagResult(null);

    try {
      if (mode === "search") {
        setSearchResult(await api.search(trimmed, topK));
      } else {
        setRagResult(await api.ask(trimmed, topK));
      }
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : "Search failed. Please try again.",
      );
    } finally {
      setLoading(false);
    }
  }

  return (
    <div class="page">
      <header class="page-head">
        <div>
          <p class="eyebrow">Retrieval</p>
          <h1>Search the knowledge base</h1>
          <p class="lede">
            Queries are embedded with the same hosted model used to index the
            tickets. Switch to a grounded answer to see the RAG layer.
          </p>
        </div>
      </header>

      <div class="tabs" role="tablist" aria-label="Search mode">
        <button
          type="button"
          role="tab"
          aria-selected={mode === "search"}
          class={mode === "search" ? "tab active" : "tab"}
          onClick={() => switchMode("search")}
        >
          Semantic search
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={mode === "ask"}
          class={mode === "ask" ? "tab active" : "tab"}
          onClick={() => switchMode("ask")}
        >
          Grounded answer
        </button>
      </div>

      <form class="panel form-panel" onSubmit={handleSubmit}>
        <label class="field">
          <span>{mode === "search" ? "Query" : "Question"}</span>
          <input
            type="search"
            value={query}
            required
            placeholder={
              mode === "search"
                ? "e.g. charged twice for one purchase"
                : "e.g. How do I report a stolen card?"
            }
            onInput={(event) => setQuery(event.currentTarget.value)}
          />
        </label>

        <div class="form-row">
          <label class="field">
            <span>Tickets to retrieve</span>
            <select
              value={topK}
              onChange={(event) => setTopK(Number(event.currentTarget.value))}
            >
              <option value={3}>3</option>
              <option value={5}>5</option>
              <option value={10}>10</option>
            </select>
          </label>

          <button
            type="submit"
            class="button button-primary"
            disabled={loading}
          >
            {loading
              ? mode === "search"
                ? "Searching…"
                : "Generating…"
              : mode === "search"
                ? "Search"
                : "Ask"}
          </button>
        </div>
      </form>

      {loading && (
        <LoadingState
          label={
            mode === "search"
              ? "Embedding the query and searching Pinecone…"
              : "Retrieving tickets and generating an answer…"
          }
        />
      )}

      {error && <ErrorState message={error} />}

      {searchResult && (
        <article class="panel">
          <div class="panel-head">
            <h2>Results for “{searchResult.query}”</h2>
            <span class="pill">{searchResult.results.length}</span>
          </div>
          <SimilarTickets
            results={searchResult.results}
            emptyLabel="Nothing scored above the similarity threshold. Try a more specific query."
          />
        </article>
      )}

      {ragResult && (
        <article class="panel">
          <div class="panel-head">
            <h2>Grounded answer</h2>
            <span class="pill pill-accent">RAG</span>
          </div>
          <p class="answer">{ragResult.answer}</p>
          <SourceList sources={ragResult.sources} />
        </article>
      )}
    </div>
  );
}
