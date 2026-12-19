import { useEffect, useState } from "preact/hooks";

import { API_URL, api } from "../api";
import { PredictionCard } from "../components/PredictionCard";
import { SimilarTickets } from "../components/SimilarTickets";
import { SourceList } from "../components/SourceList";
import { ErrorState, LoadingState } from "../components/States";
import type { Analysis } from "../types";

const EXAMPLES = [
  {
    label: "Stolen card",
    text: "My card was stolen while I was traveling and I cannot log in",
  },
  {
    label: "Double charge",
    text: "I was charged twice for the same purchase",
  },
  {
    label: "Transfer delay",
    text: "My international transfer has been pending for three days",
  },
];

/** Unified analyzer page: submits a message to /tickets/analyze and renders predictions, answer, and similar tickets. Preview-only (nothing saved). */
export function Analyze() {
  const [text, setText] = useState("");
  const [topK, setTopK] = useState(5);
  const [result, setResult] = useState<Analysis | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    const preset = new URLSearchParams(window.location.search).get("text");

    if (preset) {
      setText(preset);
    }
  }, []);

  async function handleSubmit(event: Event) {
    event.preventDefault();

    const trimmed = text.trim();

    if (trimmed.length < 5) {
      setError("Enter at least 5 characters.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    try {
      setResult(await api.analyze(trimmed, topK));
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : "Analysis failed. Please try again.",
      );
    } finally {
      setLoading(false);
    }
  }

  return (
    <div class="page">
      <header class="page-head">
        <div>
          <p class="eyebrow">Unified pipeline</p>
          <h1>Analyze a message</h1>
          <p class="lede">
            One request runs intent, sentiment, and priority classification,
            retrieves similar tickets, and generates a grounded answer.
          </p>
        </div>
      </header>

      <form class="panel form-panel" onSubmit={handleSubmit}>
        <label class="field">
          <span>Customer message</span>
          <textarea
            rows={5}
            maxLength={2000}
            value={text}
            required
            placeholder="Paste a support message, e.g. “My card was stolen while I was traveling…”"
            onInput={(event) => setText(event.currentTarget.value)}
          />
        </label>

        <div class="form-row">
          <label class="field">
            <span>Similar tickets</span>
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
            {loading ? "Analyzing…" : "Analyze"}
          </button>
        </div>

        <div class="examples">
          <span class="muted">Try an example:</span>
          {EXAMPLES.map((example) => (
            <button
              key={example.label}
              type="button"
              class="chip"
              onClick={() => setText(example.text)}
            >
              {example.label}
            </button>
          ))}
        </div>
      </form>

      <aside class="notice">
        <strong>Preview only:</strong> analyzing a message runs the classifiers,
        retrieval, and RAG without saving anything. Tickets are created through
        the protected <code>POST /tickets</code> endpoint with{" "}
        <code>X-API-Key</code> — see the{" "}
        <a href={`${API_URL}/docs`} target="_blank" rel="noreferrer">
          API docs
        </a>
        .
      </aside>

      {loading && (
        <LoadingState label="Running classifiers and retrieval… the first request after a sleep can take up to a minute." />
      )}

      {error && <ErrorState message={error} />}

      {result && (
        <section class="results" aria-label="Analysis results">
          <div class="prediction-grid">
            <PredictionCard title="Intent" prediction={result.intent} />
            <PredictionCard title="Sentiment" prediction={result.sentiment} />
            <PredictionCard title="Priority" prediction={result.priority} />
          </div>

          <article class="panel">
            <div class="panel-head">
              <h2>Grounded answer</h2>
              <span class="pill pill-accent">RAG</span>
            </div>
            <p class="answer">{result.answer}</p>
            <SourceList sources={result.sources} />
          </article>

          <article class="panel">
            <div class="panel-head">
              <h2>Similar tickets</h2>
              <span class="pill">{result.similar_tickets.length}</span>
            </div>
            <SimilarTickets results={result.similar_tickets} />
          </article>
        </section>
      )}
    </div>
  );
}
