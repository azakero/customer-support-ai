import { useEffect, useState } from "preact/hooks";
import { Link } from "preact-router";

import { api } from "../api";
import { ErrorState, LoadingState } from "../components/States";
import { formatDate, percent, titleCase } from "../format";
import type { Ticket } from "../types";

/** Small metric card used on the ticket detail page (label, value, confidence bar). */
function Metric({
  label,
  value,
  confidence,
}: {
  label: string;
  value: string | null;
  confidence: number | null;
}) {
  const width = confidence === null ? "0%" : percent(confidence);

  return (
    <article class="panel metric-card">
      <span class="eyebrow">{label}</span>
      <p class="prediction-label">{titleCase(value)}</p>
      <div
        class="confidence-track"
        role="img"
        aria-label={`${label} confidence ${percent(confidence)}`}
      >
        <span style={{ width }} />
      </div>
      <span class="muted">{percent(confidence)} confidence</span>
    </article>
  );
}

/** Ticket detail page: loads one ticket by id, shows stored predictions, links to preview analysis. */
export function TicketDetail({ id }: { id?: string }) {
  const ticketId = Number(id);
  const [ticket, setTicket] = useState<Ticket | null>(null);
  const [error, setError] = useState("");
  const [reload, setReload] = useState(0);

  useEffect(() => {
    if (!Number.isInteger(ticketId) || ticketId < 1) {
      setError("Invalid ticket id.");
      return;
    }

    let active = true;

    setTicket(null);
    setError("");

    api
      .ticket(ticketId)
      .then((data) => {
        if (active) {
          setTicket(data);
        }
      })
      .catch((requestError: Error) => {
        if (active) {
          setError(requestError.message);
        }
      });

    return () => {
      active = false;
    };
  }, [ticketId, reload]);

  if (error) {
    return (
      <div class="page">
        <Link class="text-link" href="/tickets">
          ← Back to tickets
        </Link>
        <ErrorState
          message={error}
          onRetry={() => setReload((value) => value + 1)}
        />
      </div>
    );
  }

  if (!ticket) {
    return (
      <div class="page">
        <LoadingState label="Loading ticket…" />
      </div>
    );
  }

  const analyzeHref = `/analyze?text=${encodeURIComponent(ticket.text)}`;

  return (
    <div class="page">
      <Link class="text-link" href="/tickets">
        ← Back to tickets
      </Link>

      <header class="page-head ticket-detail-head">
        <div>
          <p class="eyebrow">Ticket #{ticket.id}</p>
          <h1>{ticket.text}</h1>
          <p class="muted">Created {formatDate(ticket.created_at)}</p>
        </div>
        <Link class="button" href={analyzeHref}>
          Analyze again (preview)
        </Link>
      </header>

      <section class="metric-grid" aria-label="Stored predictions">
        <Metric
          label="Intent"
          value={ticket.intent}
          confidence={ticket.intent_confidence}
        />
        <Metric
          label="Sentiment"
          value={ticket.sentiment}
          confidence={ticket.sentiment_confidence}
        />
        <Metric
          label="Priority"
          value={ticket.priority}
          confidence={ticket.priority_confidence}
        />
      </section>
    </div>
  );
}
