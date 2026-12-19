import { useEffect, useMemo, useState } from "preact/hooks";
import { Link } from "preact-router";

import { api } from "../api";
import { MetaBadges } from "../components/MetaBadges";
import { ErrorState, LoadingState } from "../components/States";
import { formatDate } from "../format";
import type { Ticket } from "../types";

/** Ticket list page: loads all tickets and filters them client-side by text/badges. */
export function Tickets() {
  const [tickets, setTickets] = useState<Ticket[] | null>(null);
  const [error, setError] = useState("");
  const [filter, setFilter] = useState("");
  const [reload, setReload] = useState(0);

  useEffect(() => {
    let active = true;

    setTickets(null);
    setError("");

    api
      .tickets()
      .then((data) => {
        if (active) {
          setTickets(data);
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
  }, [reload]);

  const visible = useMemo(() => {
    if (!tickets) {
      return [];
    }

    const needle = filter.trim().toLowerCase();

    if (!needle) {
      return tickets;
    }

    return tickets.filter((ticket) =>
      [
        ticket.id,
        ticket.text,
        ticket.intent,
        ticket.sentiment,
        ticket.priority,
      ]
        .join(" ")
        .toLowerCase()
        .includes(needle),
    );
  }, [tickets, filter]);

  return (
    <div class="page">
      <header class="page-head">
        <div>
          <p class="eyebrow">Knowledge base</p>
          <h1>Tickets</h1>
          <p class="lede">
            Every ticket is analyzed when it is created. Open one to inspect
            the stored predictions.
          </p>
        </div>
        {tickets && <span class="pill">{tickets.length} total</span>}
      </header>

      <div class="toolbar">
        <label class="field grow">
          <span>Filter</span>
          <input
            type="search"
            value={filter}
            placeholder="Text, intent, sentiment, priority…"
            onInput={(event) => setFilter(event.currentTarget.value)}
          />
        </label>
      </div>

      {error ? (
        <ErrorState message={error} onRetry={() => setReload((value) => value + 1)} />
      ) : tickets === null ? (
        <LoadingState label="Loading tickets…" />
      ) : visible.length === 0 ? (
        <p class="muted">
          No tickets match “{filter}”. Try a different filter.
        </p>
      ) : (
        <ul class="ticket-list">
          {visible.map((ticket) => (
            <li key={ticket.id}>
              <Link class="ticket-row" href={`/tickets/${ticket.id}`}>
                <span class="ticket-id">#{ticket.id}</span>
                <span class="ticket-text">{ticket.text}</span>
                <span class="ticket-meta">
                  <MetaBadges
                    intent={ticket.intent}
                    sentiment={ticket.sentiment}
                    priority={ticket.priority}
                  />
                  <span class="muted">{formatDate(ticket.created_at)}</span>
                </span>
              </Link>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
