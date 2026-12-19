import { Link } from "preact-router";

import { score, truncate } from "../format";
import type { SearchResult } from "../types";
import { MetaBadges } from "./MetaBadges";

interface SimilarTicketsProps {
  results: SearchResult[];
  emptyLabel?: string;
}

/** List of semantic-search matches with ticket links, scores, previews, and badges. */
export function SimilarTickets({
  results,
  emptyLabel = "No similar tickets scored above the similarity threshold.",
}: SimilarTicketsProps) {
  if (results.length === 0) {
    return <p class="muted">{emptyLabel}</p>;
  }

  return (
    <ul class="similar-list">
      {results.map((result) => (
        <li key={result.ticket_id}>
          <div class="similar-head">
            <Link href={`/tickets/${result.ticket_id}`}>
              Ticket #{result.ticket_id}
            </Link>
            <span class="score-pill" title="Cosine similarity">
              {score(result.score)}
            </span>
          </div>
          <p>{truncate(result.text, 190)}</p>
          <MetaBadges
            intent={result.intent}
            sentiment={result.sentiment}
            priority={result.priority}
          />
        </li>
      ))}
    </ul>
  );
}
