import { Link } from "preact-router";

import { score } from "../format";
import type { RagSource } from "../types";

/** Source ticket links (id + similarity score) cited by a RAG answer. */
export function SourceList({ sources }: { sources: RagSource[] }) {
  if (sources.length === 0) {
    return null;
  }

  return (
    <div class="sources">
      <span class="muted">Sources:</span>
      {sources.map((source) => (
        <Link
          key={source.ticket_id}
          class="source-link"
          href={`/tickets/${source.ticket_id}`}
        >
          #{source.ticket_id} · {score(source.score)}
        </Link>
      ))}
    </div>
  );
}
