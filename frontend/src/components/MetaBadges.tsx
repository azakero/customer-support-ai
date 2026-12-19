import { titleCase } from "../format";

interface MetaBadgesProps {
  intent?: string | null;
  sentiment?: string | null;
  priority?: string | null;
}

/** Compact intent / sentiment / priority badges for a ticket or search result. */
export function MetaBadges({ intent, sentiment, priority }: MetaBadgesProps) {
  return (
    <div class="badges">
      {intent && <span class="badge badge-intent">{titleCase(intent)}</span>}
      {sentiment && (
        <span class={`badge badge-sentiment badge-${sentiment}`}>
          {titleCase(sentiment)}
        </span>
      )}
      {priority && (
        <span class={`badge badge-priority badge-priority-${priority}`}>
          {titleCase(priority)} priority
        </span>
      )}
    </div>
  );
}
