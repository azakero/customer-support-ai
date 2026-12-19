/** Format a 0..1 confidence as a rounded percent; missing values show a dash. */
export function percent(value: number | null | undefined): string {
  if (value === null || value === undefined) {
    return "—";
  }

  return `${Math.round(value * 100)}%`;
}

/** Format a Pinecone similarity score with three decimals, e.g. 0.632. */
export function score(value: number): string {
  return value.toFixed(3);
}

/** Convert snake_case labels to title case, e.g. "lost_or_stolen_card" -> "Lost Or Stolen Card". */
export function titleCase(value: string | null | undefined): string {
  if (!value) {
    return "—";
  }

  return value
    .replace(/_/g, " ")
    .replace(/\b\w/g, (character) => character.toUpperCase());
}

/** Format an ISO timestamp as a short local date, e.g. "Dec 19, 2026". */
export function formatDate(iso: string): string {
  const date = new Date(iso);

  if (Number.isNaN(date.getTime())) {
    return iso;
  }

  return date.toLocaleDateString(undefined, {
    year: "numeric",
    month: "short",
    day: "numeric",
  });
}

/** Shorten long ticket text to a preview, appending an ellipsis when cut. */
export function truncate(text: string, limit = 140): string {
  return text.length > limit ? `${text.slice(0, limit).trimEnd()}…` : text;
}
