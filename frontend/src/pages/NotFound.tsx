import { Link } from "preact-router";

/** Fallback page for unknown routes. */
export function NotFound() {
  return (
    <div class="page not-found">
      <p class="eyebrow">404</p>
      <h1>Page not found</h1>
      <p class="muted">The page you asked for does not exist.</p>
      <Link class="button" href="/">
        Back to overview
      </Link>
    </div>
  );
}
