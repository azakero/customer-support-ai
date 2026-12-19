import type { ComponentChildren } from "preact";
import { Link } from "preact-router";

import { API_URL } from "../api";

const NAV_ITEMS = [
  { href: "/", label: "Overview" },
  { href: "/tickets", label: "Tickets" },
  { href: "/analyze", label: "Analyze" },
  { href: "/search", label: "Search" },
];

/** App shell: header nav, main content slot, and footer links (API docs + GitHub). */
export function Layout({ children }: { children: ComponentChildren }) {
  return (
    <div class="app-shell">
      <a class="skip-link" href="#main">
        Skip to content
      </a>

      <header class="site-header">
        <Link href="/" class="brand">
          <span class="brand-mark" aria-hidden="true">
            ◆
          </span>
          <span>Support Signal</span>
        </Link>

        <nav class="site-nav" aria-label="Main">
          {NAV_ITEMS.map((item) => (
            <Link key={item.href} href={item.href} activeClassName="active">
              {item.label}
            </Link>
          ))}
        </nav>
      </header>

      <main id="main">{children}</main>

      <footer class="site-footer">
        <p>FastAPI · Preact · Pinecone · Groq</p>
        <p>
          <a href={`${API_URL}/docs`} target="_blank" rel="noreferrer">
            API docs
          </a>
          <span aria-hidden="true"> · </span>
          <a
            href="https://github.com/azakero/customer-support-ai"
            target="_blank"
            rel="noreferrer"
          >
            GitHub
          </a>
        </p>
      </footer>
    </div>
  );
}
