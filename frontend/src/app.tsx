import Router, { Route } from "preact-router";

import { Layout } from "./components/Layout";
import { Analyze } from "./pages/Analyze";
import { Home } from "./pages/Home";
import { NotFound } from "./pages/NotFound";
import { Search } from "./pages/Search";
import { TicketDetail } from "./pages/TicketDetail";
import { Tickets } from "./pages/Tickets";

/** Root SPA: wraps all pages in the layout and maps URL paths to page components. */
export function App() {
  return (
    <Layout>
      <Router>
        <Route path="/" component={Home} />
        <Route path="/tickets" component={Tickets} />
        <Route path="/tickets/:id" component={TicketDetail} />
        <Route path="/analyze" component={Analyze} />
        <Route path="/search" component={Search} />
        <Route default component={NotFound} />
      </Router>
    </Layout>
  );
}
