import { Link } from "preact-router";

const PIPELINE = [
  {
    step: "01",
    title: "Normalize",
    body: "Lowercase, strip noise, and remove stopwords through one shared preprocessing path.",
  },
  {
    step: "02",
    title: "Classify",
    body: "Calibrated TF-IDF models score intent, sentiment, and priority independently.",
  },
  {
    step: "03",
    title: "Retrieve",
    body: "Hosted embeddings find the closest historical tickets in Pinecone.",
  },
  {
    step: "04",
    title: "Answer",
    body: "Groq writes a grounded reply using only the retrieved context.",
  },
];

/** Landing page: pipeline overview, feature highlights, and free-tier wake-up note. */
export function Home() {
  return (
    <div class="page home-page">
      <section class="hero">
        <p class="eyebrow">AI customer support · portfolio demo</p>
        <h1>Turn raw support messages into clear next steps.</h1>
        <p class="lede">
          Classifiers triage intent, sentiment, and priority. Semantic search
          retrieves similar tickets. A grounded RAG answer explains what to do
          next — with its sources attached.
        </p>
        <div class="hero-actions">
          <Link class="button button-primary" href="/analyze">
            Analyze a message
          </Link>
          <Link class="button" href="/tickets">
            Browse demo tickets
          </Link>
        </div>
      </section>

      <section class="pipeline" aria-label="How the pipeline works">
        {PIPELINE.map((item) => (
          <article key={item.step} class="pipeline-step">
            <span class="pipeline-number">{item.step}</span>
            <h2>{item.title}</h2>
            <p>{item.body}</p>
          </article>
        ))}
      </section>

      <section class="grid-2">
        <article class="panel feature-card">
          <p class="eyebrow">Three signals</p>
          <h2>One message, three decisions</h2>
          <ul class="feature-list">
            <li>
              <strong>Intent</strong> — what the customer is asking for, across
              77 banking-support classes.
            </li>
            <li>
              <strong>Sentiment</strong> — negative, neutral, or positive, with
              calibrated confidence.
            </li>
            <li>
              <strong>Priority</strong> — how urgently a human should look at
              it.
            </li>
          </ul>
          <Link class="text-link" href="/analyze">
            Run the pipeline →
          </Link>
        </article>

        <article class="panel feature-card">
          <p class="eyebrow">Grounded by design</p>
          <h2>Answers cite their evidence</h2>
          <p class="muted">
            Retrieval happens before generation. If the nearest tickets are
            below the similarity threshold, the API says it does not have
            enough information instead of inventing an answer.
          </p>
          <Link class="text-link" href="/search">
            Try semantic search →
          </Link>
        </article>
      </section>

      <aside class="notice">
        <strong>Free-tier note:</strong> the hosted API sleeps after 15 minutes
        of inactivity, so the first request can take up to a minute to wake it.
        Classifiers and search then respond in well under a second.
      </aside>
    </div>
  );
}
