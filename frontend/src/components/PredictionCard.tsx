import type { Prediction } from "../types";
import { percent, titleCase } from "../format";

interface PredictionCardProps {
  title: string;
  prediction: Prediction;
}

/** Card showing one prediction: top label, confidence bar, and top-3 alternatives. */
export function PredictionCard({ title, prediction }: PredictionCardProps) {
  return (
    <article class="panel prediction-card">
      <header class="panel-head">
        <h2>{title}</h2>
        <span class="pill pill-accent">{percent(prediction.confidence)}</span>
      </header>

      <p class="prediction-label">{titleCase(prediction.label)}</p>

      <div
        class="confidence-track"
        role="img"
        aria-label={`${title} confidence ${percent(prediction.confidence)}`}
      >
        <span style={{ width: percent(prediction.confidence) }} />
      </div>

      <ul class="top-predictions">
        {prediction.top_predictions.slice(0, 3).map((item) => (
          <li key={item.label}>
            <span>{titleCase(item.label)}</span>
            <span class="muted">{percent(item.confidence)}</span>
          </li>
        ))}
      </ul>
    </article>
  );
}
