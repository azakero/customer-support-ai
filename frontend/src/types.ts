export interface Ticket {
  id: number;
  text: string;
  intent: string | null;
  intent_confidence: number | null;
  sentiment: string | null;
  sentiment_confidence: number | null;
  priority: string | null;
  priority_confidence: number | null;
  created_at: string;
}

export interface SearchResult {
  ticket_id: number;
  score: number;
  text: string;
  intent: string | null;
  sentiment: string | null;
  priority: string | null;
}

export interface SearchResponse {
  query: string;
  results: SearchResult[];
}

export interface TopPrediction {
  label: string;
  confidence: number;
}

export interface Prediction {
  label: string;
  confidence: number;
  top_predictions: TopPrediction[];
}

export interface RagSource {
  ticket_id: number;
  score: number;
}

export interface Analysis {
  text: string;
  intent: Prediction;
  sentiment: Prediction;
  priority: Prediction;
  similar_tickets: SearchResult[];
  answer: string;
  sources: RagSource[];
}

export interface RagResponse {
  query: string;
  answer: string;
  sources: RagSource[];
}
