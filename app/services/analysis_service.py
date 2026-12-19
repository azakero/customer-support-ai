"""Unified ticket analysis: predictions + similar tickets + RAG answer.

This is the orchestration layer behind ``POST /tickets/analyze``. It reuses
the same retrieval once for both the similar-tickets list and the RAG
context, so an analyze call performs a single embedding lookup.
"""

from app.ai.intent.predict import predict_intent
from app.ai.priority.predict import predict_priority
from app.ai.sentiment.predict import predict_sentiment
from app.services.rag_service import answer_from_matches
from app.services.ticket_service import search_similar_tickets


def _to_prediction(result: dict, field: str) -> dict:
    """Normalize a model result to the shared ``{label, confidence, ...}`` shape.

    Example: ``_to_prediction({"intent": "lost_or_stolen_card", "confidence":
    0.81, "top_predictions": [...]}, "intent")`` returns ``{"label":
    "lost_or_stolen_card", "confidence": 0.81, "top_predictions": [{"label":
    "lost_or_stolen_card", "confidence": 0.81}, ...]}``.
    """
    return {
        'label'             : result[field],
        'confidence'        : result['confidence'],
        'top_predictions'   : [
            {
                'label'         : prediction[field],
                'confidence'    : prediction['confidence'],
            }
            for prediction in result['top_predictions']
        ],
    }


def _format_match(match: dict) -> dict:
    """Turn one Pinecone match into the public search-result shape.

    Example output: ``{"ticket_id": 16, "score": 0.458, "text": "I received a
    notification...", "intent": "exchange_via_app", "sentiment": "negative",
    "priority": "medium"}``; missing metadata fields become None.
    """
    metadata = match['metadata']

    return {
        'ticket_id' : metadata['ticket_id'],
        'score'     : match['score'],
        'text'      : metadata['text'],
        'intent'    : metadata.get('intent'),
        'sentiment' : metadata.get('sentiment'),
        'priority'  : metadata.get('priority'),
    }


def analyze_ticket(
    text: str,
    top_k: int = 5,
    intent_model: str = 'svc',
    sentiment_model: str = 'svc',
    priority_model: str = 'svc',
) -> dict:
    """Run classifiers, retrieval, and RAG for one message without saving it.

    Example for "My card was stolen while I was traveling": returns ``{
    "text": "...", "intent": {"label": "lost_or_stolen_card", "confidence":
    0.81, "top_predictions": [...]}, "sentiment": {"label": "negative", ...},
    "priority": {"label": "high", ...}, "similar_tickets": [{"ticket_id": 16,
    "score": 0.458, ...}], "answer": "...", "sources": [{"ticket_id": 16,
    "score": 0.458}, ...]}``. Nothing is written to Postgres or Pinecone.
    """
    intent_result = predict_intent(text, model=intent_model)
    sentiment_result = predict_sentiment(text, model=sentiment_model)
    priority_result = predict_priority(text, model=priority_model)

    results = search_similar_tickets(query=text, top_k=top_k)
    matches = results['matches']

    rag_result = answer_from_matches(query=text, matches=matches)

    return {
        'text'              : text,
        'intent'            : _to_prediction(intent_result, 'intent'),
        'sentiment'         : _to_prediction(sentiment_result, 'sentiment'),
        'priority'          : _to_prediction(priority_result, 'priority'),
        'similar_tickets'   : [_format_match(match) for match in matches],
        'answer'            : rag_result['answer'],
        'sources'           : rag_result['sources'],
    }
