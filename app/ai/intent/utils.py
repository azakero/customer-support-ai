"""Preprocessing specific to the intent classifier."""

from app.ai.preprocess import (
    clean_text,
    tokenize_text,
    process_tokens,
)

def preprocess_for_intent(text: str) -> str:
    """Clean, tokenize, strip stop words, and lemmatize text for TF-IDF.

    Example: ``preprocess_for_intent("My card was stolen yesterday!")`` ->
    ``"card steal yesterday"``.
    """
    cleaned     = clean_text(text)
    tokens      = tokenize_text(cleaned)
    processed   = process_tokens(tokens)

    return " ".join(processed)