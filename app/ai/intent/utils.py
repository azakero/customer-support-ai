from app.ai.preprocess import (
    clean_text,
    tokenize_text,
    process_tokens,
)

def preprocess_for_intent(text: str) -> str:
    cleaned     = clean_text(text)
    tokens      = tokenize_text(cleaned)
    processed   = process_tokens(tokens)

    return " ".join(processed)