"""Preprocessing specific to the priority classifier.

Unlike intent, stop words are kept and punctuation is preserved, so urgent
signals such as "not working!!!" or "why?" are not lost.
"""

from app.ai.preprocess import clean_text, tokenize_text, process_tokens

def preprocess_for_priority(text: str) -> str:
    """
    Preprocess text for priority classification.

    Reuses the project's shared preprocessing pipeline.

    Example: ``preprocess_for_priority("My card was STOLEN!!")`` ->
    ``"my card be steal ! !"`` (stop words and punctuation kept).
    """

    text = clean_text(
        text,

        # Basic normalization
        lowercase=True,
        remove_urls_flag=True,
        remove_mentions_flag=True,
        remove_html_flag=True,
        normalize_whitespace_flag=True,

        # Keep punctuation because priority signals can include
        # things like "!" and question marks.
        remove_punctuation_flag=False,
    )

    tokens = tokenize_text(text)

    tokens = process_tokens(
        tokens,
        remove_stopwords_flag=False,
        lemmatize_flag=True,
    )

    return " ".join(tokens)