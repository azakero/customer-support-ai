"""Preprocessing specific to the sentiment classifier.

Keeps ``!``, ``?`` and apostrophes because they carry sentiment signal
(for example "don't" or "really?!"), unlike the intent preprocessor which
strips all punctuation.
"""

import re

from app.ai.preprocess import (
    clean_text,
)

def preprocess_for_sentiment(text: str) -> str:
    """
    Clean text before TF-IDF vectorization.

    Example: ``preprocess_for_sentiment("I DON'T like this @app! http://x")``
    -> ``"i don't like this !"``.
    """
    # Convert to string and clean using the clean_text function
    text = str(text)
    
    # Apply preprocessing steps with appropriate flags
    text = clean_text(
        text,
        lowercase=True,
        remove_urls_flag=True,
        remove_mentions_flag=True,
        remove_html_flag=False,
        remove_punctuation_flag=False,
        normalize_whitespace_flag=True,
    )
    
    # Keep only letters, numbers, and basic punctuation (!?')
    text = re.sub(r"[^a-z0-9\s!?']", " ", text)
    
    # Normalize whitespace again after the regex substitution
    text = re.sub(r"\s+", " ", text).strip()
    
    return text