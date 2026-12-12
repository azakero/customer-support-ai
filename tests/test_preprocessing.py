"""Unit tests for the shared preprocessing pipeline."""

from app.ai.intent.utils import preprocess_for_intent
from app.ai.preprocess import (
    clean_text,
    lemmatize_tokens,
    remove_stopwords,
    tokenize_text,
)
from app.ai.priority.utils import preprocess_for_priority
from app.ai.sentiment.utils import preprocess_for_sentiment


def test_clean_text_removes_urls_mentions_and_lowercases():
    result = clean_text("Check https://example.com @support HELLO WORLD!")

    assert "https" not in result
    assert "@support" not in result
    assert result == result.lower()
    assert "hello world" in result


def test_clean_text_can_preserve_punctuation():
    result = clean_text("Hello!!!", remove_punctuation_flag=False)

    assert result == "hello!!!"


def test_tokenize_text_splits_words():
    assert tokenize_text("I lost my card") == ["I", "lost", "my", "card"]


def test_remove_stopwords_drops_common_words():
    assert remove_stopwords(["I", "lost", "my", "card"]) == ["lost", "card"]


def test_lemmatize_tokens_reduces_inflected_forms():
    assert "lose" in lemmatize_tokens(["lost"])


def test_preprocess_for_intent_removes_stopwords_and_lemmatizes():
    result = preprocess_for_intent("I lost my card yesterday")

    assert result == "lose card yesterday"


def test_preprocess_for_sentiment_keeps_sentiment_punctuation():
    result = preprocess_for_sentiment("I LOVE this!!! @user https://x.com")

    assert "http" not in result
    assert "@user" not in result
    assert result == "i love this!!!"


def test_preprocess_for_priority_keeps_stopwords_and_punctuation():
    result = preprocess_for_priority("My card is not working!")

    assert "not" in result
    assert "!" in result
