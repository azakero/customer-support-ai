"""Shared text-cleaning helpers used before model inference.

These functions turn a raw support message into a clean, tokenized form.
Example pipeline: ``"@AppleSupport I've tried resetting my password &amp; it
still doesn't work! https://t.co/abc123"`` -> lowercase, strip the mention,
URL and HTML entity, tokenize into words, remove stop words, and lemmatize.
"""

import re
import html
import string
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.stem import WordNetLemmatizer

STOP_WORDS  = set(stopwords.words("english"))
stemmer     = PorterStemmer()
lemmatizer  = WordNetLemmatizer()

def lowercase_text(text: str) -> str:
    """
    Convert text to lowercase.

    Example: ``"My Card"`` -> ``"my card"``.
    """
    return text.lower()

def remove_urls(text: str) -> str:
    """
    Remove URLs from text.

    Example: ``"see https://t.co/abc now"`` -> ``"see  now"``.
    """
    return re.sub(r"http\S+|www\S+", "", text)

def remove_mentions(text: str) -> str:
    """
    Remove Twitter mentions.

    Example: ``"@AppleSupport help"`` -> ``" help"``.
    """
    return re.sub(r"@\w+", "", text)

def remove_html_entities(text: str) -> str:
    """
    Convert HTML entities into normal characters.

    Example: ``"can&#39;t &amp; won't"`` -> ``"can't & won't"``.
    """
    return html.unescape(text)

def remove_punctuation(text: str) -> str:
    """
    Remove punctuation characters.

    Example: ``"help! my card?"`` -> ``"help my card"``.
    """
    return text.translate(
        str.maketrans("", "", string.punctuation)
    )

def normalize_whitespace(text: str) -> str:
    """
    Replace multiple whitespace characters with a single space.

    Example: ``"  my   card "`` -> ``"my card"``.
    """
    return " ".join(text.split())

def tokenize_text(text: str) -> list[str]:
    """
    Tokenize text into words using NLTK.

    Example: ``"my card was stolen"`` -> ``["my", "card", "was", "stolen"]``.
    """
    return word_tokenize(text)

def remove_stopwords(tokens: list[str]) -> list[str]:
    """
    Remove English stop words from a list of tokens.

    Example: ``["my", "card", "was", "stolen"]`` -> ``["card", "stolen"]``.
    """
    return [token for token in tokens if token.lower() not in STOP_WORDS]

def stem_tokens(tokens: list[str]) -> list[str]:
    """
    Stem a list of tokens.

    Example: ``["charging", "cards"]`` -> ``["charg", "card"]``.
    """
    return [stemmer.stem(token) for token in tokens]

def lemmatize_tokens(tokens: list[str]) -> list[str]:
    """
    Lemmatize a list of tokens.

    Example: ``["was", "stolen", "cards"]`` -> ``["be", "steal", "cards"]``.
    """
    return [lemmatizer.lemmatize(token, pos="v")for token in tokens]

def clean_text(
    text: str,
    lowercase: bool = True,
    remove_urls_flag: bool = True,
    remove_mentions_flag: bool = True,
    remove_html_flag: bool = True,
    remove_punctuation_flag: bool = True,
    normalize_whitespace_flag: bool = True,
) -> str:
    """
    Apply configurable preprocessing steps.

    Example: ``clean_text("@help My card &amp; pin don't work!")`` ->
    ``"my card pin dont work"``.
    """

    if lowercase:
        text = lowercase_text(text)

    if remove_urls_flag:
        text = remove_urls(text)

    if remove_mentions_flag:
        text = remove_mentions(text)

    if remove_html_flag:
        text = remove_html_entities(text)

    if remove_punctuation_flag:
        text = remove_punctuation(text)

    if normalize_whitespace_flag:
        text = normalize_whitespace(text)

    return text

def process_tokens(
    tokens: list[str],
    remove_stopwords_flag: bool =True,
    lemmatize_flag: bool =True,
):
    """
    Optionally remove stop words and lemmatize a token list.

    Example: ``process_tokens(["my", "cards", "were", "stolen"])`` ->
    ``["card", "steal"]``.
    """
    if remove_stopwords_flag:
        tokens = remove_stopwords(tokens)

    if lemmatize_flag:
        tokens = lemmatize_tokens(tokens)

    return tokens
    