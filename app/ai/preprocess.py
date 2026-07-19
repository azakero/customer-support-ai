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
    """
    return text.lower()

def remove_urls(text: str) -> str:
    """
    Remove URLs from text.
    """
    return re.sub(r"http\S+|www\S+", "", text)

def remove_mentions(text: str) -> str:
    """
    Remove Twitter mentions.
    """
    return re.sub(r"@\w+", "", text)

def remove_html_entities(text: str) -> str:
    """
    Convert HTML entities into normal characters.
    """
    return html.unescape(text)

def remove_punctuation(text: str) -> str:
    """
    Remove punctuation characters.
    """
    return text.translate(
        str.maketrans("", "", string.punctuation)
    )

def normalize_whitespace(text: str) -> str:
    """
    Replace multiple whitespace characters with a single space.
    """
    return " ".join(text.split())

def tokenize_text(text: str) -> list[str]:
    """
    Tokenize text into words using NLTK.
    """
    return word_tokenize(text)

def remove_stopwords(tokens: list[str]) -> list[str]:
    """
    Remove English stop words from a list of tokens.
    """
    return [token for token in tokens if token.lower() not in STOP_WORDS]

def stem_tokens(tokens: list[str]) -> list[str]:
    """
    Stem a list of tokens.
    """
    return [stemmer.stem(token) for token in tokens]

def lemmatize_tokens(tokens: list[str]) -> list[str]:
    """
    Lemmatize a list of tokens.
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
    if remove_stopwords_flag:
        tokens = remove_stopwords(tokens)

    if lemmatize_flag:
        tokens = lemmatize_tokens(tokens)

    return tokens
    