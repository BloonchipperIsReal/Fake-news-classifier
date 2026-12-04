import re
import nltk
from nltk.tokenize import word_tokenize

def _ensure_tokenizer_data():
    """Ensure NLTK tokenizer resources are available."""
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
    ]
    for resource, package in resources:
        try:
            nltk.data.find(resource)
        except LookupError:
            nltk.download(package, quiet=True)

def preprocess_text(text: str) -> str:
    """
    The same preprocessing logic as in fakenews.ipynb:
    remove punctuation/digits, lowercase, tokenize and join.
    Note: the notebook calls lemmatize() but does not use its return value,
    so no actual lemmatization is performed there.
    """
    cleaned = re.sub(r"[^\w\s]+|[\d]+", "", str(text)).strip().lower()
    _ensure_tokenizer_data()
    tokens = word_tokenize(cleaned)
    return " ".join(tokens)
