"""Consistent Classical NLP preprocessing pipeline for training and inference."""

from __future__ import annotations

import re
from typing import Any

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize
from nltk.util import ngrams


# Fallback English stop words in case NLTK corpus cannot be reached offline
_FALLBACK_STOPWORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your",
    "yours", "yourself", "yourselves", "he", "him", "his", "himself", "she",
    "her", "hers", "herself", "it", "its", "itself", "they", "them", "their",
    "theirs", "themselves", "this", "that", "these", "those", "am", "is", "are",
    "was", "were", "be", "been", "being", "have", "has", "had", "having", "do",
    "does", "did", "doing", "a", "an", "the", "and", "but", "if", "or",
    "because", "as", "until", "while", "of", "at", "by", "for", "with",
    "about", "against", "between", "into", "through", "during", "before",
    "after", "above", "below", "to", "from", "up", "down", "in", "out", "on",
    "off", "over", "under", "again", "further", "then", "once", "here", "there",
    "all", "any", "both", "each", "few", "more", "most", "other", "some",
    "such", "only", "own", "same", "so", "than", "too", "very", "s", "t",
    "can", "will", "just", "don", "should", "now", "d", "ll", "m", "o", "re",
    "ve", "y", "ain", "aren", "couldn", "didn", "doesn", "hadn", "hasn",
    "haven", "isn", "ma", "mightn", "mustn", "needn", "shan", "shouldn",
    "wasn", "weren", "won", "wouldn",
}


class TextPreprocessor:
    """Deterministic text preprocessor shared identically by training and inference.

    Pipeline stages:
      1. Contraction expansion & hyphen normalization
      2. Tokenization (NLTK ``word_tokenize`` with regex fallback)
      3. Normalization (lowercasing, punctuation stripping)
      4. Context-aware stop-word filtering (keeps negations & interrogatives)
      5. POS-aware WordNet Lemmatization AND Porter Stemming
    """

    NEGATIONS: frozenset[str] = frozenset({"not", "no", "never", "nor", "neither", "none"})
    INTERROGATIVES: frozenset[str] = frozenset(
        {"who", "what", "where", "when", "why", "how", "which", "whom", "whose"}
    )

    CONTRACTIONS: tuple[tuple[re.Pattern[str], str], ...] = (
        (re.compile(r"\bcan['’]t\b", re.IGNORECASE), "can not"),
        (re.compile(r"\bwon['’]t\b", re.IGNORECASE), "will not"),
        (re.compile(r"\bshan['’]t\b", re.IGNORECASE), "shall not"),
        (re.compile(r"\b([A-Za-z]+)n['’]t\b", re.IGNORECASE), r"\1 not"),
        (re.compile(r"\b([A-Za-z]+)['’]re\b", re.IGNORECASE), r"\1 are"),
        (re.compile(r"\b([A-Za-z]+)['’]ve\b", re.IGNORECASE), r"\1 have"),
        (re.compile(r"\b([A-Za-z]+)['’]ll\b", re.IGNORECASE), r"\1 will"),
        (re.compile(r"\b([A-Za-z]+)['’]m\b", re.IGNORECASE), r"\1 am"),
        (re.compile(r"\b([A-Za-z]+)['’]d\b", re.IGNORECASE), r"\1 would"),
        (re.compile(r"\b([A-Za-z]+)['’]s\b", re.IGNORECASE), r"\1"),
    )

    COURSE_HYPHEN_RE = re.compile(r"\b([A-Za-z]{2,4})-(\d{3})\b")
    WORD_HYPHEN_RE = re.compile(r"(?<=[A-Za-z])-(?=[A-Za-z])")
    PUNCT_ONLY_RE = re.compile(r"^[^\w]+$")
    STRIP_PUNCT_RE = re.compile(r"^[^\w]+|[^\w]+$")
    COURSE_TOKEN_RE = re.compile(r"^[a-z]{2,4}\d{3}$")
    STUDENT_ID_TOKEN_RE = re.compile(r"^\d{7}$")
    DATE_TOKEN_RE = re.compile(r"^(?:0[1-9]|[12]\d|3[01])/(?:0[1-9]|1[0-2])/(?:19|20)\d{2}$")
    EMAIL_TOKEN_RE = re.compile(r"^[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}$")

    def __init__(self, auto_download_nltk: bool = False) -> None:
        if auto_download_nltk:
            self.ensure_nltk_resources()

        self.lemmatizer = WordNetLemmatizer()
        self.stemmer = PorterStemmer()
        self.base_stopwords = self._load_stopwords()
        self.preserved_words = self.NEGATIONS | self.INTERROGATIVES
        self.effective_stopwords = self.base_stopwords - self.preserved_words

    @staticmethod
    def ensure_nltk_resources() -> None:
        """Download required NLTK corpora if missing locally."""
        resources = (
            ("tokenizers/punkt", "punkt"),
            ("tokenizers/punkt_tab", "punkt_tab"),
            ("corpora/stopwords", "stopwords"),
            ("corpora/wordnet", "wordnet"),
            ("corpora/omw-1.4", "omw-1.4"),
            ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger"),
            ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
        )
        for resource_path, package_name in resources:
            try:
                nltk.data.find(resource_path)
            except LookupError:
                try:
                    nltk.download(package_name, quiet=True)
                except Exception:
                    pass

    def _load_stopwords(self) -> set[str]:
        try:
            return set(stopwords.words("english"))
        except LookupError:
            return set(_FALLBACK_STOPWORDS)

    def normalize_text(self, text: str) -> str:
        """Normalize contractions and hyphens consistently before tokenization."""
        normalized = (text or "").strip()
        # Preserve course codes like CS-101 as CS101 before splitting word hyphens
        normalized = self.COURSE_HYPHEN_RE.sub(r"\1\2", normalized)
        for pattern, replacement in self.CONTRACTIONS:
            normalized = pattern.sub(replacement, normalized)
        normalized = self.WORD_HYPHEN_RE.sub(" ", normalized)
        return normalized

    def tokenize(self, text: str) -> list[str]:
        """Tokenize text using NLTK word_tokenize while keeping email tokens intact."""
        if not text:
            return []

        email_re = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
        tokens: list[str] = []
        cursor = 0
        for match in email_re.finditer(text):
            before = text[cursor:match.start()]
            if before.strip():
                tokens.extend(self._tokenize_segment(before))
            tokens.append(match.group(0))
            cursor = match.end()
        tail = text[cursor:]
        if tail.strip():
            tokens.extend(self._tokenize_segment(tail))
        return tokens

    @staticmethod
    def _tokenize_segment(segment: str) -> list[str]:
        try:
            return word_tokenize(segment)
        except LookupError:
            return re.findall(r"[A-Za-z0-9_./@-]+|[^\w\s]", segment)

    def _pos_tag_tokens(self, tokens: list[str]) -> list[tuple[str, str]]:
        if not tokens:
            return []
        try:
            return nltk.pos_tag(tokens)
        except LookupError:
            return [(tok, "NN") for tok in tokens]

    @staticmethod
    def _to_wordnet_pos(treebank_tag: str) -> str:
        # WordNet's POS constants written literally: reading wordnet.ADJ would load
        # the corpus and raise LookupError when it is not installed
        if treebank_tag.startswith("J"):
            return "a"  # adjective
        if treebank_tag.startswith("V"):
            return "v"  # verb
        if treebank_tag.startswith("R"):
            return "r"  # adverb
        return "n"  # noun

    def _lemmatize(self, token: str, treebank_tag: str) -> str:
        wn_pos = self._to_wordnet_pos(treebank_tag)
        try:
            return self.lemmatizer.lemmatize(token, pos=wn_pos)
        except LookupError:
            return token

    @staticmethod
    def _pos_group(treebank_tag: str) -> str:
        if treebank_tag.startswith("N"):
            return "NN"
        if treebank_tag.startswith("V"):
            return "VB"
        if treebank_tag.startswith("J"):
            return "JJ"
        if treebank_tag == "CD":
            return "CD"
        if treebank_tag.startswith("R"):
            return "RB"
        if treebank_tag.startswith("W"):
            return "WH"
        return "OTHER"

    def preprocess(self, text: str) -> dict[str, Any]:
        """Run the full preprocessing pipeline and return inspectable intermediate outputs."""
        normalized_input = self.normalize_text(text)
        raw_tokens = self.tokenize(normalized_input)

        normalized_tokens: list[str] = []
        for tok in raw_tokens:
            lowered = tok.lower()
            if self.PUNCT_ONLY_RE.match(lowered):
                continue
            cleaned = self.STRIP_PUNCT_RE.sub("", lowered)
            if cleaned:
                normalized_tokens.append(cleaned)

        # Tag full normalized sentence context before stop-word filtering
        full_tagged = self._pos_tag_tokens(normalized_tokens)

        filtered_tokens: list[str] = []
        tagged: list[tuple[str, str]] = []
        removed_stopwords: list[str] = []
        preserved_context_tokens: list[dict[str, str]] = []

        for tok, tag in full_tagged:
            if tok in self.effective_stopwords:
                removed_stopwords.append(tok)
                continue
            filtered_tokens.append(tok)
            tagged.append((tok, tag))
            if tok in self.NEGATIONS:
                preserved_context_tokens.append({"token": tok, "reason": "negation"})
            elif tok in self.INTERROGATIVES:
                preserved_context_tokens.append({"token": tok, "reason": "interrogative"})

        lemmas = [self._lemmatize(tok, tag) for tok, tag in tagged]
        stems = [self.stemmer.stem(tok) for tok in filtered_tokens]

        unigrams = [gram[0] for gram in ngrams(lemmas, 1)]
        bigram_tuples = [list(gram) for gram in ngrams(lemmas, 2)]
        bigrams = [" ".join(gram) for gram in bigram_tuples]

        model_tokens = [self._canonicalize_entity_token(lemma) for lemma in lemmas]

        pos_entries = [
            {
                "token": tok,
                "lemma": lemma,
                "tag": tag,
                "pos_group": self._pos_group(tag),
            }
            for (tok, tag), lemma in zip(tagged, lemmas)
        ]

        return {
            "normalized_input": normalized_input,
            "raw_tokens": raw_tokens,
            "normalized_tokens": normalized_tokens,
            "filtered_tokens": filtered_tokens,
            "removed_stopwords": removed_stopwords,
            "preserved_context_tokens": preserved_context_tokens,
            "pos_tags": pos_entries,
            "lemmas": lemmas,
            "stems": stems,
            "unigrams": unigrams,
            "bigrams": bigrams,
            "bigram_tuples": bigram_tuples,
            "processed_text": " ".join(lemmas),
            "stemmed_text": " ".join(stems),
            "model_text": " ".join(model_tokens),
        }

    def preprocess_for_model(self, text: str) -> str:
        """Return canonicalized lemmatized text used identically for training and inference."""
        return self.preprocess(text)["model_text"]

    def _canonicalize_entity_token(self, token: str) -> str:
        """Map specific entity instances to shared entity tags so TF-IDF generalizes."""
        if self.COURSE_TOKEN_RE.match(token):
            return "ent_course_code"
        if self.STUDENT_ID_TOKEN_RE.match(token):
            return "ent_student_id"
        if self.DATE_TOKEN_RE.match(token):
            return "ent_date"
        if self.EMAIL_TOKEN_RE.match(token):
            return "ent_email"
        return token
