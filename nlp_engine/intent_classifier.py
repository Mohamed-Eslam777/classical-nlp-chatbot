"""TF-IDF + MultinomialNB + Cosine Similarity classical intent classifier."""

from __future__ import annotations

import json
from pathlib import Path
import pickle
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.naive_bayes import MultinomialNB

from nlp_engine.preprocessor import TextPreprocessor


class IntentClassifier:
    """Classical ML intent classifier combining MultinomialNB and Cosine Similarity.

    Vocabulary and model parameters are strictly fit on training patterns from
    ``intents.json`` to prevent data leakage.
    """

    def __init__(
        self,
        preprocessor: TextPreprocessor | None = None,
        confidence_threshold: float = 0.35,
        nb_alpha: float = 0.2,
        nb_weight: float = 0.55,
    ) -> None:
        self.preprocessor = preprocessor or TextPreprocessor()
        self.confidence_threshold = confidence_threshold
        self.nb_alpha = nb_alpha
        self.nb_weight = nb_weight
        self.cosine_weight = 1.0 - nb_weight

        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            lowercase=False,  # preprocessor already normalizes casing deterministically
            token_pattern=r"(?u)\b\w+\b",
        )
        self.classifier = MultinomialNB(alpha=self.nb_alpha)

        self.is_fitted = False
        self.classes_: list[str] = []
        self.train_texts_raw: list[str] = []
        self.train_texts_processed: list[str] = []
        self.train_labels: list[str] = []
        self.train_matrix: Any = None
        self.intent_metadata: dict[str, dict[str, Any]] = {}

    def fit_from_intents_file(self, intents_path: str | Path) -> dict[str, Any]:
        """Load intents JSON and fit vectorizer + classifier strictly on training data."""
        path = Path(intents_path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        intents = payload.get("intents", [])
        return self.fit(intents)

    def fit(self, intents: list[dict[str, Any]]) -> dict[str, Any]:
        """Fit TF-IDF vectorizer and MultinomialNB on intent training patterns."""
        train_raw: list[str] = []
        train_processed: list[str] = []
        train_labels: list[str] = []
        metadata: dict[str, dict[str, Any]] = {}

        for intent in intents:
            tag = intent["tag"]
            patterns = intent.get("patterns", [])
            metadata[tag] = {
                "description": intent.get("description", ""),
                "responses": intent.get("responses", []),
                "pattern_count": len(patterns),
            }
            for pattern in patterns:
                processed = self.preprocessor.preprocess_for_model(pattern)
                if not processed.strip():
                    continue
                train_raw.append(pattern)
                train_processed.append(processed)
                train_labels.append(tag)

        if not train_processed:
            raise ValueError("Cannot train IntentClassifier on empty training patterns.")

        self.train_texts_raw = train_raw
        self.train_texts_processed = train_processed
        self.train_labels = train_labels
        self.intent_metadata = metadata

        # Strictly fit TF-IDF vocabulary on training patterns only
        self.train_matrix = self.vectorizer.fit_transform(train_processed)
        self.classifier.fit(self.train_matrix, train_labels)
        self.classes_ = [str(c) for c in self.classifier.classes_]
        self.is_fitted = True

        return {
            "num_intents": len(metadata),
            "num_patterns": len(train_processed),
            "vocabulary_size": len(self.vectorizer.vocabulary_),
        }

    def predict(self, text: str, precomputed_model_text: str | None = None) -> dict[str, Any]:
        """Predict intent with NB probability, Cosine Similarity, and fallback threshold."""
        if not self.is_fitted:
            raise RuntimeError("IntentClassifier must be fitted before calling predict().")

        model_text = (
            precomputed_model_text
            if precomputed_model_text is not None
            else self.preprocessor.preprocess_for_model(text)
        )

        if not model_text.strip():
            return self._empty_prediction(model_text=model_text)

        query_vec = self.vectorizer.transform([model_text])
        if query_vec.nnz == 0:
            return self._empty_prediction(model_text=model_text)

        # 1. MultinomialNB class posterior probabilities
        nb_probs = self.classifier.predict_proba(query_vec)[0]

        # 2. Cosine similarity against every training pattern vector
        pattern_sims = cosine_similarity(query_vec, self.train_matrix)[0]

        class_max_sim: dict[str, float] = {cls: 0.0 for cls in self.classes_}
        class_best_pattern: dict[str, str] = {cls: "" for cls in self.classes_}
        for idx, label in enumerate(self.train_labels):
            sim = float(pattern_sims[idx])
            if sim > class_max_sim[label]:
                class_max_sim[label] = sim
                class_best_pattern[label] = self.train_texts_raw[idx]

        candidates: list[dict[str, Any]] = []
        for idx, cls in enumerate(self.classes_):
            nb_p = float(nb_probs[idx])
            cos_s = float(class_max_sim[cls])
            combined = self.nb_weight * nb_p + self.cosine_weight * cos_s
            candidates.append(
                {
                    "intent": cls,
                    "confidence": round(combined, 4),
                    "nb_probability": round(nb_p, 4),
                    "cosine_similarity": round(cos_s, 4),
                    "closest_pattern": class_best_pattern[cls],
                }
            )

        candidates.sort(key=lambda item: item["confidence"], reverse=True)
        top = candidates[0]
        raw_top_intent = top["intent"]
        top_confidence = top["confidence"]
        fallback_triggered = (
            top_confidence < self.confidence_threshold or raw_top_intent == "fallback"
        )
        final_intent = "fallback" if fallback_triggered else raw_top_intent

        # Extract active TF-IDF terms in query for UI inspection
        feature_names = self.vectorizer.get_feature_names_out()
        active_indices = query_vec.nonzero()[1]
        tfidf_terms = sorted(
            [
                {
                    "term": str(feature_names[i]),
                    "weight": round(float(query_vec[0, i]), 4),
                }
                for i in active_indices
            ],
            key=lambda item: item["weight"],
            reverse=True,
        )

        return {
            "predicted_intent": final_intent,
            "raw_top_intent": raw_top_intent,
            "confidence": round(top_confidence, 4),
            "threshold": self.confidence_threshold,
            "fallback_triggered": fallback_triggered,
            "nb_probability": top["nb_probability"],
            "cosine_similarity": top["cosine_similarity"],
            "closest_pattern": top["closest_pattern"],
            "top_candidates": candidates[:3],
            "active_tfidf_terms": tfidf_terms[:10],
            "model_text": model_text,
        }

    def _empty_prediction(self, model_text: str) -> dict[str, Any]:
        return {
            "predicted_intent": "fallback",
            "raw_top_intent": "fallback",
            "confidence": 0.0,
            "threshold": self.confidence_threshold,
            "fallback_triggered": True,
            "nb_probability": 0.0,
            "cosine_similarity": 0.0,
            "closest_pattern": None,
            "top_candidates": [
                {
                    "intent": "fallback",
                    "confidence": 0.0,
                    "nb_probability": 0.0,
                    "cosine_similarity": 0.0,
                    "closest_pattern": None,
                }
            ],
            "active_tfidf_terms": [],
            "model_text": model_text,
        }

    def get_response_template(self, intent_tag: str) -> str:
        """Return default static response template for ``intent_tag``."""
        meta = self.intent_metadata.get(intent_tag) or self.intent_metadata.get("fallback") or {}
        responses = meta.get("responses", [])
        if responses:
            return responses[0]
        return "I am sorry, I could not process that request. Could you rephrase your academic question?"

    def save_model(self, artifact_path: str | Path) -> None:
        """Serialize trained vectorizer and classifier strictly fit on training data."""
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted IntentClassifier.")
        path = Path(artifact_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "confidence_threshold": self.confidence_threshold,
            "nb_alpha": self.nb_alpha,
            "nb_weight": self.nb_weight,
            "vectorizer": self.vectorizer,
            "classifier": self.classifier,
            "classes_": self.classes_,
            "train_texts_raw": self.train_texts_raw,
            "train_texts_processed": self.train_texts_processed,
            "train_labels": self.train_labels,
            "train_matrix": self.train_matrix,
            "intent_metadata": self.intent_metadata,
        }
        with path.open("wb") as fh:
            pickle.dump(state, fh)

    @classmethod
    def load_model(
        cls,
        artifact_path: str | Path,
        preprocessor: TextPreprocessor | None = None,
    ) -> "IntentClassifier":
        """Load a previously fitted IntentClassifier from disk."""
        with Path(artifact_path).open("rb") as fh:
            state = pickle.load(fh)
        instance = cls(
            preprocessor=preprocessor,
            confidence_threshold=state["confidence_threshold"],
            nb_alpha=state["nb_alpha"],
            nb_weight=state["nb_weight"],
        )
        instance.vectorizer = state["vectorizer"]
        instance.classifier = state["classifier"]
        instance.classes_ = state["classes_"]
        instance.train_texts_raw = state["train_texts_raw"]
        instance.train_texts_processed = state["train_texts_processed"]
        instance.train_labels = state["train_labels"]
        instance.train_matrix = state["train_matrix"]
        instance.intent_metadata = state["intent_metadata"]
        instance.is_fitted = True
        return instance
