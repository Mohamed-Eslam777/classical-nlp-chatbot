# Delta University Faculty of AI — Classical NLP Academic & Student Support Chatbot

> **Note:** This is an unofficial student project for a university NLP course. It is not affiliated with or endorsed by any university. All courses, instructors, emails and policies are sample data.

A complete, modular **Classical NLP Chatbot** web application built in pure Python with **FastAPI**, **NLTK**, and **scikit-learn** — with **zero external LLM APIs** — localized for the **Delta University Faculty of Artificial Intelligence** and paired with an interactive two-column **NLP Pipeline X-Ray** web interface.

---

## Architecture Overview

Every incoming user query flows deterministically through 5 classical NLP modules before generating a response grounded in the structured course catalog (`data/courses.json`) and policy repository (`data/intents.json`):

```text
Raw Input
   │
   ▼
1. RegexExtractor (nlp_engine/regex_extractor.py)
   ├─ Anchored patterns + named capturing groups
   ├─ Extracts: course codes (CS101, NLP302, BAS114), 7-digit Student IDs,
   │            emails, and DD/MM/YYYY calendar dates
   └─ Produces cleaned_text & protected spans
   │
   ▼
2. SpellCorrector (nlp_engine/spell_corrector.py)
   ├─ Pure O(nm) Levenshtein Minimum Edit Distance DP (ins=1, del=1, sub=1, match=0)
   ├─ Full DP matrix + backtracing alignment reconstruction
   └─ Corrects OOV words within edit distance <= 2 (skipping numbers & entities)
   │
   ▼
3. TextPreprocessor (nlp_engine/preprocessor.py)
   ├─ Contraction expansion + hyphen normalization + NLTK word_tokenize
   ├─ Context-Aware Stop-word Filtering (removes standard English stop words
   │  EXCEPT negations: not, no, never & interrogatives: who, what, where, when, why, how)
   ├─ Dual morphological reduction: POS-tagged WordNet Lemmatizer & Porter Stemmer
   └─ Syntactic POS tagging (`nltk.pos_tag`) + Unigrams & Bigrams (`nltk.ngrams`)
   │
   ▼
4. IntentClassifier (nlp_engine/intent_classifier.py)
   ├─ TF-IDF Vectorizer (1-2 n-grams, sublinear TF) fit strictly on training data
   ├─ Multinomial Naive Bayes + Max Cosine Similarity scoring
   └─ Confidence threshold (< 0.35 or zero-overlap OOV) triggers fallback
   │
   ▼
5. DialogueDFA (nlp_engine/dialogue_dfa.py)
   ├─ Formal 5-tuple M = (Q, Σ, δ, q₀, F)
   ├─ States Q = {START, GREETING, AWAITING_COURSE_CODE, PROVIDING_INFO, GOODBYE}
   └─ Multi-turn slot filling (e.g., "What are the prerequisites?" → AWAITING_COURSE_CODE
      → user replies "NLP302" → PROVIDING_INFO)
```

---

## Project Layout

```text
classical-nlp-chatbot/
├── app.py                        # FastAPI server & REST API endpoints
├── requirements.txt              # Python dependencies
├── README.md                     # Architecture & usage guide
├── data/
│   ├── intents.json              # 18 university support intents (10–13 patterns each)
│   ├── courses.json              # 12 structured university courses (CS101, NLP302, BAS114, ...)
│   └── vocabulary.txt            # Curated domain dictionary for MED spell correction
├── nlp_engine/
│   ├── __init__.py
│   ├── regex_extractor.py        # Anchored regex extraction & validation
│   ├── spell_corrector.py        # From-scratch Levenshtein DP + backtrace
│   ├── preprocessor.py           # Consistent tokenization, context-aware stop words, lemma/stem
│   ├── intent_classifier.py      # TF-IDF + MultinomialNB + Cosine Similarity
│   ├── dialogue_dfa.py           # Formal (Q, Σ, δ, q₀, F) dialogue state machine
│   └── pipeline.py               # End-to-end pipeline orchestrator & trace builder
├── static/
│   ├── index.html                # Two-column Chat + NLP Pipeline X-Ray UI
│   ├── styles.css                # Responsive academic studio theme
│   └── app.js                    # Interactive X-Ray visualizations & DP matrix renderer
└── tests/
    └── test_nlp_pipeline.py      # Unit & FastAPI integration test suite
```

---

## Running Locally

### 1. Create a virtual environment & install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Start the FastAPI server

```bash
uvicorn app:app --reload --port 8000
```

Open `http://127.0.0.1:8000` in your browser to use the chat UI and live **NLP Pipeline X-Ray**.

### 3. Run the automated test suite

```bash
pytest -v
```

---

## API Reference

- `POST /api/chat` — Body: `{"message": "...", "session_id": "..."}`
  Returns `reply` and `nlp_trace` containing:
  1. `extracted_entities`
  2. `spell_corrections` (with `edit_distance`, `backtrace`, `alignment`, and `dp_matrix`)
  3. `preprocessing_steps` (`raw_tokens`, `filtered_tokens`, `removed_stopwords`, `preserved_context_tokens`, `lemmas`, `stems`)
  4. `dfa_transition` (`previous_state`, `input_symbol`, `current_state`, `notation`, `pending_intent`)
  5. `intent_prediction` (`predicted_intent`, `confidence`, `nb_probability`, `cosine_similarity`, `top_candidates`)
- `GET /api/health` — Model readiness, intent count, vocabulary size, and threshold.
- `GET /api/courses` — Full structured course catalog.
- `GET /api/dfa?session_id=...` — Formal DFA `(Q, Σ, δ, q₀, F)` inspection.
- `POST /api/reset` — Reset dialogue session DFA back to `q₀ = START`.
