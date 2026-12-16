# Classical NLP Student Support Chatbot

> **Note:** This is an unofficial student project for a university NLP course. It is not affiliated with or endorsed by any university. All courses, instructors, emails and policies are sample data.

A chatbot that answers questions about courses, exams and university policies using classical NLP, with no large language model. A side panel shows each processing step.

## Features
- Finds course codes, student IDs, emails and dates with regular expressions
- Fixes spelling with edit distance
- Detects intent with TF-IDF, Naive Bayes and cosine similarity
- Asks for a missing course code and remembers it, using a finite state machine
- 18 intents and 12 sample courses

## Tech stack
- Python, FastAPI
- NLTK, scikit-learn
- HTML, CSS, JavaScript

## How to run
```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app:app --reload --port 8000
```
Open http://127.0.0.1:8000. NLTK data is downloaded on the first run if it is missing.

Run the tests:
```bash
pytest -v
```

## Project layout
- `app.py`: API server
- `nlp_engine/`: processing steps
- `data/`: intents, courses and vocabulary
- `static/`: web interface
- `tests/`: tests
