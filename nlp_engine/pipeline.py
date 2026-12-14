"""End-to-end Classical NLP Chatbot Pipeline orchestrator."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
from typing import Any

from nlp_engine.dialogue_dfa import DialogueDFA, DialogueState
from nlp_engine.intent_classifier import IntentClassifier
from nlp_engine.preprocessor import TextPreprocessor
from nlp_engine.regex_extractor import RegexExtractor
from nlp_engine.spell_corrector import SpellCorrector


class ClassicalNLPPipeline:
    """Coordinates Regex extraction, MED spell correction, text preprocessing,
    TF-IDF + MultinomialNB + Cosine Similarity classification, and DFA dialogue
    state management with full trace observability.
    """

    FILLER_COURSE_REPLY_TOKENS = frozenset(
        {
            "ent_course_code",
            "course",
            "code",
            "please",
            "check",
            "tell",
            "what",
            "how",
            "want",
            "need",
            "know",
            "one",
            "mean",
            "try",
            "thanks",
            "thank",
        }
    )

    CATALOG_OVERVIEW_RE = re.compile(
        r"\b(all\s+courses|list\s+courses|available\s+courses|courses\s+(?:are\s+)?offered|catalog|what\s+courses)\b",
        re.IGNORECASE,
    )

    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir)
        self.intents_path = self.data_dir / "intents.json"
        self.courses_path = self.data_dir / "courses.json"
        self.vocab_path = self.data_dir / "vocabulary.txt"

        self.courses: dict[str, dict[str, Any]] = {}
        self.course_list: list[dict[str, Any]] = []
        self._load_courses()

        departments = {re.match(r"[A-Z]+", code).group() for code in self.courses}
        self.regex_extractor = RegexExtractor(
            departments=departments,
            course_titles={code: c["title"] for code, c in self.courses.items()},
        )
        self.preprocessor = TextPreprocessor(auto_download_nltk=True)
        self.classifier = IntentClassifier(
            preprocessor=self.preprocessor,
            confidence_threshold=0.35,
        )
        self.classifier.fit_from_intents_file(self.intents_path)

        word_freqs = self._compute_domain_frequencies()
        self.spell_corrector = SpellCorrector.from_file(
            self.vocab_path,
            word_frequencies=word_freqs,
            max_distance=2,
        )
        self.spell_corrector.add_words(list(word_freqs.keys()), weight=1)

        # Session-keyed DFA state machines
        self.sessions: dict[str, DialogueDFA] = {}

    def _load_courses(self) -> None:
        raw_courses = json.loads(self.courses_path.read_text(encoding="utf-8"))
        self.course_list = raw_courses
        self.courses = {c["code"].upper(): c for c in raw_courses}

    def _compute_domain_frequencies(self) -> dict[str, int]:
        """Count alphabetic word frequencies across intents and courses for MED tie-breaking."""
        counts: Counter[str] = Counter()
        intents_data = json.loads(self.intents_path.read_text(encoding="utf-8"))
        for intent in intents_data.get("intents", []):
            if intent.get("tag") == "fallback":
                continue
            for pattern in intent.get("patterns", []):
                for word in re.findall(r"[A-Za-z]+", pattern.lower()):
                    if not re.match(r"^[a-z]{2,4}\d{3}$", word):
                        counts[word] += 2

        for course in self.course_list:
            text_blob = " ".join(
                [
                    course.get("title", ""),
                    course.get("department", ""),
                    course.get("description", ""),
                ]
            )
            for word in re.findall(r"[A-Za-z]+", text_blob.lower()):
                counts[word] += 1
        return dict(counts)

    def get_session_dfa(self, session_id: str) -> DialogueDFA:
        if session_id not in self.sessions:
            self.sessions[session_id] = DialogueDFA()
        return self.sessions[session_id]

    def reset_session(self, session_id: str) -> dict[str, Any]:
        dfa = self.get_session_dfa(session_id)
        dfa.reset()
        return dfa.formal_definition()

    def process_message(self, user_message: str, session_id: str = "default") -> dict[str, Any]:
        """Execute all 5 Classical NLP stages and return bot reply + full nlp_trace."""
        raw_text = (user_message or "").strip()
        dfa = self.get_session_dfa(session_id)

        # Stage 1: Regex Entity Extraction
        regex_result = self.regex_extractor.extract(raw_text)
        cleaned_text = regex_result["cleaned_text"]

        # Recompute spans in cleaned_text coordinates so email/date/course spans are protected
        cleaned_regex = self.regex_extractor.extract(cleaned_text)
        protected_spans = [
            (m["start"], m["end"]) for m in cleaned_regex["matches"]
        ]
        protected_values = {
            m["value"] for m in cleaned_regex["matches"]
        } | {
            m["raw_match"] for m in cleaned_regex["matches"]
        }

        # Stage 2: Levenshtein Minimum Edit Distance Spell Correction
        spell_result = self.spell_corrector.correct_text(
            cleaned_text,
            protected_spans=protected_spans,
            protected_values=protected_values,
        )
        corrected_text = spell_result["corrected_text"]

        # Course titles -> codes (after spell correction, so typos are caught too)
        titled_text, title_entities = self.regex_extractor.replace_course_titles(
            corrected_text,
            {c["value"] for c in regex_result["entities"]["course_codes"]},
        )

        # Stages 3 + 4: Preprocessing and Intent Classification
        prep_result, intent_result, course_codes, is_bare_course_reply = self._analyze(titled_text)

        # A title only names a course when the question is about courses, or when
        # it is the whole message ("Data Mining", "what about calculus?")
        if (
            title_entities
            and not is_bare_course_reply
            and intent_result["predicted_intent"] not in DialogueDFA.COURSE_SCOPED_INTENTS
        ):
            title_entities = []
            prep_result, intent_result, course_codes, is_bare_course_reply = self._analyze(
                corrected_text
            )

        regex_result["entities"]["course_codes"].extend(title_entities)
        regex_result["matches"].extend(title_entities)

        # Stage 5: DFA State Transition
        dates = [item["value"] for item in regex_result["entities"]["dates"]]
        catalog_overview_requested = bool(self.CATALOG_OVERVIEW_RE.search(corrected_text))

        dfa_transition = dfa.step(
            predicted_intent=intent_result["predicted_intent"],
            course_codes=course_codes,
            dates=dates,
            catalog_overview_requested=catalog_overview_requested,
            is_bare_course_reply=is_bare_course_reply,
        )

        # Stage 6: Deterministic Academic Response Generation
        reply = self._generate_response(
            dfa_transition=dfa_transition,
            regex_entities=regex_result["entities"],
            corrected_text=corrected_text,
            catalog_overview_requested=catalog_overview_requested,
        )

        nlp_trace = {
            "raw_input": raw_text,
            "cleaned_text": cleaned_text,
            "corrected_text": corrected_text,
            "extracted_entities": regex_result["entities"],
            "entity_matches": regex_result["matches"],
            "spell_corrections": spell_result["corrections"],
            "oov_unchanged": spell_result["oov_unchanged"],
            "preprocessing_steps": {
                "normalized_input": prep_result["normalized_input"],
                "raw_tokens": prep_result["raw_tokens"],
                "normalized_tokens": prep_result["normalized_tokens"],
                "filtered_tokens": prep_result["filtered_tokens"],
                "removed_stopwords": prep_result["removed_stopwords"],
                "preserved_context_tokens": prep_result["preserved_context_tokens"],
                "pos_tags": prep_result["pos_tags"],
                "lemmas": prep_result["lemmas"],
                "stems": prep_result["stems"],
                "unigrams": prep_result["unigrams"],
                "bigrams": prep_result["bigrams"],
                "bigram_tuples": prep_result["bigram_tuples"],
                "processed_text": prep_result["processed_text"],
                "stemmed_text": prep_result["stemmed_text"],
                "model_text": prep_result["model_text"],
            },
            "dfa_transition": dfa_transition,
            "intent_prediction": intent_result,
        }

        return {
            "session_id": session_id,
            "reply": reply,
            "nlp_trace": nlp_trace,
        }

    def _analyze(self, text: str) -> tuple[dict[str, Any], dict[str, Any], list[str], bool]:
        """Preprocess and classify ``text``.

        Returns (preprocessing result, intent result, course codes, is bare course reply).
        """
        prep_result = self.preprocessor.preprocess(text)
        intent_result = self.classifier.predict(
            text,
            precomputed_model_text=prep_result["model_text"],
        )
        # Unique codes in the order the user mentioned them
        course_codes = list(
            dict.fromkeys(
                item["value"]
                for item in self.regex_extractor.extract(text)["entities"]["course_codes"]
            )
        )
        is_bare_course_reply = bool(course_codes) and all(
            tok in self.FILLER_COURSE_REPLY_TOKENS for tok in prep_result["model_text"].split()
        )
        return prep_result, intent_result, course_codes, is_bare_course_reply

    def _generate_response(
        self,
        dfa_transition: dict[str, Any],
        regex_entities: dict[str, list[dict[str, Any]]],
        corrected_text: str,
        catalog_overview_requested: bool,
    ) -> str:
        state = dfa_transition["current_state"]
        resolved_intent = dfa_transition["resolved_intent"]
        course_codes = dfa_transition["course_codes"]
        student_ids = [s["value"] for s in regex_entities.get("student_ids", [])]
        emails = [e["value"] for e in regex_entities.get("emails", [])]
        dates = [d["value"] for d in regex_entities.get("dates", [])]

        # Build optional entity acknowledgement prefix for IDs/emails when helpful
        context_notes: list[str] = []
        if student_ids:
            context_notes.append(f"Student ID {student_ids[0]}")
        if emails:
            context_notes.append(f"email {emails[0]}")
        context_prefix = f"[Noted {', '.join(context_notes)}] " if context_notes else ""

        if state == DialogueState.AWAITING_COURSE_CODE.value:
            prompt_map = {
                "prerequisite_check": "Which course would you like me to check prerequisites for?",
                "course_info": "Which course would you like detailed information about?",
                "exam_schedule": "Which course's final exam schedule would you like to check?",
                "office_hours": "Which course's instructor office hours are you looking for?",
            }
            question = prompt_map.get(
                dfa_transition.get("pending_intent") or resolved_intent,
                "Which course are you asking about?",
            )
            sample_codes = ", ".join(list(self.courses.keys())[:6])
            return (
                f"{context_prefix}{question} Please reply with a course code "
                f"(for example: {sample_codes}, AI301, or NLP302)."
            )

        if resolved_intent == "course_info" and catalog_overview_requested and not course_codes:
            summaries = [
                f"- **{c['code']}**: {c['title']} ({c['credits']} cr, {c['department']})"
                for c in self.course_list
            ]
            return (
                f"{context_prefix}Here is the Delta University Faculty of AI Course Catalog ({len(self.course_list)} courses):\n"
                + "\n".join(summaries)
                + "\nAsk about any specific code (e.g., AI301, AI302, CS201, or NLP302) for syllabus, prerequisites, or exam details."
            )

        if resolved_intent == "exam_schedule" and dates and not course_codes:
            target_date = dates[0]
            matching = [c for c in self.course_list if c["exam_date"] == target_date]
            if matching:
                lines = [
                    f"- **{c['code']} ({c['title']})**: {c['exam_time']} in {c['exam_hall']} (Instructor: {c['instructor']})"
                    for c in matching
                ]
                return f"{context_prefix}Examinations scheduled on **{target_date}**:\n" + "\n".join(lines)
            available_dates = ", ".join(sorted({c["exam_date"] for c in self.course_list}))
            return (
                f"{context_prefix}No examinations are scheduled on **{target_date}** in the catalog. "
                f"Active exam dates are: {available_dates}."
            )

        if course_codes and resolved_intent in DialogueDFA.COURSE_SCOPED_INTENTS:
            return context_prefix + self._format_course_response(resolved_intent, course_codes)

        if resolved_intent == "contact_support" and (student_ids or emails):
            base = self.classifier.get_response_template("contact_support")
            return (
                f"{context_prefix}I have logged your reference details for support routing. {base}"
            )

        return context_prefix + self.classifier.get_response_template(resolved_intent)

    def _format_course_response(self, intent: str, course_codes: list[str]) -> str:
        blocks: list[str] = []
        for code in course_codes:
            course = self.courses.get(code.upper())
            if not course:
                available = ", ".join(self.courses.keys())
                blocks.append(
                    f"Course **{code}** was not found in the university catalog. "
                    f"Available course codes: {available}."
                )
                continue

            if intent == "prerequisite_check":
                prereqs = course["prerequisites"]
                if not prereqs:
                    blocks.append(
                        f"**{course['code']} — {course['title']}** has **no prerequisites**. "
                        f"First-year and eligible students may enroll directly ({course['credits']} credit hours)."
                    )
                else:
                    prereq_details = []
                    for p in prereqs:
                        p_course = self.courses.get(p)
                        label = f"{p} ({p_course['title']})" if p_course else p
                        prereq_details.append(label)
                    blocks.append(
                        f"To enroll in **{course['code']} — {course['title']}**, you must first complete: "
                        + ", ".join(prereq_details)
                        + "."
                    )
            elif intent == "exam_schedule":
                blocks.append(
                    f"**{course['code']} ({course['title']}) Final Exam**: "
                    f"**{course['exam_date']}** at **{course['exam_time']}** in **{course['exam_hall']}** "
                    f"(Instructor: {course['instructor']})."
                )
            elif intent == "office_hours":
                blocks.append(
                    f"**{course['code']} ({course['title']}) Office Hours**: "
                    f"{course['instructor']} holds office hours on **{course['office_hours']}** "
                    f"at **{course['office_location']}** (Email: {course['instructor_email']})."
                )
            else:  # course_info
                prereq_str = ", ".join(course["prerequisites"]) if course["prerequisites"] else "None"
                blocks.append(
                    f"**{course['code']} — {course['title']}** ({course['department']}, {course['credits']} credits)\n"
                    f"• **Instructor:** {course['instructor']} ({course['instructor_email']})\n"
                    f"• **Lecture Schedule:** {course['schedule']}\n"
                    f"• **Prerequisites:** {prereq_str}\n"
                    f"• **Final Exam:** {course['exam_date']} ({course['exam_time']}, {course['exam_hall']})\n"
                    f"• **Syllabus Overview:** {course['description']}"
                )
        return "\n\n".join(blocks)
