"""Comprehensive unit and integration tests for the Classical NLP Chatbot."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

from fastapi.testclient import TestClient
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import app
from nlp_engine.dialogue_dfa import DialogueDFA, DialogueState
from nlp_engine.intent_classifier import IntentClassifier
from nlp_engine.pipeline import ClassicalNLPPipeline
from nlp_engine.preprocessor import TextPreprocessor
from nlp_engine.regex_extractor import RegexExtractor
from nlp_engine.spell_corrector import SpellCorrector


@pytest.fixture(scope="module")
def pipeline() -> ClassicalNLPPipeline:
    return ClassicalNLPPipeline(data_dir=PROJECT_ROOT / "data")


class TestRegexExtractor:
    def test_extracts_all_entity_types_with_groups(self) -> None:
        extractor = RegexExtractor()
        text = "Student 1234567 (sara.ali@univ.edu.eg) asks about cs-101 and NLP302 exam on 14/01/2027."
        res = extractor.extract(text)

        codes = [c["value"] for c in res["entities"]["course_codes"]]
        assert codes == ["CS101", "NLP302"]
        assert res["entities"]["course_codes"][0]["groups"] == {"department": "CS", "number": "101"}

        assert len(res["entities"]["student_ids"]) == 1
        assert res["entities"]["student_ids"][0]["value"] == "1234567"

        assert len(res["entities"]["emails"]) == 1
        assert res["entities"]["emails"][0]["value"] == "sara.ali@univ.edu.eg"
        assert res["entities"]["emails"][0]["groups"]["domain"] == "univ.edu.eg"

        assert len(res["entities"]["dates"]) == 1
        assert res["entities"]["dates"][0]["groups"] == {"day": "14", "month": "01", "year": "2027"}

    def test_rejects_room_codes_and_invalid_dates_and_non7_ids(self) -> None:
        extractor = RegexExtractor()
        res = extractor.extract("Room C-101 on 31/02/2027 for ID 123456 or 12345678.")
        assert res["entities"]["course_codes"] == []
        assert res["entities"]["dates"] == []
        assert res["entities"]["student_ids"] == []

    def test_strict_anchored_validators(self) -> None:
        extractor = RegexExtractor()
        assert extractor.validate_strict("course_code", "BAS114")["valid"] is True
        assert extractor.validate_strict("course_code", "BAS114 extra")["valid"] is False
        assert extractor.validate_strict("student_id", "1234567")["valid"] is True
        assert extractor.validate_strict("student_id", "424197")["valid"] is False
        assert extractor.validate_strict("date", "25/01/2027")["valid"] is True
        assert extractor.validate_strict("email", "a.zaki@univ.edu.eg")["valid"] is True


class TestSpellCorrector:
    def test_med_dp_and_backtrace_classic_example(self) -> None:
        res = SpellCorrector.compute_med_with_backtrace("kitten", "sitting")
        assert res["distance"] == 3
        assert sum(step["cost"] for step in res["backtrace"]) == 3
        assert res["backtrace_path"][0] == [0, 0]
        assert res["backtrace_path"][-1] == [6, 7]

    def test_corrects_oov_within_distance_2_and_preserves_entities(self, pipeline: ClassicalNLPPipeline) -> None:
        res = pipeline.spell_corrector.correct_text(
            "What are the prerequsits for NLP302 exm schedul?",
            protected_values={"NLP302"},
        )
        corrections = {c["original"].lower(): c for c in res["corrections"]}
        assert corrections["prerequsits"]["corrected"] == "prerequisites"
        assert corrections["prerequsits"]["edit_distance"] == 2
        assert corrections["exm"]["corrected"] == "exam"
        assert corrections["exm"]["edit_distance"] == 1
        assert corrections["schedul"]["corrected"] == "schedule"
        assert corrections["schedul"]["edit_distance"] == 1
        assert "NLP302" in res["corrected_text"]

    def test_leaves_distant_oov_unchanged(self, pipeline: ClassicalNLPPipeline) -> None:
        res = pipeline.spell_corrector.correct_text("asdfghjkl")
        assert res["corrections"] == []
        assert "asdfghjkl" in res["oov_unchanged"]


class TestPreprocessor:
    def test_context_aware_stopword_filtering_keeps_negations_and_interrogatives(self) -> None:
        prep = TextPreprocessor()
        out = prep.preprocess("Why can't I not take CS101 with no prerequisites and never fail?")

        kept = set(out["filtered_tokens"])
        assert {"why", "not", "no", "never"}.issubset(kept)
        assert "with" in out["removed_stopwords"]
        assert "and" in out["removed_stopwords"]

        # Both lemmas and stems are produced
        assert len(out["lemmas"]) == len(out["filtered_tokens"])
        assert len(out["stems"]) == len(out["filtered_tokens"])

    def test_hyphen_handling_and_lemmatization_vs_stemming(self) -> None:
        prep = TextPreprocessor()
        out = prep.preprocess("How do students check add-drop deadlines and prerequisites?")
        assert "add" in out["filtered_tokens"]
        assert "drop" in out["filtered_tokens"]
        assert "prerequisite" in out["lemmas"]
        assert "prerequisit" in out["stems"]


class TestIntentClassifierAndDFA:
    def test_dataset_meets_size_requirements(self, pipeline: ClassicalNLPPipeline) -> None:
        assert len(pipeline.classifier.classes_) >= 15
        for tag, meta in pipeline.classifier.intent_metadata.items():
            assert meta["pattern_count"] >= 10, f"Intent {tag} has too few patterns"

    def test_unseen_paraphrases_and_fallback_threshold(self, pipeline: ClassicalNLPPipeline) -> None:
        pred_gpa = pipeline.classifier.predict("Tell me how grade point average gets computed")
        assert pred_gpa["predicted_intent"] == "gpa_calculation"
        assert pred_gpa["confidence"] >= 0.35

        pred_gibberish = pipeline.classifier.predict("zxqvbnm plmoknijb")
        assert pred_gibberish["predicted_intent"] == "fallback"
        assert pred_gibberish["fallback_triggered"] is True
        assert pred_gibberish["confidence"] < 0.35

    def test_formal_dfa_definition_and_multiturn_slot_filling(self, pipeline: ClassicalNLPPipeline) -> None:
        session = "test-multiturn-dfa"
        pipeline.reset_session(session)
        dfa_def = pipeline.get_session_dfa(session).formal_definition()
        assert set(dfa_def["Q"]) == {
            "START", "GREETING", "AWAITING_COURSE_CODE", "PROVIDING_INFO", "GOODBYE"
        }
        assert dfa_def["q0"] == "START"
        assert dfa_def["F"] == ["GOODBYE"]
        assert dfa_def["transition_count"] == len(dfa_def["Q"]) * len(dfa_def["Sigma"])

        # Turn 1: Missing course code -> AWAITING_COURSE_CODE
        t1 = pipeline.process_message("What are the prerequisites?", session_id=session)
        assert t1["nlp_trace"]["dfa_transition"]["previous_state"] == DialogueState.START.value
        assert t1["nlp_trace"]["dfa_transition"]["current_state"] == DialogueState.AWAITING_COURSE_CODE.value
        assert "Which course" in t1["reply"]

        # Turn 2: Supply course code -> PROVIDING_INFO with NLP302 prerequisites
        t2 = pipeline.process_message("NLP302", session_id=session)
        assert t2["nlp_trace"]["dfa_transition"]["previous_state"] == DialogueState.AWAITING_COURSE_CODE.value
        assert t2["nlp_trace"]["dfa_transition"]["current_state"] == DialogueState.PROVIDING_INFO.value
        assert "CS301" in t2["reply"]
        assert "BAS114" in t2["reply"]


class TestFastAPIEndpoints:
    def test_chat_and_health_and_courses_endpoints(self) -> None:
        client = TestClient(app)

        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["intents_count"] >= 15

        courses = client.get("/api/courses")
        assert courses.status_code == 200
        codes = {c["code"] for c in courses.json()["courses"]}
        assert {"CS101", "NLP302", "BAS114"}.issubset(codes)

        res = client.post(
            "/api/chat",
            json={
                "message": "What are the prerequsits for NLP302?",
                "session_id": "api-test-session",
            },
        )
        assert res.status_code == 200
        body = res.json()
        trace = body["nlp_trace"]

        # Verify all 5 required trace sections exist
        assert "extracted_entities" in trace
        assert "spell_corrections" in trace
        assert "preprocessing_steps" in trace
        assert "dfa_transition" in trace
        assert "intent_prediction" in trace

        assert trace["extracted_entities"]["course_codes"][0]["value"] == "NLP302"
        assert trace["spell_corrections"][0]["corrected"] == "prerequisites"
        assert trace["intent_prediction"]["predicted_intent"] == "prerequisite_check"
        assert len(trace["intent_prediction"]["top_candidates"]) == 3
        assert "CS301" in body["reply"]


class TestDeltaUniversityUpgrades:
    def test_delta_ai_courses_and_egyptian_policies(self, pipeline: ClassicalNLPPipeline) -> None:
        required_codes = {
            "AI301", "AI302", "AI305", "CS201", "CS204", "CS105", "BAS102", "BAS203"
        }
        assert required_codes.issubset(set(pipeline.courses.keys()))
        assert pipeline.courses["AI301"]["title"] == "Natural Language Processing"
        assert pipeline.courses["AI302"]["title"] == "Machine Learning"
        assert pipeline.courses["AI305"]["title"] == "Data Mining"

        att = pipeline.process_message("What is the attendance policy?", session_id="delta-policy")
        assert "75%" in att["reply"]

        gpa = pipeline.process_message("Explain the 4.0 grading scale", session_id="delta-policy")
        assert "4.00" in gpa["reply"]

        reg = pipeline.process_message("When is the add and drop deadline?", session_id="delta-policy")
        assert "Add/Drop" in reg["reply"]

    def test_med_backtrace_arrows_for_interactive_dp_matrix(self) -> None:
        res = SpellCorrector.compute_med_with_backtrace("prerequsits", "prerequisites")
        assert res["distance"] == 2
        arrows = res["backtrace_arrows"]
        assert arrows["0,0"]["arrow"] == "•"
        for i, j in res["backtrace_path"]:
            key = f"{i},{j}"
            assert key in arrows
            if (i, j) != (0, 0):
                assert arrows[key]["arrow"] in {"↖", "↑", "←"}

    def test_pos_tags_and_nltk_ngrams_in_trace(self, pipeline: ClassicalNLPPipeline) -> None:
        out = pipeline.process_message(
            "Check 3 credit prerequisites for AI302",
            session_id="delta-ngram-test",
        )
        prep = out["nlp_trace"]["preprocessing_steps"]
        assert "pos_tags" in prep
        assert "unigrams" in prep
        assert "bigrams" in prep
        assert prep["unigrams"] == prep["lemmas"]
        assert len(prep["bigrams"]) == max(0, len(prep["lemmas"]) - 1)
        assert all({"token", "lemma", "tag", "pos_group"}.issubset(item.keys()) for item in prep["pos_tags"])
        tags_by_tok = {item["token"]: item for item in prep["pos_tags"]}
        assert tags_by_tok["3"]["pos_group"] == "CD"

    def test_delta_ai_multiturn_dfa_and_upgraded_ui_routes(self) -> None:
        client = TestClient(app)
        home = client.get("/")
        assert home.status_code == 200
        assert "Delta University AI — Student Portal" in home.text
        assert "exportReportBtn" in home.text
        assert "themeToggleBtn" in home.text

        dfa_info = client.get("/api/dfa?session_id=ui-upgrade-session")
        assert dfa_info.status_code == 200
        assert dfa_info.json()["transition_count"] == 35

        t1 = client.post(
            "/api/chat",
            json={"message": "What are the prerequisites?", "session_id": "ui-upgrade-session"},
        )
        assert t1.status_code == 200
        assert t1.json()["nlp_trace"]["dfa_transition"]["current_state"] == "AWAITING_COURSE_CODE"

        t2 = client.post(
            "/api/chat",
            json={"message": "AI305", "session_id": "ui-upgrade-session"},
        )
        assert t2.status_code == 200
        body2 = t2.json()
        assert body2["nlp_trace"]["dfa_transition"]["current_state"] == "PROVIDING_INFO"
        assert "AI302" in body2["reply"]
        assert "CS201" in body2["reply"]



class TestBugFixes:
    def test_spell_corrector_keeps_valid_english_words(self, pipeline: ClassicalNLPPipeline) -> None:
        for word in ("paid", "lost", "fail", "name", "failed"):
            res = pipeline.spell_corrector.correct_text(word)
            assert res["corrected_text"] == word
            assert res["corrections"] == []

    def test_follow_up_reuses_last_course_code(self, pipeline: ClassicalNLPPipeline) -> None:
        session = "bug-follow-up"
        pipeline.reset_session(session)
        # No course mentioned yet: must still ask
        first = pipeline.process_message("when is the exam?", session_id=session)
        assert first["nlp_trace"]["dfa_transition"]["current_state"] == "AWAITING_COURSE_CODE"

        pipeline.reset_session(session)
        pipeline.process_message("Tell me about AI301", session_id=session)
        follow = pipeline.process_message("when is the exam?", session_id=session)
        assert follow["nlp_trace"]["dfa_transition"]["current_state"] == "PROVIDING_INFO"
        assert "AI301" in follow["reply"]
        assert "22/01/2027" in follow["reply"]

        # Goodbye ends the conversation, so the course is forgotten
        pipeline.process_message("goodbye", session_id=session)
        again = pipeline.process_message("when is the exam?", session_id=session)
        assert again["nlp_trace"]["dfa_transition"]["current_state"] == "AWAITING_COURSE_CODE"

    def test_course_code_with_space_for_known_departments_only(self, pipeline: ClassicalNLPPipeline) -> None:
        res = pipeline.process_message("when is the AI 301 exam", session_id="bug-spaced-code")
        assert res["nlp_trace"]["extracted_entities"]["course_codes"][0]["value"] == "AI301"
        assert "22/01/2027" in res["reply"]

        codes = pipeline.regex_extractor.extract("bas 114 in room 301, fee 500")["entities"]["course_codes"]
        assert [c["value"] for c in codes] == ["BAS114"]

    def test_course_title_maps_to_code(self, pipeline: ClassicalNLPPipeline) -> None:
        pipeline.reset_session("bug-title")
        res = pipeline.process_message("prerequisites for Machine Learning", session_id="bug-title")
        assert res["nlp_trace"]["extracted_entities"]["course_codes"][0]["value"] == "AI302"
        assert "BAS203" in res["reply"]
        assert "CS201" in res["reply"]

        # Code and title of the same course give a single answer block
        both = pipeline.process_message("who teaches BAS102 calculus", session_id="bug-title")
        assert both["reply"].count("Instructor:") == 1

    def test_starts_without_any_nltk_data(self) -> None:
        # Fresh interpreter: the corpora may already be loaded in this one
        script = (
            "import nltk\n"
            "nltk.data.path[:] = []\n"
            "nltk.download = lambda *args, **kwargs: False\n"
            "from nlp_engine.pipeline import ClassicalNLPPipeline\n"
            "bot = ClassicalNLPPipeline(data_dir='data')\n"
            "print(bot.process_message('prerequisites for AI301')['reply'])\n"
        )
        run = subprocess.run(
            [sys.executable, "-c", script], cwd=PROJECT_ROOT, capture_output=True, encoding="utf-8",
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        assert run.returncode == 0, run.stderr
        assert "CS301" in run.stdout

    def test_course_title_in_out_of_scope_question_is_ignored(self, pipeline: ClassicalNLPPipeline) -> None:
        session = "bug-title-scope"
        for message in ("how do I join the data mining club", "write a poem about machine learning"):
            pipeline.reset_session(session)
            res = pipeline.process_message(message, session_id=session)
            assert res["nlp_trace"]["intent_prediction"]["predicted_intent"] == "fallback"
            assert res["nlp_trace"]["extracted_entities"]["course_codes"] == []
            assert res["nlp_trace"]["dfa_transition"]["course_codes"] == []

        # Bare title reply to the slot-filling prompt
        pipeline.reset_session(session)
        pipeline.process_message("What are the prerequisites?", session_id=session)
        bare = pipeline.process_message("Data Mining", session_id=session)
        assert bare["nlp_trace"]["dfa_transition"]["course_codes"] == ["AI305"]
        assert "AI302" in bare["reply"]

        # "what about <title>" keeps the pending intent
        follow = pipeline.process_message("what about Machine Learning", session_id=session)
        assert follow["nlp_trace"]["dfa_transition"]["resolved_intent"] == "prerequisite_check"
        assert "BAS203" in follow["reply"]
