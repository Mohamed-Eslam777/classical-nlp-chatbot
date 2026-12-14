"""Formal Deterministic Finite Automaton (DFA) dialogue state manager."""

from __future__ import annotations

from enum import Enum
from typing import Any


class DialogueState(str, Enum):
    """Finite set of states Q for the academic assistant dialogue DFA."""

    START = "START"
    GREETING = "GREETING"
    AWAITING_COURSE_CODE = "AWAITING_COURSE_CODE"
    PROVIDING_INFO = "PROVIDING_INFO"
    GOODBYE = "GOODBYE"


class DialogueInputSymbol(str, Enum):
    """Finite input alphabet Sigma for the dialogue DFA."""

    INTENT_GREETING = "INTENT_GREETING"
    INTENT_GOODBYE = "INTENT_GOODBYE"
    INTENT_COURSE_QUERY_WITH_CODE = "INTENT_COURSE_QUERY_WITH_CODE"
    INTENT_COURSE_QUERY_NO_CODE = "INTENT_COURSE_QUERY_NO_CODE"
    PROVIDED_COURSE_CODE = "PROVIDED_COURSE_CODE"
    INTENT_GENERAL_INFO = "INTENT_GENERAL_INFO"
    INTENT_FALLBACK = "INTENT_FALLBACK"


class DialogueDFA:
    """Formal Deterministic Finite Automaton M = (Q, Sigma, delta, q0, F).

    Manages multi-turn academic dialogue flow deterministically, including
    slot-filling transitions into ``AWAITING_COURSE_CODE`` when a course-scoped
    query lacks a course code and resolving back into ``PROVIDING_INFO`` once
    the user supplies one.
    """

    COURSE_SCOPED_INTENTS: frozenset[str] = frozenset(
        {"prerequisite_check", "course_info", "exam_schedule", "office_hours"}
    )

    def __init__(self) -> None:
        # Formal 5-tuple M = (Q, Sigma, delta, q0, F)
        self.Q: frozenset[str] = frozenset(state.value for state in DialogueState)
        self.Sigma: frozenset[str] = frozenset(sym.value for sym in DialogueInputSymbol)
        self.q0: str = DialogueState.START.value
        self.F: frozenset[str] = frozenset({DialogueState.GOODBYE.value})
        self.delta: dict[tuple[str, str], str] = self._build_transition_table()

        # Mutable conversation context tracked per session
        self.current_state: str = self.q0
        self.pending_intent: str | None = None
        self.last_course_code: str | None = None
        self.history: list[dict[str, str]] = []

    @staticmethod
    def _build_transition_table() -> dict[tuple[str, str], str]:
        """Define total deterministic transition function delta: Q x Sigma -> Q."""
        S = DialogueState
        I = DialogueInputSymbol

        table: dict[tuple[str, str], str] = {
            # From START
            (S.START.value, I.INTENT_GREETING.value): S.GREETING.value,
            (S.START.value, I.INTENT_GOODBYE.value): S.GOODBYE.value,
            (S.START.value, I.INTENT_COURSE_QUERY_WITH_CODE.value): S.PROVIDING_INFO.value,
            (S.START.value, I.INTENT_COURSE_QUERY_NO_CODE.value): S.AWAITING_COURSE_CODE.value,
            (S.START.value, I.PROVIDED_COURSE_CODE.value): S.PROVIDING_INFO.value,
            (S.START.value, I.INTENT_GENERAL_INFO.value): S.PROVIDING_INFO.value,
            (S.START.value, I.INTENT_FALLBACK.value): S.START.value,

            # From GREETING
            (S.GREETING.value, I.INTENT_GREETING.value): S.GREETING.value,
            (S.GREETING.value, I.INTENT_GOODBYE.value): S.GOODBYE.value,
            (S.GREETING.value, I.INTENT_COURSE_QUERY_WITH_CODE.value): S.PROVIDING_INFO.value,
            (S.GREETING.value, I.INTENT_COURSE_QUERY_NO_CODE.value): S.AWAITING_COURSE_CODE.value,
            (S.GREETING.value, I.PROVIDED_COURSE_CODE.value): S.PROVIDING_INFO.value,
            (S.GREETING.value, I.INTENT_GENERAL_INFO.value): S.PROVIDING_INFO.value,
            (S.GREETING.value, I.INTENT_FALLBACK.value): S.GREETING.value,

            # From AWAITING_COURSE_CODE
            (S.AWAITING_COURSE_CODE.value, I.PROVIDED_COURSE_CODE.value): S.PROVIDING_INFO.value,
            (S.AWAITING_COURSE_CODE.value, I.INTENT_COURSE_QUERY_WITH_CODE.value): S.PROVIDING_INFO.value,
            (S.AWAITING_COURSE_CODE.value, I.INTENT_COURSE_QUERY_NO_CODE.value): S.AWAITING_COURSE_CODE.value,
            (S.AWAITING_COURSE_CODE.value, I.INTENT_GENERAL_INFO.value): S.PROVIDING_INFO.value,
            (S.AWAITING_COURSE_CODE.value, I.INTENT_GREETING.value): S.GREETING.value,
            (S.AWAITING_COURSE_CODE.value, I.INTENT_GOODBYE.value): S.GOODBYE.value,
            (S.AWAITING_COURSE_CODE.value, I.INTENT_FALLBACK.value): S.AWAITING_COURSE_CODE.value,

            # From PROVIDING_INFO
            (S.PROVIDING_INFO.value, I.INTENT_GREETING.value): S.GREETING.value,
            (S.PROVIDING_INFO.value, I.INTENT_GOODBYE.value): S.GOODBYE.value,
            (S.PROVIDING_INFO.value, I.INTENT_COURSE_QUERY_WITH_CODE.value): S.PROVIDING_INFO.value,
            (S.PROVIDING_INFO.value, I.INTENT_COURSE_QUERY_NO_CODE.value): S.AWAITING_COURSE_CODE.value,
            (S.PROVIDING_INFO.value, I.PROVIDED_COURSE_CODE.value): S.PROVIDING_INFO.value,
            (S.PROVIDING_INFO.value, I.INTENT_GENERAL_INFO.value): S.PROVIDING_INFO.value,
            (S.PROVIDING_INFO.value, I.INTENT_FALLBACK.value): S.PROVIDING_INFO.value,

            # From GOODBYE (allows clean restart on new query)
            (S.GOODBYE.value, I.INTENT_GREETING.value): S.GREETING.value,
            (S.GOODBYE.value, I.INTENT_GOODBYE.value): S.GOODBYE.value,
            (S.GOODBYE.value, I.INTENT_COURSE_QUERY_WITH_CODE.value): S.PROVIDING_INFO.value,
            (S.GOODBYE.value, I.INTENT_COURSE_QUERY_NO_CODE.value): S.AWAITING_COURSE_CODE.value,
            (S.GOODBYE.value, I.PROVIDED_COURSE_CODE.value): S.PROVIDING_INFO.value,
            (S.GOODBYE.value, I.INTENT_GENERAL_INFO.value): S.PROVIDING_INFO.value,
            (S.GOODBYE.value, I.INTENT_FALLBACK.value): S.GOODBYE.value,
        }
        return table

    def reset(self) -> None:
        """Reset DFA back to initial state q0 and clear slot memory."""
        self.current_state = self.q0
        self.pending_intent = None
        self.last_course_code = None
        self.history.clear()

    def classify_input_symbol(
        self,
        predicted_intent: str,
        course_codes: list[str],
        dates: list[str] | None = None,
        catalog_overview_requested: bool = False,
        is_bare_course_reply: bool = False,
    ) -> tuple[str, str]:
        """Map predicted intent + extracted entities into (input_symbol, resolved_intent).

        Handles slot-filling resolution when ``current_state == AWAITING_COURSE_CODE``
        and the user responds with a course code.
        """
        has_course = len(course_codes) > 0
        has_date = bool(dates)

        # If user is answering our course-code prompt with a course code
        if self.current_state == DialogueState.AWAITING_COURSE_CODE.value and has_course:
            if not is_bare_course_reply and predicted_intent in self.COURSE_SCOPED_INTENTS:
                return DialogueInputSymbol.INTENT_COURSE_QUERY_WITH_CODE.value, predicted_intent
            resolved = self.pending_intent or "course_info"
            return DialogueInputSymbol.PROVIDED_COURSE_CODE.value, resolved

        # Bare course code or follow-up ("NLP302" or "What about BAS114?")
        if has_course and (is_bare_course_reply or predicted_intent == "fallback"):
            resolved = self.pending_intent or "course_info"
            return DialogueInputSymbol.PROVIDED_COURSE_CODE.value, resolved

        if predicted_intent == "greetings":
            return DialogueInputSymbol.INTENT_GREETING.value, "greetings"

        if predicted_intent == "goodbye":
            return DialogueInputSymbol.INTENT_GOODBYE.value, "goodbye"

        if predicted_intent in self.COURSE_SCOPED_INTENTS:
            if has_course:
                return DialogueInputSymbol.INTENT_COURSE_QUERY_WITH_CODE.value, predicted_intent
            # Allow exam date queries ("exams on 14/01/2027") or catalog list ("which courses are offered")
            # to return direct general info without forcing a course code prompt
            if (predicted_intent == "exam_schedule" and has_date) or catalog_overview_requested:
                return DialogueInputSymbol.INTENT_GENERAL_INFO.value, predicted_intent
            # Follow-up ("when is the exam?"): the slot is filled from conversation
            # memory, so the input is equivalent to a query that names the course
            if self.last_course_code:
                return DialogueInputSymbol.INTENT_COURSE_QUERY_WITH_CODE.value, predicted_intent
            return DialogueInputSymbol.INTENT_COURSE_QUERY_NO_CODE.value, predicted_intent

        if predicted_intent == "fallback":
            return DialogueInputSymbol.INTENT_FALLBACK.value, "fallback"

        return DialogueInputSymbol.INTENT_GENERAL_INFO.value, predicted_intent

    def step(
        self,
        predicted_intent: str,
        course_codes: list[str],
        dates: list[str] | None = None,
        catalog_overview_requested: bool = False,
        is_bare_course_reply: bool = False,
    ) -> dict[str, Any]:
        """Execute one deterministic transition delta(q, sigma) -> q'."""
        previous_state = self.current_state
        input_symbol, resolved_intent = self.classify_input_symbol(
            predicted_intent=predicted_intent,
            course_codes=course_codes,
            dates=dates,
            catalog_overview_requested=catalog_overview_requested,
            is_bare_course_reply=is_bare_course_reply,
        )

        if (previous_state, input_symbol) not in self.delta:
            raise ValueError(
                f"Invalid DFA transition: ({previous_state}, {input_symbol})"
            )

        next_state = self.delta[(previous_state, input_symbol)]
        self.current_state = next_state

        # Courses this turn is about: named explicitly, else recalled from memory
        active_codes = list(course_codes)
        if (
            not active_codes
            and input_symbol == DialogueInputSymbol.INTENT_COURSE_QUERY_WITH_CODE.value
        ):
            active_codes = [self.last_course_code]

        if next_state == DialogueState.AWAITING_COURSE_CODE.value:
            if resolved_intent in self.COURSE_SCOPED_INTENTS:
                self.pending_intent = resolved_intent
        elif next_state == DialogueState.PROVIDING_INFO.value:
            if course_codes:
                self.last_course_code = course_codes[0]
            if resolved_intent in self.COURSE_SCOPED_INTENTS:
                self.pending_intent = resolved_intent
            else:
                self.pending_intent = None
        elif next_state in (DialogueState.START.value, DialogueState.GOODBYE.value):
            self.pending_intent = None
            # A finished conversation forgets its course
            self.last_course_code = None

        transition_record = {
            "previous_state": previous_state,
            "input_symbol": input_symbol,
            "current_state": next_state,
            "notation": f"{previous_state} -> {input_symbol} -> {next_state}",
            "resolved_intent": resolved_intent,
            "pending_intent": self.pending_intent,
            "course_codes": active_codes,
            "is_accepting_state": next_state in self.F,
        }
        self.history.append(
            {
                "from": previous_state,
                "symbol": input_symbol,
                "to": next_state,
            }
        )
        return transition_record

    def formal_definition(self) -> dict[str, Any]:
        """Return formal 5-tuple (Q, Sigma, delta, q0, F) for inspection/UI."""
        transitions_list = [
            {"from": state, "symbol": sym, "to": dest}
            for (state, sym), dest in sorted(self.delta.items())
        ]
        return {
            "Q": sorted(self.Q),
            "Sigma": sorted(self.Sigma),
            "q0": self.q0,
            "F": sorted(self.F),
            "current_state": self.current_state,
            "transition_count": len(self.delta),
            "delta": transitions_list,
        }
