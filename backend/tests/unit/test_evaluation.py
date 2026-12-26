"""The measurements are only worth something if the scoring is right."""

from collections import Counter

import pytest
from pydantic import ValidationError

from evaluation.documents import DOCUMENTS
from evaluation.questions import (
    Kind,
    Part,
    Question,
    likely_range,
    load_questions,
    mean_reciprocal_rank,
    position,
)


def question(*facts: str) -> Question:
    return Question(
        id="q",
        split="tune",
        kind=Kind.WORDS,
        document="radon",
        question="How heavy?",
        evidence=["weighs 14 kg"],
        facts=list(facts),
    )


@pytest.mark.parametrize(
    ("fact", "answer", "expected"),
    [
        ("14", "It weighs 14 kg.", True),
        ("14", "It is 14.", True),
        ("4", "It weighs 14 kg.", False),
        ("4", "It weighs 4.5 kg.", False),
        ("5", "It weighs 4.5 kg.", False),
        ("4|four", "About FOUR hours", True),
        ("two years", "every two\nyears", True),
        ("no", "I do not know", False),
        ("4.3.2.1/reset", "Open 4.3.2.1/reset.", True),
    ],
)
def test_facts_are_matched_as_whole_words(fact: str, answer: str, expected: bool) -> None:
    assert question(fact).has_facts(answer) is expected


def test_every_fact_is_needed() -> None:
    assert question("10", "20").has_facts("10 to 20%")
    assert not question("10", "20").has_facts("up to 20%")


def test_evidence_may_be_in_the_heading() -> None:
    assert question("x").found_at([("Yes.", None), ("It weighs\n14 kg.", None)]) == 2
    assert question("x").found_at([("Yes.", "Pump weighs 14 kg")]) == 1
    assert question("x").found_at([("It weighs 15 kg.", "Weight")]) is None


def test_a_combined_question_needs_all_of_its_parts() -> None:
    also = [Part(document="radon", evidence=["painted blue"])]
    combined = question("x").model_copy(update={"kind": Kind.COMBINED, "also": also})
    weight, other, color = ("It weighs 14 kg.", None), ("Yes.", None), ("Painted blue.", None)
    assert combined.found_at([weight, other, color]) == 3
    assert combined.found_at([weight, other]) is None
    assert combined.found_at([]) is None


def test_positions_and_mean_reciprocal_rank() -> None:
    assert position([False, True, True]) == 2
    assert position([False]) is None
    assert mean_reciprocal_rank([1, 2, None, None]) == pytest.approx(0.375)
    assert mean_reciprocal_rank([]) == 0


def test_a_few_questions_prove_little() -> None:
    assert likely_range(17, 17) == pytest.approx((0.816, 1.0), abs=0.001)
    assert likely_range(50, 100) == pytest.approx((0.404, 0.596), abs=0.001)
    assert likely_range(0, 0) == (0, 1)


def test_the_question_set_is_complete_and_balanced() -> None:
    questions = load_questions()
    assert len({q.id for q in questions}) == len(questions) == 76
    assert {q.document for q in questions} == {d.name for d in DOCUMENTS}
    assert sum(not q.answerable for q in questions) == 20
    for kind in Kind:
        splits = Counter(q.split for q in questions if q.kind is kind)
        assert splits["tune"] == splits["check"]


def test_incomplete_questions_are_refused() -> None:
    complete = question("14").model_dump()
    changes: list[dict[str, object]] = [
        {"facts": []},
        {"kind": "unanswerable"},
        {"kind": "followup"},
        {"kind": "combined"},
        {"typo": 1},
    ]
    for change in changes:
        with pytest.raises(ValidationError):
            Question.model_validate(complete | change)
