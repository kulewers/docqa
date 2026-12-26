"""Measures search and answers. Usage, in `backend`:

uv run python -m evaluation search            seconds, always the same result
uv run python -m evaluation answers           asks the configured LLM about a minute of questions
"""

import argparse
import asyncio
import sys
from collections.abc import Sequence
from io import TextIOWrapper

from docqa.config import AnsweringSettings, Settings
from docqa.llm.providers import create_llm
from docqa.logging import configure_logging
from evaluation.pipeline import AnswerResult, Pipeline, open_pipeline
from evaluation.questions import (
    Kind,
    Question,
    likely_range,
    load_questions,
    mean_reciprocal_rank,
)


def rate(successes: int, total: int) -> str:
    low, high = likely_range(successes, total)
    return f"{successes}/{total} ({low:.0%}-{high:.0%})"


async def measure_search(pipeline: Pipeline, questions: Sequence[Question]) -> None:
    """Follow-ups are left out, because they are rewritten by the LLM before the search."""
    limit = AnsweringSettings().passages
    asked = [q for q in questions if q.answerable and q.kind is not Kind.FOLLOWUP]
    print(f"\nSearch: is a passage with the answer among the best {limit}?\n")
    kinds = [Kind.WORDS, Kind.MEANING, Kind.CODE, Kind.COMBINED, Kind.CHAINED]
    print(f"{'':10}" + "".join(f"{kind:>10}" for kind in kinds) + f"{'all':>20}{'MRR':>8}")
    missed: list[str] = []
    for name, retriever in pipeline.retrievers.items():
        positions = await pipeline.find(retriever, asked, limit)
        cells = ""
        for kind in kinds:
            of_kind = [p for q, p in zip(asked, positions, strict=True) if q.kind is kind]
            found = f"{sum(p is not None for p in of_kind)}/{len(of_kind)}"
            cells += f"{found:>10}"
        found = rate(sum(p is not None for p in positions), len(positions))
        print(f"{name:10}{cells}{found:>20}{mean_reciprocal_rank(positions):>8.2f}")
        missed += [
            f"  {name}: {q.id} {q.question}"
            for q, p in zip(asked, positions, strict=True)
            if p is None
        ]
    print("\nMissed:", *missed, sep="\n")


async def measure_answers(
    pipeline: Pipeline,
    questions: Sequence[Question],
    settings: AnsweringSettings,
    repeat: int,
    parallel: int,
) -> None:
    llm = create_llm(Settings().llm)
    slots = asyncio.Semaphore(parallel)

    async def ask(question: Question) -> AnswerResult:
        async with slots:
            return await pipeline.answer(llm, question, settings)

    try:
        results = await asyncio.gather(*(ask(q) for _ in range(repeat) for q in questions))
    finally:
        await llm.aclose()

    print(f"\nAnswers with {settings.search} search: {len(questions)} questions, {repeat} times\n")
    for kind in Kind:
        if of_kind := [r for r in results if r.question.kind is kind]:
            print(f"{kind:14}{rate(sum(r.correct for r in of_kind), len(of_kind)):>20}")
    good = [r for r in results if r.question.answerable]
    bad = [r for r in results if not r.question.answerable]
    counts = {
        "refused, but the answer is there": sum(not r.answered for r in good),
        "answered, but there is no answer": sum(r.answered for r in bad),
        "answered without the right passage": sum(
            r.answered and not r.cites_evidence for r in good
        ),
        "answered without the expected facts": sum(r.answered and not r.has_facts for r in good),
        "failed": sum(r.error is not None for r in results),
    }
    print()
    for label, count in counts.items():
        print(f"{label:40}{count}")
    again = sum(len(r.searches) > 1 for r in results)
    print(f"{'searched again':40}{again} of {len(results)}")
    seconds = sorted(r.seconds for r in results)
    print(f"{'typical time / slowest':40}{seconds[len(seconds) // 2]:.1f} s / {seconds[-1]:.1f} s")
    print("\nWrong:")
    for r in sorted(results, key=lambda r: r.question.id):
        if not r.correct:
            print(f"  {r.question.id} {r.question.question}")
            print(f"    searched for: {r.searches}")
            print(f"    quoted: {r.quotes}")
            print(f"    {r.error or r.text[:300]}")


async def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m evaluation")
    parser.add_argument("what", choices=["search", "answers"])
    parser.add_argument("--split", choices=["tune", "check", "all"], default="all")
    parser.add_argument("--kind", type=Kind, choices=list(Kind), help="only this kind")
    parser.add_argument("--search", choices=["single", "agentic"], help="how answers are searched")
    parser.add_argument("--repeat", type=int, default=1, help="answers vary, so ask more often")
    parser.add_argument("--parallel", type=int, default=1, help="questions at the same time")
    parser.add_argument("--verbose", action="store_true", help="show warnings, such as bad quotes")
    options = parser.parse_args()

    configure_logging("WARNING" if options.verbose else "ERROR", json=False)
    questions = [
        q
        for q in load_questions()
        if options.split in (q.split, "all") and options.kind in (q.kind, None)
    ]
    async with open_pipeline() as pipeline:
        if options.what == "search":
            await measure_search(pipeline, questions)
        else:
            settings = AnsweringSettings()
            if options.search:
                settings = settings.model_copy(update={"search": options.search})
            await measure_answers(pipeline, questions, settings, options.repeat, options.parallel)


if __name__ == "__main__":
    # Windows consoles otherwise fail on characters that are not in their code page.
    if isinstance(sys.stdout, TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(main())
