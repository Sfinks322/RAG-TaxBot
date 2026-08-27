from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .models import Answer


@dataclass(frozen=True)
class EvalCase:
    question: str
    required_terms: tuple[str, ...]


@dataclass(frozen=True)
class EvalSummary:
    total: int
    passed: int
    pass_rate: float


def load_cases(path: str | Path) -> list[EvalCase]:
    cases: list[EvalCase] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                raw = json.loads(line)
                cases.append(EvalCase(raw["question"], tuple(raw["required_terms"])))
    return cases


def evaluate(cases: list[EvalCase], answer_fn: Callable[[str], Answer]) -> EvalSummary:
    passed = 0
    for case in cases:
        answer = answer_fn(case.question)
        text = answer.text.casefold()
        if all(term.casefold() in text for term in case.required_terms) and answer.sources:
            passed += 1
    total = len(cases)
    return EvalSummary(total, passed, passed / total if total else 0.0)
