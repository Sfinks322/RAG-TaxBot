from rag_taxbot.evaluate import EvalCase, evaluate
from rag_taxbot.models import Answer


def test_evaluation_requires_terms_and_sources():
    cases = [EvalCase("q", ("13%",))]
    good = evaluate(cases, lambda _: Answer("13%", [{"url": "u"}], "extractive"))
    bad = evaluate(cases, lambda _: Answer("13%", [], "extractive"))
    assert good.pass_rate == 1.0
    assert bad.pass_rate == 0.0
