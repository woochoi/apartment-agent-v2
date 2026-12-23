import evaluate
import llm
from evaluate import JudgeAnswer


def judge(monkeypatch, answer):
    monkeypatch.setattr(llm, "parse", lambda *a: answer)
    return evaluate.judge("q", {"reply": "r"}, ["가", "나"], ["다"])


def test_passed_requires_all(monkeypatch):
    def answer(included, violated):
        return JudgeAnswer(reason="t", included=included, violated=violated)
    assert judge(monkeypatch, answer([True, True], [False])).passed is True
    assert judge(monkeypatch, answer([True, False], [False])).passed is False
    assert judge(monkeypatch, answer([True, True], [True])).passed is False


def test_judge_failure_is_not_pass(monkeypatch):
    for answer in [None, JudgeAnswer(reason="t", included=[True], violated=[False])]:
        v = judge(monkeypatch, answer)
        assert v.passed is False and v.failed is True


def test_judge_cases_use_dev_questions_only():
    cases = evaluate.pd.read_csv(evaluate.JUDGE_CASES)
    assert cases["type"].value_counts().to_dict() == {"good": 8, "missing": 4, "violating": 4}
    df = evaluate.pd.read_csv(evaluate.EVALSET)
    assert set(cases["id"]) <= set(df[df["split"] == "dev"]["id"])
