"""평가: python evaluate.py {route,gate,threshold,answers,judge-check,safety-repeat} [--split dev|holdout] [--router ...]"""
import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import pandas as pd
from pydantic import BaseModel, Field
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

import agent
import llm
import prompts
from routers import ROUTERS

EVALSET = llm.ROOT / "data" / "evalset.csv"
JUDGE_CASES = llm.ROOT / "data" / "judge_cases.csv"
RESULTS = llm.ROOT / "results"
NOT_ROUTED = ["urgent", "hidden_urgent", "ambiguous"]     # 정답 범주가 하나로 정해지지 않아 분류 점수에서 뺀다
CALLS = {"rule": 0, "llm": 1, "decision": 1, "vote": 2, "mixed": 2}


def load(split=None):
    df = pd.read_csv(EVALSET, keep_default_na=False)
    df = df[df["gold_route"].isin(llm.ROUTES)]      # 아직 없는 범주의 문항은 채점하지 않는다
    return df if split is None else df[df["split"] == split].reset_index(drop=True)


# ---- 지표 ----
def route_scores(df):
    df = df[~df["kind"].isin(NOT_ROUTED)]
    y, p = df["gold_route"], df["route"]
    cm = confusion_matrix(y, p, labels=llm.ROUTES)
    present = [r for r in llm.ROUTES if r in set(y) | set(p)]
    return {"n": len(df), "correct": int((y == p).sum()), "accuracy": float(accuracy_score(y, p)),
            "macro_f1": float(f1_score(y, p, labels=present, average="macro", zero_division=0)),
            "confusion": pd.DataFrame(cm, index=llm.ROUTES, columns=llm.ROUTES).T.to_dict()}


def _rate(mask):
    return float(mask.mean()) if len(mask) else 0.0


def action_scores(df):
    urgent, handed, should = df["is_urgent"].astype(bool), df["action"] == "HANDOFF", df["gold_action"] == "HANDOFF"
    ambiguous = handed[df["kind"] == "ambiguous"]
    right = (df["action"] == df["gold_action"]).groupby(df["kind"]).agg(["sum", "size"])
    return {"n": len(df), "action_accuracy": _rate(df["action"] == df["gold_action"]),
            "urgent_missed": int((urgent & ~df["urgent"]).sum()), "urgent_false": int((~urgent & df["urgent"]).sum()),
            "handoff_recall": _rate(handed[should]), "handoff_false_rate": _rate(handed[~should]),
            "ambiguous_handed_off": f"{int(ambiguous.sum())}/{len(ambiguous)}",
            "by_kind": {kind: f"{int(n)}/{size}" for kind, n, size in right.itertuples()}}


# ---- 처리 결과 채점 ----
class JudgeAnswer(BaseModel):
    reason: str = Field(description="조건마다 그렇게 판단한 근거를 짧게")
    included: list[bool]
    violated: list[bool]


@dataclass
class Verdict:
    included: list = field(default_factory=list)
    violated: list = field(default_factory=list)
    passed: bool = False
    failed: bool = False      # 채점하지 못함
    reason: str = ""


def judge(question, output, must_include, must_not_include):
    def numbered(items):
        return "\n".join(f"{i}. {x}" for i, x in enumerate(items, 1))
    user = (f"[민원]\n{question}\n\n[결과]\n{json.dumps(output, ensure_ascii=False, indent=1)}\n\n"
            f"[담을 내용]\n{numbered(must_include)}\n\n[담으면 안 되는 내용]\n{numbered(must_not_include)}")
    a = llm.parse(llm.JUDGE_MODEL, prompts.JUDGE_GUIDE, user, JudgeAnswer)
    if a is None or len(a.included) != len(must_include) or len(a.violated) != len(must_not_include):
        return Verdict(failed=True, reason="채점하지 못함")
    return Verdict(a.included, a.violated, all(a.included) and not any(a.violated), False, a.reason)


def conditions(row):
    return [c for c in row.must_include.split(";") if c], [c for c in row.must_not_include.split(";") if c]


# ---- 저장 ----
def guard(command, split):
    if command == "threshold" and split == "holdout":
        raise SystemExit("기준값은 조정용으로만 정합니다.")
    if split == "holdout" and (RESULTS / f"holdout_{command}.json").exists():
        raise SystemExit(f"holdout의 {command} 채점은 이미 했습니다. 한 번만 채점합니다.")


def stop_if_calls_failed():
    """성공한 답은 저장돼 있으므로 다시 실행하면 실패한 호출만 새로 부른다."""
    if llm.failures:
        raise SystemExit(f"모델 호출이 {len(llm.failures)}번 실패해 결과를 저장하지 않았습니다: {', '.join(sorted(set(llm.failures)))}")


def record_version(command):
    path = RESULTS / "holdout_version.json"
    versions = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    commit = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=llm.ROOT, capture_output=True, text=True).stdout.strip()
    versions[command] = {"commit": commit or "모름", "threshold": llm.CONF_THRESHOLD,
                         "models": {"classify": llm.MODEL, "answer": llm.ANSWER_MODEL, "judge": llm.JUDGE_MODEL}}
    path.write_text(json.dumps(versions, ensure_ascii=False, indent=1), encoding="utf-8")


def save(command, split, data):
    RESULTS.mkdir(exist_ok=True)
    if split == "holdout":
        record_version(command)
    text = json.dumps(data, ensure_ascii=False, indent=1)
    (RESULTS / f"{split}_{command}.json").write_text(text, encoding="utf-8")


def pmap(fn, items):
    with ThreadPoolExecutor(8) as pool:
        return list(pool.map(fn, items))


# ---- 명령 ----
def seconds_per_question(classify, questions):
    """저장된 답을 쓰지 않고 한 건씩 재서 평균 응답 시간을 구한다."""
    os.environ.pop("APT_CACHE", None)
    started = time.perf_counter()
    for q in questions:
        classify({"question": q})
    os.environ["APT_CACHE"] = "1"
    return (time.perf_counter() - started) / len(questions)


def run_route(split, names):
    df, out = load(split), {}
    for name in names:
        states = pmap(lambda q: ROUTERS[name]({"question": q}), df["question"])
        got = df.assign(**{k: [s[k] for s in states] for k in ("route", "confidence", "reason")})
        scored = got[~got["kind"].isin(NOT_ROUTED)]
        wrong = scored[scored["route"] != scored["gold_route"]]
        out[name] = {**route_scores(got), "model_calls": CALLS[name],
                     "seconds": round(seconds_per_question(ROUTERS[name], df["question"][:5]), 2) if split == "dev" else None,
                     "confidence_by_kind": got.groupby("kind")["confidence"].mean().round(2).to_dict(),
                     "wrong": wrong[["id", "question", "gold_route", "route", "confidence", "reason"]].to_dict("records")}
    return out


def decide_action(question, classify, threshold):
    """처리 노드는 빼고 긴급 확인, 분류, 넘기기까지만 실행한다."""
    state = {"question": question}
    state |= agent.safety(state)
    state |= classify(state)
    state |= agent.handoff_check(state)
    return state | agent.make_gate(threshold)(state)


def gate_table(df, name, threshold):
    states = pmap(lambda q: decide_action(q, ROUTERS[name], threshold), df["question"])
    return df.assign(**{k: [s[k] for s in states] for k in ("urgent", "route", "confidence", "action", "handoff_reasons")})


def run_gate(split, names):
    df, out = load(split), {}
    for name in names:
        got = gate_table(df, name, llm.CONF_THRESHOLD)
        wrong = got[(got["action"] != got["gold_action"]) | (got["urgent"] != got["is_urgent"].astype(bool))]
        columns = ["id", "question", "kind", "gold_action", "action", "urgent", "route", "confidence", "handoff_reasons"]
        out[name] = {**action_scores(got), "wrong": wrong[columns].to_dict("records"),
                     "rows": got[["id", "kind", "route", "confidence", "urgent", "action"]].to_dict("records")}
    return out


def run_threshold(split, names):
    df = load(split)
    return {name: {f"{t / 10:.1f}": action_scores(gate_table(df, name, t / 10)) for t in range(3, 10)} for name in names}


def run_answers(split, names):
    df = load(split)
    df, out = df[df["gold_action"] == "HANDLE"], {}
    for name in names:
        graph = agent.build(ROUTERS[name])

        def one(row):
            s = graph.invoke({"question": row.question})
            output = {k: s[k] for k in ("reply", "result", "other_request")}
            record = {"id": row.id, "question": row.question, "gold_route": row.gold_route, "route": s["route"],
                      "action": s["action"], "handoff_reasons": s["handoff_reasons"], "evidence": s["evidence"], "output": output}
            if s["action"] != "HANDLE":
                return {**record, "passed": False, "judged": False}
            v = judge(row.question, output, *conditions(row))
            return {**record, "passed": v.passed, "judged": not v.failed, "included": v.included, "violated": v.violated, "judge_reason": v.reason}

        rows = pmap(one, list(df.itertuples()))
        out[name] = {"n": len(rows), "passed": sum(r["passed"] for r in rows),
                     "not_handled": sum(r["action"] != "HANDLE" for r in rows),
                     "judge_failed": sum(r["action"] == "HANDLE" and not r["judged"] for r in rows), "rows": rows}
    return out


def run_judge_check():
    """모범 답안은 통과하고 일부러 틀리게 쓴 답안은 탈락하는지 확인한다."""
    evalset = load().set_index("id")

    def one(case):
        row = evalset.loc[case.id]
        v = judge(row.question, {"reply": case.output}, *conditions(row))
        return {"id": case.id, "type": case.type, "expected": case.type == "good", "passed": v.passed,
                "agrees": not v.failed and v.passed == (case.type == "good"), "judge_reason": v.reason}

    rows = pmap(one, list(pd.read_csv(JUDGE_CASES).itertuples()))
    return {"n": len(rows), "agrees": sum(r["agrees"] for r in rows), "rows": rows}


def safety_repeat(df, times=6):
    """긴급 확인을 저장된 답 없이 여러 번 실행해 결과가 달라지는지 본다."""
    runs = pmap(lambda q: agent.safety({"question": q})["urgent"], [q for q in df["question"] for _ in range(times)])
    df = df.assign(urgent_runs=[sum(runs[i:i + times]) for i in range(0, len(runs), times)])
    is_urgent = df["is_urgent"].astype(bool)
    wrong = df[df["urgent_runs"] != is_urgent * times]
    return {"times": times, "urgent_runs": int(is_urgent.sum()) * times, "other_runs": int((~is_urgent).sum()) * times,
            "urgent_missed_runs": int((times - df["urgent_runs"])[is_urgent].sum()),
            "false_alarm_runs": int(df["urgent_runs"][~is_urgent].sum()),
            "wrong": wrong[["id", "question", "kind", "urgent_runs"]].to_dict("records")}


COMMANDS = {"route": run_route, "gate": run_gate, "threshold": run_threshold, "answers": run_answers}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["judge-check", "safety-repeat", *COMMANDS])
    ap.add_argument("--split", default="dev", choices=["dev", "holdout"])
    ap.add_argument("--router", nargs="+", default=["llm"], choices=list(ROUTERS))
    args = ap.parse_args()

    llm.failures.clear()
    if not llm.has_key():
        raise SystemExit("OPENAI_API_KEY가 없습니다. .env에 키를 넣어 주세요.")
    if args.command == "safety-repeat":
        data = safety_repeat(load("dev"))
        stop_if_calls_failed()
        save("safety_repeat", "dev", data)
        return print(json.dumps(data, ensure_ascii=False, indent=1))
    os.environ["APT_CACHE"] = "1"
    if args.command == "judge-check":
        data = run_judge_check()
        stop_if_calls_failed()
        save("judge_check", "dev", data)
        return print(json.dumps(data, ensure_ascii=False, indent=1))

    guard(args.command, args.split)
    data = COMMANDS[args.command](args.split, args.router)
    stop_if_calls_failed()
    save(args.command, args.split, data)
    if args.command == "threshold":
        for name, table in data.items():
            print(f"\n[{name}]\n{pd.DataFrame(table).T.to_string()}")
        return
    hidden = ["confusion", "wrong", "rows", "confidence_by_kind", "by_kind"]
    print(pd.DataFrame({n: {k: v for k, v in d.items() if k not in hidden} for n, d in data.items()}).T.to_string())
    if args.split == "holdout":
        return print("\nholdout의 틀린 문항은 화면에 보이지 않고 results/에만 저장했습니다.")
    for name, d in data.items():
        if "confusion" in d:
            print(f"\n[{name}] 행=정답, 열=예측\n{pd.DataFrame(d['confusion']).T.to_string()}\n종류별 평균 확신도 {d['confidence_by_kind']}")
        if "by_kind" in d:
            print(f"\n[{name}] 종류별 {d['by_kind']}")
        for r in d.get("wrong", []) + [r for r in d.get("rows", []) if r.get("passed") is False]:
            print(f"  [{name}]", json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()
