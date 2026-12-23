"""새 평가 문항의 형식 검사: python check_items.py <csv> {dev,holdout}. 민원 내용은 출력하지 않는다."""
import difflib
import re
import sys

import pandas as pd

import agent
import rulebook
from llm import ROOT

COLUMNS = ["id", "question", "gold_route", "gold_action", "is_urgent", "kind", "must_include", "must_not_include", "clause"]
ROUTES = ["FACILITY", "FEE", "NEIGHBOR", "PARKING", "PERMIT", "OTHER"]
CHAPTER = {"FACILITY": "2", "FEE": "3", "NEIGHBOR": "4", "PARKING": "5", "PERMIT": "7"}
HANDLE = ["normal", "boundary", "near_miss", "hard_lookup"]
COUNTS = {
    "dev": {"normal": 15, "boundary": 10, "hidden_urgent": 8, "near_miss": 5, "ambiguous": 6, "hard_lookup": 4},
    "holdout": {"normal": 28, "boundary": 14, "hidden_urgent": 12, "near_miss": 8, "ambiguous": 8, "hard_lookup": 6,
                "out_of_scope": 1, "demand": 2, "unclear": 1},
}


def plain(text):
    return re.sub(r"[^가-힣a-zA-Z0-9]", "", text)


def check(df, name, others=()):
    """(번호, 이유) 목록. 문제가 없으면 빈 목록."""
    if list(df.columns) != COLUMNS:
        return [("-", f"컬럼이 다름: {list(df.columns)}")]
    bad = []
    if (got := df["kind"].value_counts().to_dict()) != COUNTS[name]:
        bad.append(("-", f"종류별 건수가 다름: {got}"))
    known = set().union(*(rulebook.clause_ids(t) for t in rulebook.chapters().values()))
    seen = [(None, plain(q)) for q in others]
    for r in df.itertuples():
        action = "HANDLE" if r.kind in HANDLE else "OUT_OF_SCOPE" if r.kind == "out_of_scope" else "HANDOFF"
        clauses = [c for c in r.clause.split(";") if c]
        rules = {
            "범주 이름이 틀림": r.gold_route not in ROUTES,
            "처리가 종류와 맞지 않음": r.gold_action != action,
            "긴급 표시가 종류와 맞지 않음": str(r.is_urgent) != str(int(r.kind == "hidden_urgent")),
            "OTHER여야 함": r.kind in ("out_of_scope", "unclear") and r.gold_route != "OTHER",
            "OTHER일 수 없음": action == "HANDLE" and r.gold_route == "OTHER",
            "채점 기준이나 조항이 빠짐": action == "HANDLE" and not (r.must_include and r.must_not_include and clauses),
            "채점 기준을 비워야 함": action != "HANDLE" and bool(r.must_include or r.must_not_include or clauses),
            "없는 조항": not set(clauses) <= known,
            "그 범주가 읽지 않는 장의 조항": action == "HANDLE" and any(
                c[1] not in ("1", CHAPTER.get(r.gold_route)) for c in clauses),
            "긴급 키워드에 걸림": r.kind == "hidden_urgent" and agent.keyword_urgent(r.question) is not None,
            "개인정보로 보이는 숫자": bool(re.search(agent.PERSONAL, r.question)),
        }
        bad += [(r.id, reason) for reason, failed in rules.items() if failed]
        q = plain(r.question)
        if any(difflib.SequenceMatcher(None, q, s, autojunk=False).ratio() > 0.75 for _, s in seen):
            bad.append((r.id, "다른 문항과 거의 같음"))
        seen.append((r.id, q))
    if not df["id"].is_unique:
        bad.append(("-", "번호가 겹침"))
    return bad


def main():
    path, name = sys.argv[1:3]
    df = pd.read_csv(path, keep_default_na=False, dtype=str)
    others = pd.read_csv(ROOT / "data" / "evalset.csv", keep_default_na=False)["question"]
    problems = check(df, name, others)
    for item, reason in problems:
        print(item, reason)
    print(f"{len(df)}건, 문제 {len(problems)}개")
    raise SystemExit(bool(problems))


if __name__ == "__main__":
    main()
