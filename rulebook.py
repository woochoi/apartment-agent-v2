"""규약 문서를 장으로 나눠, 범주에 필요한 부분만 꺼낸다."""
import re
from functools import lru_cache

from llm import ROOT

PATH = ROOT / "data" / "rules.md"
COMMON = "1"
CHAPTER = {"FACILITY": "2", "FEE": "3", "NEIGHBOR": "4", "PARKING": "5", "PERMIT": "7"}


@lru_cache(maxsize=1)
def chapters():
    """{장 번호: 그 장의 본문}"""
    parts = re.split(r"\n(?=## \d)", PATH.read_text(encoding="utf-8"))
    return {m.group(1): p.strip() for p in parts if (m := re.match(r"## (\d+)\.", p))}


def context(route):
    """공통 장과 그 범주의 장만 이어 붙인다."""
    return "\n\n".join(chapters()[n] for n in (COMMON, CHAPTER[route]))


def clause_ids(text):
    return set(re.findall(r"제\d+-\d+조", text))


def clause(clause_id):
    """조항 하나의 원문. 없으면 None."""
    for text in chapters().values():
        for part in re.split(r"\n(?=### )", text):
            if part.startswith(f"### {clause_id}"):
                return part.strip()
    return None
