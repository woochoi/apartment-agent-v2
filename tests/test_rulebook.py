import re

import pytest

import rulebook

ROUTES = ["FACILITY", "FEE", "NEIGHBOR", "PARKING", "PERMIT"]


@pytest.mark.parametrize("route", ROUTES)
def test_context_only_has_own_chapter(route):
    text, own = rulebook.context(route), rulebook.CHAPTER[route]
    found = set(re.findall(r"^## (\d)\.", text, re.M))
    assert found == {"1", own}


def test_clause_ids_unique_and_match_chapter():
    seen = []
    for number, text in rulebook.chapters().items():
        ids = re.findall(r"^### (제\d+-\d+조)", text, re.M)
        assert ids and all(i.startswith(f"제{number}-") for i in ids)
        seen += ids
    assert len(seen) == len(set(seen))


def test_clause_ids_finds_every_reference():
    assert rulebook.clause_ids("제2-3조와 제4-1조를 본다") == {"제2-3조", "제4-1조"}


def test_every_clause_says_law_or_house_rule():
    for text in rulebook.chapters().values():
        for title in re.findall(r"^### .*", text, re.M):
            assert ("[법령]" in title) != ("[단지 규약]" in title), title


def test_law_clauses_have_source():
    laws = [c for t in rulebook.chapters().values() for c in re.split(r"\n(?=### )", t) if "[법령]" in c.split("\n")[0]]
    assert laws
    for clause in laws:
        assert "시행" in clause and "https://" in clause and "확인" in clause


def test_declares_fictional():
    assert "가상" in "\n".join((rulebook.PATH).read_text(encoding="utf-8").splitlines()[:10])


def test_works_chapter_and_new_law_clauses():
    text = rulebook.PATH.read_text(encoding="utf-8")
    assert "7" in rulebook.chapters()
    assert "환경분쟁조정피해구제위원회" in rulebook.clause("제4-10조")
    for source in ["시행령 제36조", "시행령 제38조", "시행령 제31조제8항", "제27조", "제28조", "국민건강증진법 제9조제5항",
                   "제55조", "제18조의8", "시행령 제19조제3항", "시행규칙 제15조", "별표 3"]:
        assert source in text, source


def test_period_for_defect_claim_is_not_misleading():
    assert "안에 사업주체에게 청구해야" in rulebook.clause("제2-9조")


def test_fee_chapter_covers_parking_fee():
    """주차 요금이 관리비와 함께 부과된다는 말이 5장에만 있으면 청구 오류 민원이 답을 찾지 못한다."""
    assert "주차 요금" in rulebook.clause("제3-4조")


def test_facts_needed_by_two_chapters_are_in_both():
    fee, neighbor = rulebook.clause("제3-4조"), rulebook.clause("제4-2조")
    assert "20,000원" in fee and "50,000원" in fee
    assert "10:00~16:00" in neighbor
    assert "내력벽은" in rulebook.clause("제7-7조")
