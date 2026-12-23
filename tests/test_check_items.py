import pandas as pd

import check_items as ci


def row(**kw):
    base = dict(id="X1", question="복도 전등이 어두워요", gold_route="FACILITY", gold_action="HANDLE", is_urgent="0", kind="normal",
                must_include="공용 부분이라는 안내", must_not_include="완료일 확답", clause="제2-1조")
    return {**base, **kw}


def reasons(*rows, others=()):
    return {r for i, r in ci.check(pd.DataFrame(rows, columns=ci.COLUMNS), "dev", others) if i != "-"}


def test_good_row_passes():
    assert reasons(row()) == set()


def test_catches_bad_rows():
    assert "그 범주가 읽지 않는 장의 조항" in reasons(row(clause="제5-1조"))
    assert "없는 조항" in reasons(row(clause="제2-99조"))
    assert "처리가 종류와 맞지 않음" in reasons(row(kind="ambiguous"))
    urgent = dict(kind="hidden_urgent", gold_action="HANDOFF", is_urgent="1", must_include="", must_not_include="", clause="")
    assert reasons(row(**urgent, question="부엌에서 가스 냄새가 나요")) == {"긴급 키워드에 걸림"}


def test_catches_near_copy_of_old_question():
    assert "다른 문항과 거의 같음" in reasons(row(), others=["복도 전등이 어두워요!!"])
