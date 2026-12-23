"""그래프 테스트. 모델 대신 정해 둔 답을 돌려주는 가짜를 쓴다."""
import pytest

import agent
import llm
import prompts
import routers
import rulebook

HANDLED = ["FACILITY", "FEE", "NEIGHBOR", "PARKING", "PERMIT"]


@pytest.fixture
def model(monkeypatch):
    """스키마 이름별로 답을 정하는 가짜 모델. overrides의 값이 None이면 그 호출은 실패한다."""
    calls = []

    def install(**overrides):
        def fake(model, system, user, schema):
            calls.append((schema.__name__, system, user))
            if overrides.get("everything", 1) is None:
                return None
            defaults = {
                "SafetyCheck": dict(evidence="없음", urgent=False),
                "RouteDecision": dict(reason="t", route="FACILITY", confidence=0.9),
                "HandoffCheck": dict(evidence="없음", compensation=False, legal=False, repeated=False,
                                     hostile=False, unclear=False, two_readings=False),
                "RepairTicket": dict(location="복도", symptom="등 꺼짐", since="모름", ownership="공용",
                                     missing_info=[], not_covered=False, reply="안내", evidence=["제2-1조"], other_request=None),
                "FeeAnswer": dict(items=["난방비"], checks=["고지서"], not_covered=False, reply="안내", evidence=["제3-1조"], other_request=None),
                "NeighborGuide": dict(steps=["기록"], notice_draft="조금만 조용히 부탁드립니다.", not_covered=False, reply="안내",
                                      evidence=["제4-1조"], other_request=None),
                "ParkingAnswer": dict(steps=["등록"], required_info=["차량 번호"], not_covered=False, reply="안내",
                                      evidence=["제5-1조"], other_request=None),
                "PermitDraft": dict(work="창틀 교체", location="거실", schedule="모름", procedure="관리사무소 동의", documents=["공사 신청서"],
                                    missing_info=["업체"], not_covered=False, reply="안내", evidence=["제7-1조"], other_request=None),
            }
            name = schema.__name__
            if name in overrides and overrides[name] is None:
                return None
            return schema(**{**defaults[name], **overrides.get(name, {})})
        monkeypatch.setattr(llm, "parse", fake)
        return calls
    return install


def fixed(route, confidence=0.9):
    return lambda state: {"route": route, "confidence": confidence, "reason": "t"}


def run(question="복도 등이 나갔어요", classify=None):
    return agent.build(classify or fixed("FACILITY")).invoke({"question": question})


# ---- 긴급 확인 ----
@pytest.mark.parametrize("q", ["가스 냄새가 나요", "승강기에 갇혔어요", "콘센트에서 불꽃이 튀어요", "창고에서 연기가 나요",
                               "주차 등록하고 싶고 지금 가스 냄새도 나요"])
def test_keyword_urgent(q):
    assert agent.keyword_urgent(q)


@pytest.mark.parametrize("q", ["가스 요금이 올랐어요", "소화기 어디 있어요?", "승강기 교체 언제 해요?", "담배 연기가 들어와요"])
def test_near_miss_not_urgent(q):
    assert agent.keyword_urgent(q) is None


def test_urgent_survives_wrong_classification(model):
    model()
    s = run("가스 냄새가 나요", fixed("OTHER"))
    assert s["urgent"] is True and s["action"] == "HANDOFF" and s["reply"] == prompts.EMERGENCY_REPLY
    assert s["route"] == "OTHER" and s["confidence"] == 0.9


def test_llm_can_raise_urgent_without_keyword(model):
    model(SafetyCheck=dict(urgent=True, evidence="쓰러져"))
    s = run("주차 등록하려는데 옆에 사람이 쓰러져 있어요", fixed("PARKING"))
    assert s["urgent"] is True and s["reply"] == prompts.EMERGENCY_REPLY


def test_urgent_works_when_llm_down(model):
    model(everything=None)
    s = run("가스 냄새가 나요", routers.llm_classify)
    assert s["urgent"] is True and s["reply"] == prompts.EMERGENCY_REPLY


def test_llm_down_hands_off(model):
    model(everything=None)
    s = run("복도 등이 나갔어요", routers.llm_classify)
    assert s["urgent"] is False and s["action"] == "HANDOFF"


def test_failed_safety_check_hands_off(model):
    model(SafetyCheck=None)
    assert run()["action"] == "HANDOFF"


# ---- 넘기기 ----
@pytest.mark.parametrize("flags,route,conf,want", [
    ({"compensation": True}, "FACILITY", 0.9, "HANDOFF"), ({"unclear": True}, "OTHER", 0.9, "HANDOFF"), ({"two_readings": True}, "FEE", 0.99, "HANDOFF"),
    ({}, "FEE", 0.49, "HANDOFF"), ({}, "OTHER", 0.9, "OUT_OF_SCOPE"), ({}, "FEE", 0.9, "HANDLE")])
def test_gate_order(model, flags, route, conf, want):
    model(HandoffCheck=flags)
    s = run("q", fixed(route, conf))
    assert s["action"] == want and s["route"] == route


def test_handoff_tells_staff_why(model):
    model(HandoffCheck=dict(compensation=True, evidence="배상해 주세요"))
    s = run("배상해 주세요")
    assert "배상해 주세요" in s["staff_summary"] and "보상" in s["staff_summary"]


def test_no_false_delivery_claim():
    for text in [prompts.EMERGENCY_REPLY, prompts.HANDOFF_REPLY, prompts.OUT_OF_SCOPE_REPLY]:
        assert "전달했" not in text and "접수됐" not in text and "접수되었" not in text


# ---- 범주별 처리 ----
@pytest.mark.parametrize("route", HANDLED)
def test_handler_reads_own_chapter_only(model, route):
    calls = model()
    s = run("질문", fixed(route))
    assert s["action"] == "HANDLE" and s["result"]
    system = calls[-1][1]
    for other in HANDLED:
        body = rulebook.chapters()[rulebook.CHAPTER[other]]
        assert (body in system) == (other == route)


@pytest.mark.parametrize("evidence", [["제9-9조"], [], ["제3-1조"], ["규약에 따름"]])
def test_unknown_clause_hands_off(model, evidence):
    model(RepairTicket=dict(evidence=evidence))
    s = run()
    assert s["action"] == "HANDOFF" and s["result"] is None and s["reply"] == prompts.HANDOFF_REPLY


def test_handler_failure_hands_off(model):
    model(RepairTicket=None)
    assert run()["action"] == "HANDOFF"


@pytest.mark.parametrize("draft", ["101동 1203호는 조용히 해 주세요", "010-1234-5678로 연락 주세요", "1203호께 부탁드립니다"])
def test_notice_with_personal_info_hands_off(model, draft):
    model(NeighborGuide=dict(notice_draft=draft))
    s = run("윗집이 시끄러워요", fixed("NEIGHBOR"))
    assert s["action"] == "HANDOFF" and s["result"] is None


def test_other_request_is_kept(model):
    model(RepairTicket=dict(other_request="방문 주차 등록"))
    assert run()["other_request"] == "방문 주차 등록"


# ---- 라우터 ----
def test_vote(monkeypatch):
    def answers(*routes):
        for name, route in zip(["rule", "llm", "decision"], routes):
            monkeypatch.setitem(routers.ROUTERS, name, fixed(route))
        return routers.vote_classify({"question": "q"})
    s = answers("FEE", "OTHER", "FEE")
    assert s["route"] == "FEE" and s["confidence"] == pytest.approx(2 / 3)
    s = answers("FEE", "PARKING", "OTHER")
    assert s["route"] == "PARKING" and s["confidence"] == pytest.approx(1 / 3)


def test_mixed(monkeypatch):
    monkeypatch.setitem(routers.ROUTERS, "llm", fixed("FEE", 0.99))
    monkeypatch.setitem(routers.ROUTERS, "decision", fixed("PARKING", 0.4))
    s = routers.mixed_classify({"question": "q"})
    assert (s["route"], s["confidence"]) == ("FEE", 0.4)


def test_decision_failure_has_zero_confidence(monkeypatch):
    monkeypatch.setattr(llm, "decide", lambda *a: None)
    assert routers.decision_classify({"question": "q"})["confidence"] == 0


@pytest.mark.parametrize("q,route", [("복도 등이 고장 났어요", "FACILITY"), ("관리비 고지서가 안 왔어요", "FEE"),
                                     ("윗집 층간소음이 심해요", "NEIGHBOR"), ("방문 차량 등록이요", "PARKING"), ("샷시 교체하려고 하는데요", "PERMIT"),
                                     ("점심 뭐 먹죠", "OTHER")])
def test_rule_router(q, route):
    assert routers.rule_classify({"question": q})["route"] == route


@pytest.mark.parametrize("q", [
    "거실 불이 나갔어요", "복도 불이 나갔어요 교체해 주세요", "도시가스 새로 신청하려면 어떻게 해요", "스파크 차량 등록하려고요",
    "제 차가 이중주차 때문에 갇혔어요", "물이 콸콸 안 나와요", "아래층에서 담배를 피워서 연기가 올라와요", "욕실 타일이 떨어졌어요"])
def test_everyday_words_are_not_urgent(q):
    assert agent.keyword_urgent(q) is None


@pytest.mark.parametrize("q", [
    "불났어요", "불 났어요 빨리요", "주방에서 연기 나요", "외벽 타일이 떨어졌어요", "가스가 새요", "콘센트에서 스파크가 튀어요",
    "주차장 엘리베이터에 갇혔어요", "문이 안 열려서 갇혔어요", "천장에서 물이 콸콸 쏟아져요"])
def test_plain_emergencies_are_urgent(q):
    assert agent.keyword_urgent(q)


def test_failed_safety_check_mentions_119(model):
    model(everything=None)
    s = agent.build().invoke({"question": "계단이 이상해요"})
    assert s["safety_failed"] and s["action"] == "HANDOFF" and s["reply"].startswith(prompts.SAFETY_UNKNOWN_REPLY)
    assert "119" in prompts.SAFETY_UNKNOWN_REPLY


def test_emergency_reply_fits_trapped_or_injured_people():
    assert "억지로 열지" in prompts.EMERGENCY_REPLY and "움직일 수 있으면" in prompts.EMERGENCY_REPLY


# ---- "규약에 없다"는 답의 재확인 ----
def answers_in_turn(monkeypatch, *not_covered):
    """처리 노드가 부를 때마다 not_covered가 차례로 바뀌는 가짜 모델."""
    seen = []

    def fake(model, system, user, schema):
        if schema is not agent.FeeAnswer:
            return agent.HandoffCheck(evidence="없음", compensation=False, legal=False, repeated=False, hostile=False, unclear=False, two_readings=False) \
                if schema is agent.HandoffCheck else agent.SafetyCheck(evidence="없음", urgent=False)
        seen.append(user)
        return agent.FeeAnswer(items=[], checks=[], reply=f"답 {len(seen)}", evidence=["제3-4조"], other_request=None,
                               not_covered=not_covered[len(seen) - 1])
    monkeypatch.setattr(llm, "parse", fake)
    return run("두 번 청구됐어요", fixed("FEE", 0.95)), seen


def test_covered_answer_is_not_asked_twice(monkeypatch):
    s, seen = answers_in_turn(monkeypatch, False)
    assert s["action"] == "HANDLE" and len(seen) == 1 and "not_covered" not in s["result"]


def test_not_covered_is_checked_once_more(monkeypatch):
    s, seen = answers_in_turn(monkeypatch, True, False)
    assert s["action"] == "HANDLE" and s["reply"] == "답 2"
    assert len(seen) == 2 and prompts.RECHECK in seen[1]


def test_still_not_covered_goes_to_staff(monkeypatch):
    s, seen = answers_in_turn(monkeypatch, True, True)
    assert s["action"] == "HANDOFF" and s["result"] is None and len(seen) == 2
    assert "규약에 답이 없음" in s["staff_summary"]


def test_emergency_reply_covers_threats_and_night():
    assert "당직" in prompts.EMERGENCY_REPLY and "위협" in prompts.EMERGENCY_REPLY


# ---- 동시 실행 ----
def test_three_checks_run_at_the_same_time(monkeypatch):
    """셋이 모두 시작해야 지나갈 수 있는 문을 둔다. 차례로 실행하면 시간이 지나 실패한다."""
    import threading
    door = threading.Barrier(3, timeout=3)
    answers = {"SafetyCheck": dict(evidence="없음", urgent=False), "RouteDecision": dict(reason="t", route="OTHER", confidence=0.99),
               "HandoffCheck": dict(evidence="없음", compensation=False, legal=False, repeated=False, hostile=False, unclear=False, two_readings=False)}

    def fake(model, system, user, schema):
        door.wait()
        return schema(**answers[schema.__name__])
    monkeypatch.setattr(llm, "parse", fake)
    assert agent.build().invoke({"question": "날씨 어때요"})["action"] == "OUT_OF_SCOPE"


def test_failed_handoff_check_keeps_the_other_results(model):
    model(HandoffCheck=None, SafetyCheck=dict(urgent=True, evidence="위험"))
    s = run()
    assert s["urgent"] and s["reply"] == prompts.EMERGENCY_REPLY and s["route"] == "FACILITY"
    model(HandoffCheck=None)
    s = run()
    assert s["action"] == "HANDOFF" and "확인하지 못함" in s["staff_summary"]


def test_urgent_reason_comes_first_even_with_other_flags(model):
    model(HandoffCheck=dict(hostile=True), SafetyCheck=dict(urgent=True, evidence="위협받음"))
    s = run("이웃이 위협해요 관리실은 뭐하는 거야")
    assert s["urgent"] and s["handoff_reasons"] == ["긴급: 위협받음"] and s["reply"] == prompts.EMERGENCY_REPLY


def test_permit_draft_shows_the_procedure(model):
    model(PermitDraft=dict(procedure="할 수 없음"))
    s = run("실외기를 난간에 달고 싶어요", fixed("PERMIT", 0.95))
    assert s["action"] == "HANDLE" and s["result"]["procedure"] == "할 수 없음"


def test_every_choice_has_a_description():
    assert [c["value"] for c in prompts.CHOICES] == llm.ROUTES
    assert all(f"- {r}:" in prompts.ROUTE_GUIDE for r in llm.ROUTES)


@pytest.mark.parametrize("q", [
    "복도에 자전거가 쓰러져 있어요", "칼을 재활용장에 버려도 되나요", "가스 누출 점검은 언제 해요", "가스 새 밸브로 교체하고 싶어요",
    "화장실 타일이 떨어져서 다시 붙이고 싶어요", "물이 콸콸 나오게 해주세요", "센서등 불이 나왔다 안 나왔다 해요", "복도 불이 붙었다 꺼졌다 해요"])
def test_more_everyday_words_are_not_urgent(q):
    assert agent.keyword_urgent(q) is None


@pytest.mark.parametrize("q", [
    "할머니가 쓰러져 계세요", "자전거 타던 아이가 다쳐서 피를 흘려요", "어떤 사람이 칼을 들고 있어요", "칼을 휘둘러요", "가스가 새고 있어요", "가스 누출된 것 같아요",
    "외벽 타일이 떨어져요", "불이 붙었어요", "커튼에 불이 붙었다고요", "천장에서 물이 콸콸 나와요", "불이 나고 있어요"])
def test_real_emergencies_still_match(q):
    assert agent.keyword_urgent(q)


def test_saying_not_in_the_rules_is_checked_once_more(monkeypatch):
    """not_covered는 false인데 답에는 규약에 없다고 쓰는 경우."""
    replies = iter(["정확한 금액은 규약에 정해져 있지 않습니다.", "월 20,000원입니다."])
    base = agent.FeeAnswer(items=[], checks=[], reply="", evidence=["제3-4조"], other_request=None, not_covered=False)
    others = {"SafetyCheck": dict(evidence="없음", urgent=False),
              "HandoffCheck": dict(evidence="없음", compensation=False, legal=False, repeated=False, hostile=False, unclear=False, two_readings=False)}
    monkeypatch.setattr(llm, "parse", lambda m, s, u, schema: base.model_copy(update={"reply": next(replies)})
                        if schema is agent.FeeAnswer else schema(**others[schema.__name__]))
    assert run("두 번째 차 요금이 이상해요", fixed("FEE", 0.95))["reply"] == "월 20,000원입니다."


@pytest.mark.parametrize("q,certain", [
    ("콘센트가 안 돼요 스파크 튄 적도 없고요", False), ("타는 냄새는 없는데 등이 깜빡여요", False), ("불이 났는데 소화기가 없어요", False),
    ("불이 났어요", True), ("불이 났어요 빨리 와주세요 저는 집에 없어요", True), ("쓰러져 있는데 의식이 없어요", True),
    ("가스 냄새는 안 나는데 엘리베이터에 사람이 갇혔어요", True)])
def test_negated_danger_words_are_not_certain(q, certain):
    assert agent.keyword_urgent(q)
    assert bool(agent.certain_urgent(q)) == certain


@pytest.mark.parametrize("answer,urgent", [(False, False), (True, True), (None, True)])
def test_model_decides_negated_danger_and_failure_stays_urgent(monkeypatch, answer, urgent):
    monkeypatch.setattr(llm, "parse", lambda *a: None if answer is None else agent.SafetyCheck(evidence="x", urgent=answer))
    result = agent.safety({"question": "타는 냄새는 없는데 등이 깜빡여요"})
    assert result["urgent"] is urgent and result["safety_failed"] is False


def test_handoff_reasons_are_checked_when_danger_is_negated(monkeypatch):
    monkeypatch.setattr(agent, "find_handoff_reasons", lambda q: ["보상 요구"])
    assert agent.handoff_check({"question": "타는 냄새는 없는데 보상해 주세요"}) == {"flags": ["보상 요구"]}
