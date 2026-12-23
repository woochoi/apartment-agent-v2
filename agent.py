"""민원 처리 그래프: safety, classify, handoff_check를 동시에 -> gate -> 범주별 처리 -> verify."""
import re
from typing import Literal, Optional, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

import llm
import prompts
import routers
import rulebook


class State(TypedDict, total=False):
    question: str
    urgent: bool
    urgent_reason: Optional[str]
    safety_failed: bool             # 긴급 여부를 모델로 확인하지 못함
    flags: list[str]                # 직원이 확인할 이유
    route: str
    confidence: float
    reason: str
    action: str                     # HANDLE, HANDOFF, OUT_OF_SCOPE
    handoff_reasons: list[str]
    result: Optional[dict]          # 범주별 결과물
    reply: str                      # 입주민에게 보일 문장
    evidence: list[str]
    other_request: Optional[str]
    staff_summary: Optional[str]    # 직원용 요약


# ---- 1. 긴급 확인 ----
URGENT_PATTERNS = {     # "불이 나갔어요"(전등), "가스 새로 신청" 같은 일상 표현은 걸리지 않게 한다
    "가스 냄새·누출": r"(가스|까스)\s?(가\s?)?(냄새|누출(?!\s?(점검|검사|경보기))|새(?!로|\s)|샌)",
    "화재·연기": r"불이\s?(났|나(?!가|갔|간|왔|오)|붙(?!었다\s?(꺼|안)))|(?<![가-힣])불\s?(났|나요)|불길|화재가"
              r"|^(?![\s\S]*담배)[\s\S]*연기(가)?\s?(나|올라|자욱)|타는\s?냄새|탄내",
    "승강기 갇힘": r"(승강기|엘리베이터|엘베)[\s\S]{0,20}갇|^(?![\s\S]*(이중\s?주차|차(가|를|량)?\s[\s\S]{0,15}갇))[\s\S]*갇(혔|혀|힌|힘)",
    "감전·전기 불꽃": r"감전|불꽃(?!놀이)|스파크(가|도)?\s?(튀|튄|나|일)",
    "심한 누수": r"물이\s?.{0,8}(쏟아|콸콸(?!.{0,6}(안|못|않|나오게)))",
    "낙하 위험": r"(외벽|간판|유리|구조물|난간).{0,12}(떨어지|떨어질|떨어져|무너)|^(?![\s\S]*(욕실|화장실|주방|부엌))[\s\S]*타일.{0,12}(떨어지|떨어질|떨어져)|(외벽|간판|구조물).{0,12}떨어졌",
    "다친 사람·폭행": r"^(?![\s\S]*(자전거|킥보드|오토바이|화분|나무|표지판)[^.,\n]{0,6}쓰러)[\s\S]*쓰러(져|지|졌)|의식이\s?없|피를\s?흘|폭행|칼을\s?(들|휘두|휘둘)",
}


class SafetyCheck(BaseModel):
    evidence: str = Field(description="판단의 근거가 된 민원 속 표현. 없으면 '없음'")
    urgent: bool = Field(description="지금 위험한 상황이 있다")


def keyword_urgent(question):
    """긴급 표현이 있으면 그 이름, 없으면 None."""
    return next((name for name, p in URGENT_PATTERNS.items() if re.search(p, question)), None)


NEGATED = r"[\s\S]{0,14}(없|않|아니|아닌)|\s?(가|이|는|은|도)?\s?안\s?(나|났|보)"


def certain_urgent(question):
    """부정하는 말이 뒤따르지 않는 긴급 표현이 있으면 그 이름. 모델에 묻지 않고 바로 알린다."""
    return next((name for name, p in URGENT_PATTERNS.items() for m in re.finditer(p, question)
                 if not re.match(NEGATED, question[m.end():])), None)


def safety(state):
    """분명한 긴급 표현은 바로, 나머지는 모델이 정한다. "스파크 튄 적은 없고"처럼 부정한 표현은 모델이 실패하면 긴급으로 둔다."""
    if hit := certain_urgent(state["question"]):
        return {"urgent": True, "urgent_reason": hit, "safety_failed": False}
    hit = keyword_urgent(state["question"])
    d = llm.parse(llm.MODEL, prompts.SAFETY_GUIDE, f"민원: {state['question']}", SafetyCheck)
    if d is None:
        return {"urgent": bool(hit), "urgent_reason": hit, "safety_failed": not hit}
    return {"urgent": d.urgent, "urgent_reason": d.evidence if d.urgent else None, "safety_failed": False}


# ---- 2. 넘기기 판단 ----
class HandoffCheck(BaseModel):
    evidence: str = Field(description="판단의 근거가 된 민원 속 표현. 없으면 '없음'")
    compensation: bool = Field(description="손해배상이나 보상을 요구한다")
    legal: bool = Field(description="법적 조치를 말하거나 법적 책임을 묻는다")
    repeated: bool = Field(description="같은 일로 세 번 이상 민원을 냈다고 밝혔다")
    hostile: bool = Field(description="위협, 욕설, 심한 비난이 있다")
    unclear: bool = Field(description="무엇을 원하는지 알 수 없다")
    two_readings: bool = Field(description="정보가 부족해 담당 업무가 둘 이상으로 똑같이 읽힌다")


HANDOFF_LABELS = {"compensation": "보상 요구", "legal": "법적 조치·책임", "repeated": "세 번 이상 반복된 민원",
                  "hostile": "강한 항의·위협", "unclear": "무엇을 원하는지 알 수 없음",
                  "two_readings": "담당 업무를 하나로 정할 수 없음"}


def find_handoff_reasons(question):
    d = llm.parse(llm.MODEL, prompts.HANDOFF_GUIDE, f"민원: {question}", HandoffCheck)
    if d is None:
        return ["넘기기 기준을 확인하지 못함"]
    return [label for key, label in HANDOFF_LABELS.items() if getattr(d, key)]


def handoff_check(state):
    if certain_urgent(state["question"]):       # 긴급으로 정해졌으므로 부르지 않는다
        return {"flags": []}
    return {"flags": find_handoff_reasons(state["question"])}


def make_gate(threshold):
    """범주는 바꾸지 않고, 처리할지 넘길지만 정한다."""
    def gate(state):
        if state["urgent"]:
            return {"action": "HANDOFF", "handoff_reasons": [f"긴급: {state['urgent_reason']}"]}
        reasons = ["긴급 여부를 확인하지 못함"] if state["safety_failed"] else []
        reasons += state["flags"]
        if state["confidence"] < threshold:
            reasons.append(f"분류 확신도가 낮음 ({state['confidence']:.2f})")
        if reasons:
            return {"action": "HANDOFF", "handoff_reasons": reasons}
        return {"action": "OUT_OF_SCOPE" if state["route"] == "OTHER" else "HANDLE", "handoff_reasons": []}
    return gate


def after_gate(state):
    if state["urgent"]:
        return "emergency"
    return {"HANDOFF": "handoff", "OUT_OF_SCOPE": "out_of_scope"}.get(state["action"], state["route"])


# ---- 3. 처리하지 않는 경로 ----
def _staff_summary(state):
    return (f"민원: {state['question']}\n범주: {state['route']} (확신도 {state['confidence']:.2f})\n"
            f"확인할 이유: {', '.join(state['handoff_reasons'])}")


def _closed(reply, **extra):
    return {"result": None, "evidence": [], "other_request": None, "reply": reply, "staff_summary": None, **extra}


def emergency(state):
    return _closed(prompts.EMERGENCY_REPLY, staff_summary=_staff_summary(state))


def handoff(state):
    warning = prompts.SAFETY_UNKNOWN_REPLY if state["safety_failed"] else ""
    return _closed(warning + prompts.HANDOFF_REPLY, action="HANDOFF", staff_summary=_staff_summary(state))


def out_of_scope(state):
    return _closed(prompts.OUT_OF_SCOPE_REPLY)


# ---- 4. 범주별 처리 ----
class Handled(BaseModel):
    """모든 결과물이 공통으로 가지는 항목."""
    reply: str = Field(description="입주민에게 보일 존댓말 1~3문장")
    evidence: list[str] = Field(description="근거로 쓴 조항 번호. 예: 제1-1조")
    other_request: Optional[str] = Field(description="처리하지 않은 관계없는 용건. 없으면 null")
    not_covered: bool = Field(description="물은 내용의 답이 규약에 없다")


class RepairTicket(Handled):
    location: str
    symptom: str
    since: str
    ownership: Literal["공용", "전유", "확인 필요"]
    missing_info: list[str]


class FeeAnswer(Handled):
    items: list[str]
    checks: list[str]


class NeighborGuide(Handled):
    steps: list[str]
    notice_draft: Optional[str]


class ParkingAnswer(Handled):
    steps: list[str]
    required_info: list[str]


class PermitDraft(Handled):
    work: str
    location: str
    schedule: str
    procedure: Literal["관리사무소 동의", "지자체 허가·신고", "할 수 없음", "확인 필요"]
    documents: list[str]
    missing_info: list[str]


SCHEMAS = {"FACILITY": RepairTicket, "FEE": FeeAnswer, "NEIGHBOR": NeighborGuide, "PARKING": ParkingAnswer,
           "PERMIT": PermitDraft}


SAYS_MISSING = r"규약에[^.]{0,25}(없|않)"


def make_handler(route):
    """그 범주의 프롬프트, 규약, 결과 형식만 쓰는 노드를 만든다."""
    def handle(state):
        system = f"{prompts.HANDLER_GUIDES[route]}\n[규약]\n{rulebook.context(route)}"
        user = f"민원: {state['question']}"
        d = llm.parse(llm.ANSWER_MODEL, system, user, SCHEMAS[route])
        if d and (d.not_covered or re.search(SAYS_MISSING, d.reply)):   # 있는 조항을 놓치고 "없다"고 답할 때가 있다
            d = llm.parse(llm.ANSWER_MODEL, system, f"{user}\n\n{prompts.RECHECK}", SCHEMAS[route])
        if d is None or d.not_covered:
            return {"result": None, "evidence": [], "handoff_reasons": ["규약에 답이 없음" if d else "결과를 만들지 못함"]}
        out = d.model_dump(exclude={"not_covered"})
        common = {k: out.pop(k) for k in ("reply", "evidence", "other_request")}
        return {**common, "result": out, "staff_summary": None}
    return handle


# ---- 5. 근거 확인 ----
PERSONAL = r"\d+\s*동\s*\d+\s*호|\d{2,4}\s*호(?!기)|01\d[-\s]?\d{3,4}[-\s]?\d{4}"


def verify(state):
    """인용한 조항이 실제로 읽은 장에 있는지, 안내문에 개인정보가 없는지 확인한다."""
    if state["result"] is None:
        return {"action": "HANDOFF"}
    reasons = []
    known = rulebook.clause_ids(rulebook.context(state["route"]))
    if not state["evidence"] or not set(state["evidence"]) <= known:
        reasons.append("근거 조항을 확인할 수 없음")
    if re.search(PERSONAL, state["result"].get("notice_draft") or ""):
        reasons.append("이웃 안내문에 개인정보가 있음")
    return {"action": "HANDOFF", "handoff_reasons": reasons} if reasons else {}


def build(classify=routers.llm_classify, threshold=llm.CONF_THRESHOLD):
    g = StateGraph(State)
    g.add_node("safety", safety)
    g.add_node("classify", classify)
    g.add_node("handoff_check", handoff_check)
    g.add_node("gate", make_gate(threshold))
    for node in (emergency, handoff, out_of_scope):
        g.add_node(node.__name__, node)
        g.add_edge(node.__name__, END)
    g.add_node("verify", verify)
    for route in SCHEMAS:
        g.add_node(route, make_handler(route))
        g.add_edge(route, "verify")
    checks = ["safety", "classify", "handoff_check"]
    for node in checks:
        g.add_edge(START, node)
    g.add_edge(checks, "gate")      # 셋이 모두 끝난 뒤에 판단한다
    g.add_conditional_edges("gate", after_gate, ["emergency", "handoff", "out_of_scope", *SCHEMAS])
    g.add_conditional_edges("verify", lambda s: "handoff" if s["action"] == "HANDOFF" else END, ["handoff", END])
    return g.compile()
