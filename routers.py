"""범주를 고르는 라우터들. 모두 state를 받아 route, confidence, reason을 돌려준다."""
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

from pydantic import BaseModel, Field

import llm
from prompts import CHOICES, ROUTE_GUIDE

# ---- 1. 규칙 ----
RULES = [
    (r"인테리어|리모델링|샷시|샤시|창틀|도배|장판|실외기|전단지|게시판에\s?붙|벽을?\s?(터|철거|뚫)", "PERMIT"),
    (r"고장|누수|물이?\s?(새|샌)|승강기|엘리베이터|온수|난방이|보일러|수도꼭지|변기|배관|기계실|조명|복도\s?등|수리", "FACILITY"),
    (r"관리비|고지서|연체|납부|청구|자동이체|장기수선|정산|요금이", "FEE"),
    (r"주차|차량|이중\s?주차|충전\s?구역|전기차|이삿짐|주차장", "PARKING"),
    (r"층간|윗집|아랫집|옆집|시끄|소음|담배|흡연|짖|반려|강아지|쓰레기|재활용|복도에", "NEIGHBOR"),
]


def rule_classify(state):
    for pattern, route in RULES:
        if m := re.search(pattern, state["question"]):
            return {"route": route, "confidence": 0.8, "reason": f"키워드 '{m.group()}'"}
    return {"route": "OTHER", "confidence": 0.3, "reason": "걸리는 키워드가 없음"}


# ---- 2. LLM ----
class RouteDecision(BaseModel):
    """LLM이 채울 답의 형식."""
    reason: str = Field(description="입주민이 원하는 결과가 무엇인지 한 문장으로 쓴 근거")
    route: Literal["FACILITY", "FEE", "NEIGHBOR", "PARKING", "PERMIT", "OTHER"]
    confidence: float = Field(ge=0, le=1, description="확신도. 두 범주로 똑같이 읽히면 0.5 미만")


def _failed(reason):
    return {"route": "OTHER", "confidence": 0.0, "reason": reason}


def llm_classify(state):
    d = llm.parse(llm.MODEL, ROUTE_GUIDE, f"민원: {state['question']}", RouteDecision)
    return d.model_dump() if d else _failed("모델이 답하지 않음")


# ---- 3. Decisions API ----
def decision_classify(state):
    d = llm.decide(llm.DECISION_MODEL, ROUTE_GUIDE, state["question"], CHOICES)
    return {"route": d[0], "confidence": d[1], "reason": "선택지 중 확률이 가장 높음"} if d else _failed("모델이 고르지 않음")


# ---- 4. 다수결 ----
def _run(names, state):
    with ThreadPoolExecutor(len(names)) as pool:
        return dict(zip(names, pool.map(lambda n: ROUTERS[n](state), names)))


def vote_classify(state):
    """규칙, LLM, Decisions API의 다수결. 셋이 모두 다르면 LLM을 따른다."""
    outs = _run(["rule", "llm", "decision"], state)
    top, n = Counter(o["route"] for o in outs.values()).most_common(1)[0]
    route = top if n > 1 else outs["llm"]["route"]
    picks = ", ".join(f"{k}={o['route']}" for k, o in outs.items())
    return {"route": route, "confidence": sum(o["route"] == route for o in outs.values()) / len(outs), "reason": picks}


# ---- 5. 범주는 LLM, 확신도는 Decisions API ----
def mixed_classify(state):
    outs = _run(["llm", "decision"], state)
    return {**outs["llm"], "confidence": min(outs["decision"]["confidence"], 1.0) if outs["llm"]["confidence"] else 0.0}


ROUTERS = {"rule": rule_classify, "llm": llm_classify, "decision": decision_classify,
           "vote": vote_classify, "mixed": mixed_classify}
