"""설정값과 OpenAI 호출. 모든 모델 호출은 parse와 decide를 거친다."""
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import openai
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache" / "llm"
load_dotenv(ROOT / ".env")

ROUTES = ["FACILITY", "FEE", "NEIGHBOR", "PARKING", "PERMIT", "OTHER"]
CONF_THRESHOLD = 0.8   # 조정용에서 0.8과 0.9의 점수가 같아, 분명한 민원을 덜 넘기는 쪽을 골랐다

MODEL = os.getenv("APT_MODEL", "gpt-5.6-luna")                   # 긴급 확인, 분류, 넘기기 확인
DECISION_MODEL = os.getenv("APT_DECISION_MODEL", "gpt-6-luna")   # Decisions API
ANSWER_MODEL = os.getenv("APT_ANSWER_MODEL", "gpt-5.6-terra")    # 범주별 처리
JUDGE_MODEL = os.getenv("APT_JUDGE_MODEL", "gpt-5.6-terra")      # 처리 결과 채점


failures = []       # API 오류의 이름. 평가할 때 호출이 실패한 점수를 저장하지 않으려고 센다


def has_key():
    return bool(os.getenv("OPENAI_API_KEY"))


@lru_cache(maxsize=1)
def client():
    return openai.OpenAI(timeout=20, max_retries=1)


def _cached(request, call):
    """APT_CACHE=1일 때만 답을 파일로 남긴다. 화면에 입력한 민원은 저장하지 않기 위해서다."""
    if os.getenv("APT_CACHE") != "1":
        return call()
    raw = json.dumps(request, ensure_ascii=False, sort_keys=True)
    path = CACHE / f"{hashlib.sha256(raw.encode()).hexdigest()}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    value = call()
    if value is not None:
        CACHE.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.{id(value)}.tmp")
        tmp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
    return value


def parse(model, system, user, schema):
    """schema 형식의 답을 받는다. 거절, 오류, 키 없음이면 None."""
    def call():
        r = client().responses.parse(
            model=model,
            input=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            text_format=schema,
        )
        return r.output_parsed.model_dump(mode="json") if r.output_parsed is not None else None

    try:
        value = _cached(["parse", model, system, user, schema.model_json_schema()], call)
        return schema.model_validate(value) if value is not None else None
    except openai.OpenAIError as e:
        failures.append(type(e).__name__)
        return None
    except ValueError:
        return None


def decide(model, instructions, question, choices):
    """Decisions API로 하나를 고른다. (선택, 확신도) 또는 None."""
    def call():
        r = client().decisions.create(
            model=model, input=question,
            questions=[{"type": "choice", "name": "route", "instructions": instructions, "choices": choices}],
        )
        a = r.answers[0]
        return None if a.type == "refusal" else [a.choice, a.confidence]

    try:
        value = _cached(["decide", model, instructions, question, choices], call)
        return tuple(value) if value is not None else None
    except openai.OpenAIError as e:
        failures.append(type(e).__name__)
        return None
