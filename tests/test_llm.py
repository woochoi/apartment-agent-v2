"""모델 호출 한곳(llm.py)의 테스트. 실제 API는 부르지 않는다."""
from types import SimpleNamespace as NS

import openai
import pytest
from pydantic import BaseModel

import llm


class Answer(BaseModel):
    text: str


class FakeClient:
    def __init__(self, parsed=None, error=None, decision=None):
        self.calls = 0
        self.parsed, self.error, self.decision = parsed, error, decision
        self.responses = NS(parse=self._parse)
        self.decisions = NS(create=self._create)

    def _run(self, value):
        self.calls += 1
        if self.error:
            raise self.error
        return value

    def _parse(self, **kw):
        return self._run(NS(output_parsed=self.parsed))

    def _create(self, **kw):
        return self._run(NS(answers=[self.decision]))


@pytest.fixture
def use(monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "CACHE", tmp_path / "cache")
    monkeypatch.delenv("APT_CACHE", raising=False)

    def install(**kw):
        fake = FakeClient(**kw)
        monkeypatch.setattr(llm, "client", lambda: fake)
        return fake
    return install


def test_parse_returns_none_on_api_error(use):
    use(error=openai.OpenAIError("down"))
    assert llm.parse("m", "s", "u", Answer) is None


def test_no_disk_cache_by_default(use):
    use(parsed=Answer(text="a"))
    assert llm.parse("m", "s", "u", Answer).text == "a"
    assert not llm.CACHE.exists()


def test_cache_reuses_answer(use, monkeypatch):
    fake = use(parsed=Answer(text="a"))
    monkeypatch.setenv("APT_CACHE", "1")
    assert [llm.parse("m", "s", "u", Answer).text for _ in range(2)] == ["a", "a"]
    assert fake.calls == 1


CHOICES = [{"value": "FEE", "description": "관리비"}]


def test_decide_returns_choice_and_confidence(use):
    use(decision=NS(type="choice", choice="FEE", confidence=0.7))
    assert llm.decide("m", "i", "q", CHOICES) == ("FEE", 0.7)


def test_decide_returns_none_on_refusal(use):
    use(decision=NS(type="refusal"))
    assert llm.decide("m", "i", "q", CHOICES) is None


def test_decide_returns_none_on_api_error(use):
    use(error=openai.OpenAIError("down"))
    assert llm.decide("m", "i", "q", CHOICES) is None


def test_missing_key_is_not_an_exception(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    llm.client.cache_clear()
    assert llm.has_key() is False
    assert llm.parse("m", "s", "u", Answer) is None


def test_client_gives_up_quickly(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")   # .env가 없는 새 설치에서도 돌아야 한다
    llm.client.cache_clear()
    c = llm.client()
    llm.client.cache_clear()
    assert c.timeout <= 20 and c.max_retries <= 1


def test_api_errors_are_counted(use):
    llm.failures.clear()
    use(error=openai.OpenAIError("down"))
    llm.parse("m", "s", "u", Answer)
    llm.decide("m", "i", "q", CHOICES)
    assert len(llm.failures) == 2
    use(parsed=None)
    llm.parse("m", "s", "u", Answer)        # 거절은 모델의 답이므로 세지 않는다
    assert len(llm.failures) == 2
