# 아파트 민원 도우미 2차 구현 계획

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans. 단계는 체크박스로 표시한다.

**Goal:** 규약과 범주를 넓히고 평가셋을 200건으로 늘려, 1차에서 알 수 없었던 약점을 재고 고친다.

**Architecture:** 1차의 LangGraph 흐름을 유지한다. `PERMIT` 범주를 더하고, 긴급 확인·분류·넘기기 확인을 동시에 실행하고, "규약에 없다"는 답을 한 번 더 확인한다.

**Tech Stack:** Python 3.13, LangGraph, OpenAI API, pydantic, pandas, scikit-learn, Streamlit, pytest

**Spec:** `docs/v2-design.md` (2026-12-23 승인)

## Global Constraints
- 이 폴더에서만 작업한다. 1차 폴더 `../apartment-agent/`와 `customer-support-agent-mission/`은 고치지 않는다.
- 민원의 정답은 사용자가 확정한다. 그 전에는 새 문항으로 모델을 돌리지 않는다.
- **개발하는 LLM은 `data/holdout_v2.csv`와 확인용 목록의 holdout 내용을 채점이 끝날 때까지 읽지 않는다.** 검사 프로그램은 번호와 개수만 출력한다.
- holdout 문장은 프롬프트에 넣지 않고, 채점은 한 번만 한다.
- API 키는 `.env`에만 둔다. "전달했습니다", "접수됐습니다"라고 쓰지 않는다.
- GitHub 저장소는 공개 여부를 확인받은 뒤 만든다.

## Review Focus
1. 이웃에게 위협받는 말과 관리사무소에 화내는 말이 섞인 입력 → Task 5
2. 동시 실행 중 한 호출만 실패한 경우: 긴급은 유지되고 나머지는 직원 확인 → Task 6
3. "규약에 없다"는 답을 다시 확인했는데도 없을 때: 지어내지 않고 직원 확인 → Task 4
4. 이웃의 공사와 내 공사가 한 문장에 있는 입력 → Task 7
5. 이미 시작한 무단 공사나 철거를 묻는 입력: 괜찮다고 확답하지 않음 → Task 7

## Task 1: 규약 보강
- [ ] 테스트 먼저: 7장이 있고, 설계 5장의 `[법령]` 조항마다 출처와 시행일이 있음. 제4-10조에 "환경분쟁조정피해구제위원회"가 있음
- [ ] `data/rules.md` 수정 → `pytest tests/test_rulebook.py` 통과 → 커밋

## Task 2: 평가셋 200건
- [ ] `tests/test_evalset.py`의 기대 건수를 설계 6장의 표로 바꾸고 실패를 확인
- [ ] 1차 72건은 `split=dev`로 바꾼다. 정답이 바뀐 문항은 `data/label_changes.md`에 적는다
- [ ] 새 `kind`: `boundary`(경계), `hidden_urgent`(키워드에 안 걸리는 긴급), `hard_lookup`(찾기 어려운 규약). `HANDLE`은 normal, near_miss, boundary, hard_lookup이다
- [ ] 조정용 48건 `B001~B048`은 직접 쓴다
- [ ] holdout 80건 `H001~H080`은 별도 LLM이 `data/holdout_v2.csv`에 쓴다. 범주 정의, 규약, 건수표만 준다
- [ ] 형식 검사: 중복 없음, 범주·처리 일치, `hidden_urgent`가 키워드에 안 걸림, holdout과 조정용 문장이 겹치지 않음
- [ ] `data/label_review_v2.md` 생성 → **사용자 정답 확정 (여기서 멈춤)**
- [ ] 확정 후 `data/evalset.csv` 하나로 합치고 커밋

## Task 3: 출발점 측정
- [ ] `NOT_ROUTED`와 지표가 새 `kind`를 다루도록 `evaluate.py` 수정(테스트 먼저). 종류별 점수를 함께 출력
- [ ] 1차 프롬프트로 조정용 `route`, `gate`, `answers`, `safety-repeat` 채점 → `results/before/`

## Task 4: 넘기기 전 재확인 (A011)
- [ ] `Handled.not_covered: bool` 추가. 참이면 "해당 조항이 정말 없는지 다시 확인" 지시를 붙여 한 번만 다시 부르고, 또 참이면 `HANDOFF`와 이유 "규약에 답이 없음"
- [ ] 테스트: 한 번에 답함 1회 호출, 재확인에서 찾음 2회 호출 후 `HANDLE`, 둘 다 없음 → `HANDOFF`
- [ ] 조정용 `answers` 채점, 변경 기록

## Task 5: 경계와 위협 (A021, Q40)
- [ ] `ROUTE_GUIDE`에 층간소음 해당 여부 질문의 규칙 추가 → 채점, 기록
- [ ] `SAFETY_GUIDE`에 다른 사람에게 지금 위협받는 상황 추가, `EMERGENCY_REPLY`에 당직 안내 추가 → 채점, 기록

## Task 6: 동시 실행
- [ ] `safety`, `classify`, `handoff_check`를 동시에 실행하고 `gate`에서 모은다. 긴급이 항상 먼저다
- [ ] 테스트: 하나만 실패해도 나머지 결과 유지, 긴급이면 넘기기 이유와 관계없이 `emergency`
- [ ] 응답 시간을 전후로 같은 10건에서 잰다

## Task 7: `PERMIT` 범주
- [ ] `llm.ROUTES`, `rulebook.CHAPTER["PERMIT"]="7"`, `PermitDraft(work, location, schedule, procedure, documents, missing_info)`, 프롬프트, 규칙 라우터, `CHOICES`, 화면 이름
- [ ] `procedure`는 "관리사무소 동의", "지자체 허가·신고", "할 수 없음", "확인 필요" 중 하나
- [ ] 테스트: 7장만 읽음, 그래프 경로, 화면 표시 → 채점, 기록

## Task 8: 라우터와 기준값
- [ ] 라우터 다섯 가지 비교, 기준값 0.3~0.9 비교, 3번 반복으로 흔들림 확인 → 하나로 확정

## Task 9: 마무리
- [ ] 새 검토자 한 명의 전체 검토 → 중요한 것은 테스트부터 써서 고침
- [ ] holdout `route`, `gate`, `answers`를 한 번 채점하고 틀린 사례의 원인을 적음
- [ ] `REPORT.md`, `README.md`, 화면 캡처 갱신
- [ ] 공개 여부 확인 후 GitHub `apartment-agent-v2`에 올림
