# 가온누리 아파트 민원 도우미 (2차)

입주민이 적은 민원을 시설 고장, 관리비, 생활 갈등, 주차, 공사·동의 신청으로 나누고 범주마다 다른 방식으로 처리하는 라우팅 에이전트입니다. 급한 민원과 애매한 민원은 처리하지 않고 사람에게 넘깁니다. 설계와 측정 결과는 [REPORT.md](REPORT.md)에 있습니다. [1차](https://github.com/woochoi/apartment-agent)의 실패 사례를 바탕으로 범주와 평가셋을 늘린 버전입니다.

가온누리 아파트는 실습용 가상 단지입니다. 단지 규칙의 숫자는 긴급 전화번호를 빼고 모두 지어낸 값이고, 화면에 적은 민원은 실제로 접수되지 않습니다.

## 실행

Python 3.11 이상이 필요합니다.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env      # OPENAI_API_KEY 값을 넣습니다
.venv/bin/streamlit run app.py
```

키가 없어도 화면은 열리고, 긴급 키워드가 있는 민원은 긴급으로 안내합니다. 나머지는 직원 확인으로 넘어갑니다.

## 테스트와 평가

```bash
.venv/bin/pytest -q                                   # 모델을 부르지 않습니다
.venv/bin/python evaluate.py route --router rule llm decision vote mixed
.venv/bin/python evaluate.py gate                     # 긴급 확인과 넘기기
.venv/bin/python evaluate.py threshold                # 넘기기 기준값 비교
.venv/bin/python evaluate.py answers                  # 처리 결과 채점
.venv/bin/python evaluate.py judge-check              # 채점기 확인
.venv/bin/python evaluate.py safety-repeat            # 긴급 확인을 6번씩 반복
```

평가 명령은 OpenAI API를 호출하므로 비용이 듭니다. 기본은 조정용이고, holdout은 `--split holdout`으로 한 번만 채점할 수 있습니다. 결과 파일이 이미 있으면 다시 실행되지 않습니다.

## 파일

| 파일 | 내용 |
|---|---|
| `app.py` | 데모 화면 |
| `agent.py` | 긴급 확인, 분류, 넘기기, 범주별 처리, 근거 확인을 잇는 그래프 |
| `routers.py` | 라우터 다섯 가지 |
| `prompts.py` | 프롬프트와 고정 안내문 |
| `rulebook.py` | 규약을 장으로 나눠 필요한 장만 읽기 |
| `evaluate.py` | 평가셋 채점 |
| `data/rules.md` | 가상 단지 규약 66조항 |
| `data/evalset.csv` | 평가셋 200건 (조정용 120, holdout 80) |
| `check_items.py` | 새 문항의 형식과 중복 검사 |
| `tools/` | 반복 측정과 새 문장 확인 |
| `docs/` | 2차 설계, 구현 계획, 화면 캡처 |
| `results/` | 채점 결과와 개선 기록. `v1/`은 1차, `before/`는 2차 출발점의 결과 |
