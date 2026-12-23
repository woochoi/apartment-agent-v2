"""데모 화면: streamlit run app.py"""
import streamlit as st

import agent
import llm
import prompts
import rulebook

ROUTE_NAMES = {"FACILITY": "시설 고장", "FEE": "관리비", "NEIGHBOR": "생활 갈등", "PARKING": "주차",
               "PERMIT": "공사·동의 신청", "OTHER": "범위 밖"}
RESULT_TITLES = {"FACILITY": "수리 접수서 초안", "FEE": "관리비 안내", "NEIGHBOR": "해결 절차", "PARKING": "주차 안내",
                 "PERMIT": "신청서 초안"}
FIELD_NAMES = {"location": "위치", "symptom": "증상", "since": "시작 시점", "ownership": "공용·전유 구분", "missing_info": "빠진 정보",
               "items": "항목 설명", "checks": "확인할 내용", "steps": "할 일", "required_info": "필요한 정보",
               "work": "하려는 일", "schedule": "예정 일정", "procedure": "필요한 절차", "documents": "준비할 서류"}
EXAMPLES = ["계단 조명이 안 켜져요", "이번 달 관리비 항목이 궁금해요", "위층 발소리 때문에 힘들어요", "방문 차량은 어떻게 등록하나요?",
            "베란다 바닥을 새로 깔고 싶어요"]

st.set_page_config(page_title="아파트 민원 도우미", page_icon="🏢")
st.title("가온누리 아파트 민원 도우미")
st.caption("실습용 가상 단지입니다. 여기에 적은 민원은 실제로 접수되지 않습니다. 긴급할 때는 바로 119에 신고해 주세요.")

if not llm.has_key():
    st.warning("OPENAI_API_KEY가 없어 긴급 표현만 확인할 수 있습니다. `.env.example`을 `.env`로 복사해 키를 넣고 다시 실행해 주세요.")


@st.cache_resource
def graph():
    return agent.build()


def plain(text):
    """마크다운에서 물결표 둘 사이의 글이 취소선이 되지 않게 한다."""
    return text.replace("~", "\\~")


def show_status(s):
    reply = plain(s["reply"])
    if s["urgent"]:
        st.error(f"**■ 긴급**\n\n{reply}")
    elif s["action"] == "HANDOFF":
        st.warning(f"**▲ 직원 확인 필요**\n\n{reply}")
    elif s["action"] == "OUT_OF_SCOPE":
        st.info(f"**범위 밖**\n\n{reply}")
    else:
        st.success(f"**● 안내 완료**\n\n{reply}")
    route, confidence, handed = st.columns(3)
    route.metric("범주", ROUTE_NAMES[s["route"]])
    confidence.metric("확신도", f"{s['confidence']:.2f}")
    handed.metric("넘기기", "예" if s["action"] == "HANDOFF" else "아니요")


def show_result(s):
    refused = s["result"].get("procedure") == "할 수 없음"
    st.subheader("신청 전에 확인할 내용" if refused else RESULT_TITLES[s["route"]])
    for key, value in s["result"].items():
        if key == "notice_draft" or not value:
            continue
        if isinstance(value, list):
            mark = "1." if key == "steps" else "-"
            st.markdown(f"**{FIELD_NAMES[key]}**\n\n" + "\n".join(f"{mark} {plain(v)}" for v in value))
        else:
            st.markdown(f"**{FIELD_NAMES[key]}** {plain(value)}")
    if notice := s["result"].get("notice_draft"):
        st.markdown("**이웃에게 보낼 안내문 초안**")
        st.code(notice, language=None, wrap_lines=True)
    if s["other_request"]:
        st.info(f"함께 적으신 다른 용건은 따로 입력해 주세요: {plain(s['other_request'])}")


def show_grounds(s):
    with st.expander("분류 이유와 근거 조항"):
        st.markdown(f"**분류 이유** {plain(s['reason'])}")
        if s["handoff_reasons"]:
            st.markdown(f"**넘긴 이유** {', '.join(s['handoff_reasons'])}")
        for clause_id in s["evidence"]:
            text = plain(rulebook.clause(clause_id) or clause_id)
            st.markdown(text.replace("### ", "**", 1).replace("\n", "**\n\n", 1))


history = st.session_state.setdefault("handed_off", [])

with st.form("complaint"):
    question = st.text_area("어떤 점이 불편하신가요?", max_chars=1000, placeholder=f"예: {EXAMPLES[0]}")
    sent = st.form_submit_button("확인하기", type="primary")
st.caption("이런 민원을 적어 보세요: " + " · ".join(EXAMPLES))

if sent and not question.strip():
    st.info("민원 내용을 적어 주세요.")
elif sent:
    first_notice = st.empty()
    if agent.keyword_urgent(question):      # 분류를 기다리지 않고 먼저 알린다
        first_notice.error(f"**■ 긴급**\n\n{prompts.EMERGENCY_REPLY}")
    with st.spinner("민원을 확인하고 있습니다"):
        state = {"question": question.strip()}
        for update in graph().stream(state, stream_mode="updates"):
            for part in update.values():
                state = {**state, **(part or {})}
            if state.get("urgent"):         # 모델이 알아본 긴급도 다른 확인을 기다리지 않고 알린다
                first_notice.error(f"**■ 긴급**\n\n{prompts.EMERGENCY_REPLY}")
    first_notice.empty()
    show_status(state)
    if state["result"]:
        show_result(state)
    show_grounds(state)
    if state["staff_summary"]:
        history.append(state["staff_summary"])

if history:
    with st.expander(f"직원 화면 미리보기 ({len(history)}건)"):
        st.caption("시연용 목록입니다. 실제 직원에게 보내지 않으며, 화면을 닫으면 사라집니다.")
        for summary in reversed(history):
            st.code(summary, language=None, wrap_lines=True)
