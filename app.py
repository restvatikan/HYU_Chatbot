import html
import json
import logging
import os
import re
from pathlib import Path

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

ACCESS_PASSWORD = os.getenv("APP_PASSWORD")
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000/chat")

EXAMPLES = [
    "부전공은 몇 학점 이수해야 해?",
    "휴학은 최대 몇 년까지 가능해?",
    "다중전공 신청 자격이 어떻게 돼?",
    "부전공 시행세칙 제4조 알려줘",
]

ERROR_TEXT = (
    "답변을 불러오는 중 문제가 발생했습니다. "
    "잠시 후 다시 시도해 주세요."
)

# "<개정 2006.6.13., 2025.05.23.>" 같은 개정 이력 (html.escape 이후 형태)
AMENDMENT_RE = re.compile(r"&lt;(?:(?!&gt;).)*\d{4}(?:(?!&gt;).)*&gt;")


st.set_page_config(
    page_title="한양대학교 학칙 안내",
    page_icon="📘",
    layout="centered",
)
st.html(Path(__file__).parent / "style.css")

if not ACCESS_PASSWORD:
    st.error("접근 비밀번호(APP_PASSWORD)가 설정되지 않았습니다.")
    st.stop()

st.session_state.setdefault("authenticated", False)
st.session_state.setdefault("messages", [])


# =========================================================
# 로그인
# =========================================================

def render_login():
    with st.container(key="login"):
        st.html(
            """
            <h1>한양대학교 학칙 안내</h1>
            <p>이용하려면 비밀번호를 입력하세요.</p>
            """
        )

        with st.form("login_form", border=False):
            password = st.text_input("비밀번호", type="password")
            submitted = st.form_submit_button(
                "들어가기",
                type="primary",
                use_container_width=True,
            )

        if submitted:
            if password == ACCESS_PASSWORD:
                st.session_state.authenticated = True
                st.rerun()
            st.error("비밀번호가 올바르지 않습니다.")


# =========================================================
# 메시지
# =========================================================

def render_answer(target, text):
    # "200~400단위"의 물결표가 취소선으로 바뀌지 않게 한다.
    target.markdown(text.replace("~", r"\~"))


def render_trace_event(event):
    step, title, detail = (
        html.escape(str(event.get(key, "")))
        for key in ("step", "title", "detail")
    )
    st.html(
        f"""
        <div class="trace">
            <span class="trace-step">{step}</span>
            <div><strong>{title}</strong><p>{detail}</p></div>
        </div>
        """
    )


def render_evidence(docs):
    if not docs:
        return

    items = []

    for doc in docs:
        source, label, content = (
            html.escape(str(doc.get(key, "")))
            for key in ("source", "article_label", "content")
        )
        content = AMENDMENT_RE.sub(
            lambda m: f'<span class="amendment">{m.group(0)}</span>',
            content,
        )
        items.append(
            "<details><summary>"
            f'<span class="article">{label}</span>'
            f'<span class="source">{source}</span>'
            f'</summary><div class="provision">{content}</div></details>'
        )

    st.html(
        '<section class="evidence">'
        f"<h2>근거 조문 {len(docs)}개</h2>{''.join(items)}</section>"
    )


def render_message(message):
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.text(message["content"])
            return

        if message.get("trace"):
            with st.expander("검색 과정"):
                for event in message["trace"]:
                    render_trace_event(event)

        if message.get("error"):
            st.error(message["content"])
            return

        render_answer(st, message["content"])
        render_evidence(message.get("docs"))


def stream_response(question, history):
    """백엔드 응답을 화면에 그리고, 대화 기록에 남길 메시지를 돌려준다."""

    message = {"role": "assistant", "content": "", "docs": [], "trace": []}

    with st.chat_message("assistant"):
        status = st.status("관련 조문을 찾는 중")
        answer = st.empty()

        try:
            with requests.post(
                BACKEND_URL,
                json={"query": question, "history": history},
                stream=True,
                timeout=(10, 180),
            ) as response:
                response.raise_for_status()

                for line in response.iter_lines(decode_unicode=True):
                    if not line:
                        continue

                    event = json.loads(line)
                    content = event["content"]

                    if event["type"] == "trace":
                        message["trace"].append(content)
                        status.update(label=content["title"])
                        with status:
                            render_trace_event(content)

                    elif event["type"] == "answer":
                        message["content"] += content
                        render_answer(answer, message["content"])

                    elif event["type"] == "docs":
                        message["docs"] = content

                    elif event["type"] == "error":
                        raise RuntimeError(content)

            status.update(label="검색 과정", state="complete")
            render_evidence(message["docs"])

        except Exception:
            logger.exception("chat request failed")
            status.update(label="검색 과정", state="error")
            answer.error(ERROR_TEXT)
            message.update(content=ERROR_TEXT, docs=[], error=True)

    return message


# =========================================================
# 화면
# =========================================================

def render_header():
    with st.container(key="header"):
        title, action = st.columns([4, 1], vertical_alignment="center")
        title.html("<h1>한양대학교 학칙 안내</h1>")
        if action.button("새 대화", use_container_width=True):
            st.session_state.messages = []
            st.rerun()


def render_welcome():
    """첫 화면. 예시 질문을 누르면 그 질문을 돌려준다."""

    with st.container(key="welcome"):
        st.html(
            """
            <h1>한양대학교 학칙,<br>조문으로 답합니다</h1>
            <p>
                학칙과 시행세칙 25개에서 관련 조문을 찾아
                근거와 함께 알려드립니다.
            </p>
            """
        )
        for example in EXAMPLES:
            if st.button(example, use_container_width=True):
                return example

        st.html(
            """
            <p class="notice">
                학교 공식 서비스가 아닙니다.
                중요한 내용은 규정 원문과 담당 부서에서 확인하세요.
            </p>
            """
        )


if not st.session_state.authenticated:
    render_login()
    st.stop()

question = st.chat_input("학칙에 대해 질문하세요")
messages = st.session_state.messages

# 질문이 들어오면 답변을 기다리지 않고 시작 화면부터 지운다.
welcome = st.empty()

if not messages and not question:
    with welcome.container():
        question = render_welcome()
    if question:
        welcome.empty()

if messages or question:
    render_header()

for message in messages:
    render_message(message)

if question:
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in messages
        if not m.get("error")
    ]
    user_message = {"role": "user", "content": question}
    render_message(user_message)
    messages.append(user_message)
    messages.append(stream_response(question, history))
