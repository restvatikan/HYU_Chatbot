import html
import json
import logging
import os
import time
from pathlib import Path
from string import Template

import requests
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

ACCESS_PASSWORD = os.getenv("APP_PASSWORD")
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000/chat")

BASE_DIR = Path(__file__).parent
RULE_COUNT = len(list((BASE_DIR / "data").glob("*.txt")))

# record_examples.py가 실제 실행을 기록한 파일
EXAMPLES = json.loads((BASE_DIR / "examples.json").read_text(encoding="utf-8"))["examples"]
# 재생할 때 기다리는 시간의 상한(초)
MAX_REPLAY_WAIT = 2
# 비밀번호 확인 표시를 보여 주는 시간(초)
CONFIRM_SECONDS = 1.2

ERROR_TEXT = {
    "invalid_key": "API 키가 올바르지 않거나 사용할 권한이 없습니다. 키를 다시 입력해 주세요.",
    "rate_limit": "API 사용 한도에 걸렸습니다. OpenAI 계정의 잔액과 한도를 확인해 주세요.",
    "failed": "답변을 불러오는 중 문제가 발생했습니다. 잠시 후 다시 시도해 주세요.",
}


st.set_page_config(
    page_title="Ask HYU",
    page_icon="📘",
    layout="centered",
)
st.html(BASE_DIR / "style.css")


def add_script(path):
    """st.html은 스크립트를 실행하지 않으므로, 보이지 않는 프레임을 거쳐 한 번만 넣는다."""

    code = json.dumps(path.read_text(encoding="utf-8")).replace("</", "<\\/")
    components.html(
        f"""<script>
        const page = window.parent.document;
        if (!page.getElementById("{path.stem}-script")) {{
            const script = page.createElement("script");
            script.id = "{path.stem}-script";
            script.textContent = {code};
            page.head.append(script);
        }}
        </script>""",
        height=0,
    )


add_script(BASE_DIR / "scroll.js")

st.session_state.setdefault("messages", [])
# 직접 질문할 수 있는 상태인지: None, {"label": ..., "api_key": ...}
st.session_state.setdefault("access", None)
# 이용 방법을 고르는 동안 남겨 둔 질문. "답변 받기"를 누르면 답한다.
st.session_state.setdefault("queued", None)
# 지금 보는 화면: home, chat, about
st.session_state.setdefault("view", "home")


# =========================================================
# 이용 설정
# =========================================================

@st.dialog("직접 질문하기")
def open_access_dialog():
    access = st.session_state.access

    if access:
        st.write(f"{access['label']}입니다.")
        if st.button("사용 해제", use_container_width=True):
            st.session_state.access = None
            st.rerun()
        return

    area = st.empty()
    confirmed = None

    with area.container():
        st.write("예시는 그냥 볼 수 있고, 직접 질문하려면 아래 중 하나가 필요합니다.")
        key_tab, password_tab = st.tabs(["내 OpenAI API 키", "비밀번호"])

        with key_tab, st.form("key_form", border=False):
            api_key = st.text_input(
                "OpenAI API 키",
                type="password",
                placeholder="sk-...",
                autocomplete="off",
            ).strip()
            st.caption(
                "이 서버를 거쳐 OpenAI로만 보내며 저장하지 않습니다. "
                "새로고침하면 지워집니다. 비용은 키 주인에게 청구됩니다."
            )
            if st.form_submit_button("이 키 사용하기", type="primary", use_container_width=True):
                if api_key.startswith("sk-") and api_key.isascii():
                    st.session_state.access = {"label": "내 API 키 사용 중", "api_key": api_key}
                    # 맞는 키인지는 첫 질문 때 알 수 있다.
                    confirmed = "API 키를 입력했습니다"
                else:
                    st.error("sk-로 시작하는 API 키를 입력해 주세요.")

        with password_tab, st.form("password_form", border=False):
            password = st.text_input("비밀번호", type="password")
            st.caption("비밀번호를 받은 분은 API 키 없이 이용할 수 있습니다.")
            if st.form_submit_button("확인", type="primary", use_container_width=True):
                if ACCESS_PASSWORD and password == ACCESS_PASSWORD:
                    st.session_state.access = {"label": "비밀번호로 이용 중", "api_key": None}
                    confirmed = "비밀번호가 확인되었습니다"
                else:
                    st.error("비밀번호가 올바르지 않습니다.")

    if confirmed:
        area.html(f'<p class="confirmed" role="status">{confirmed}</p>')
        time.sleep(CONFIRM_SECONDS)
        # 답변을 시작하지 않고 화면만 다시 그려 창을 바로 닫는다.
        st.rerun()


# =========================================================
# 메시지
# =========================================================

def render_answer(target, text):
    # "200~400단위"의 물결표가 취소선으로 바뀌지 않게 한다.
    target.markdown(text.replace("~", r"\~"))


# 검색 방법: (이름, 설명)
METHODS = {
    "dense": ("의미", "Dense"),
    "bm25": ("키워드", "BM25"),
    "rule": ("규칙", "조문 번호 · 제목"),
}

# 각 단계가 끝난 뒤, 다음 단계를 기다리는 동안 보여 줄 문구
NEXT_STEP = {
    "query": "세 가지 방법으로 조문을 찾는 중",
    "search": "찾은 조문을 리랭커가 다시 채점하는 중",
    "rerank": "답변을 작성하는 중",
}


def escape(value):
    return html.escape(str(value))


def query_stage(event):
    keywords = "".join(
        f"<span>{escape(word)}</span>" for word in event["keywords"]
    )
    return (
        f"<p>{escape(event['question'])}</p>"
        + (f'<div class="keywords">{keywords}</div>' if keywords else "")
    )


def search_stage(event):
    columns = []

    for key, (name, description) in METHODS.items():
        docs = event["methods"][key]
        rows = "".join(
            f'<li title="{escape(doc["source"])}">{escape(doc["article"])}'
            f'<small>{escape(doc["source"])}</small></li>'
            for doc in docs
        )
        columns.append(
            f'<div class="method {key}"><h4>{name} <small>{description}</small></h4>'
            + (f"<ol>{rows}</ol>" if rows else "<p>해당 조문 없음</p>")
            + "</div>"
        )

    return f'<div class="methods">{"".join(columns)}</div>'


def rerank_stage(event):
    rows = []

    for rank, doc in enumerate(event["docs"], start=1):
        moved = doc["before"] - rank
        if moved > 0:
            change = f"{doc['before']}위에서 {moved}계단 상승"
        elif moved < 0:
            change = f"{doc['before']}위에서 {-moved}계단 하락"
        else:
            change = "순위 유지"

        tags = "".join(
            f'<span class="tag {key}">{METHODS[key][0]}</span>'
            for key in doc["methods"]
        ) or '<span class="tag">참조</span>'

        rows.append(
            f'<li class="{"selected" if doc["selected"] else "dropped"}">'
            f'<span class="rank">{rank}</span>'
            f'<div class="doc"><strong>{escape(doc["article"])}</strong>'
            f'<small>{escape(doc["source"])} · {change}</small>'
            f'<div class="tags">{tags}</div></div>'
            f'<div class="score"><i style="--score:{doc["score"]:.3f}"></i>'
            f'<span>{doc["score"]:.2f}</span>'
            f'<b>{"선택" if doc["selected"] else "제외"}</b></div></li>'
        )

    return f'<ol class="ranking">{"".join(rows)}</ol>'


STAGES = {
    "query": ("질문 이해", query_stage),
    "search": ("세 가지 방법으로 검색", search_stage),
    "rerank": ("리랭커가 질문과 조문을 함께 읽고 채점", rerank_stage),
}


def render_trace_event(event):
    title, body = STAGES[event["step"]]
    st.html(
        f'<section class="stage"><h3>{title}</h3>{body(event)}</section>'
    )


def trace_label(trace):
    """접힌 검색 과정의 제목. 펼쳐 보기/접기 표시는 style.css에서 붙인다."""

    for event in trace:
        if event["step"] == "rerank":
            return f"**검색 과정** · 후보 {len(event['docs'])}개의 순위와 점수"
    return "**검색 과정**"


def candidate_note(methods, candidates):
    """세 검색의 결과 수를 더한 값과 후보 수가 다른 이유"""

    found = [
        (doc["source"], doc["article"])
        for docs in methods.values()
        for doc in docs
    ]
    unique = len(set(found))
    referenced = sum(not doc["methods"] for doc in candidates)
    counts = (
        ("중복 {} 제외", len(found) - unique),
        ("하위 {} 제외", unique - (len(candidates) - referenced)),
        ("참조 {} 추가", referenced),
    )
    return ", ".join(text.format(count) for text, count in counts if count > 0)


def render_trace_summary(trace):
    """답변이 끝난 뒤에도 남는 검색 과정 요약"""

    steps = {event["step"]: event for event in trace}
    if "search" not in steps or "rerank" not in steps:
        return

    found = "".join(
        f'<span class="tag {key}">{name} {len(steps["search"]["methods"][key])}</span>'
        for key, (name, _) in METHODS.items()
    )
    candidates = steps["rerank"]["docs"]
    selected = [doc for doc in candidates if doc["selected"]]
    note = candidate_note(steps["search"]["methods"], candidates)
    chips = "".join(
        f'<li title="{escape(doc["source"])}">{escape(doc["article"])}'
        f'<span>{doc["score"]:.2f}</span></li>'
        for doc in selected
    )
    st.html(
        '<section class="summary"><ol class="flow">'
        f'<li><h3>검색</h3><div class="tags">{found}</div></li>'
        f"<li><h3>후보 조문</h3><strong>{len(candidates)}개</strong>"
        + (f"<small>{note}</small>" if note else "")
        + "</li>"
        f"<li><h3>최종 근거</h3><strong>{len(selected)}개</strong></li>"
        f'</ol><ul class="chips">{chips}</ul></section>'
    )


def format_date(value):
    """개정일: 2026-11-13 -> 2026.11.13. 개정"""

    label, _, date = value.partition(": ")
    return f"{date.replace('-', '.')}. {label.removesuffix('일')}"


def render_evidence(docs):
    if not docs:
        return

    items = []

    for doc in docs:
        source, label, content, date = (
            escape(value)
            for value in (
                doc["source"],
                doc["article_label"],
                doc["content"],
                format_date(doc["date"]),
            )
        )
        items.append(
            "<details><summary>"
            f'<span class="article">{label}</span>'
            f'<span class="source">{source} · {date}</span>'
            f'</summary><div class="provision">{content}</div></details>'
        )

    st.html(
        '<section class="evidence">'
        f"<h2>근거 조문 {len(docs)}개</h2>{''.join(items)}</section>"
    )


def render_replay_note():
    st.html('<p class="replay">실제 실행 기록을 재생한 예시입니다</p>')


def render_message(message):
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.text(message["content"])
            return

        if message.get("replay"):
            render_replay_note()

        if message.get("trace"):
            render_trace_summary(message["trace"])
            with st.expander(trace_label(message["trace"])):
                for event in message["trace"]:
                    render_trace_event(event)

        if message.get("error"):
            st.error(message["content"])
            return

        render_answer(st, message["content"])
        render_evidence(message.get("docs"))


def live_events(question, history):
    """백엔드에 질문하고 이벤트를 차례로 돌려준다."""

    with requests.post(
        BACKEND_URL,
        json={
            "query": question,
            "history": history,
            "api_key": st.session_state.access["api_key"],
        },
        stream=True,
        timeout=(10, 180),
    ) as response:
        response.raise_for_status()

        for line in response.iter_lines(decode_unicode=True):
            if line:
                event = json.loads(line)
                # 키 문제는 자기 키를 쓰는 사람에게만 알린다.
                if event["type"] == "error" and not st.session_state.access["api_key"]:
                    event["content"] = "failed"
                yield event


def replay_events(turn):
    """기록해 둔 이벤트를 실제와 같은 간격으로 돌려준다. API를 호출하지 않는다."""

    for event in turn["events"]:
        time.sleep(min(event["wait"], MAX_REPLAY_WAIT))
        yield event


def stream_response(events, replay=False):
    """이벤트를 화면에 그리면서 대화 기록에도 남긴다."""

    message = {
        "role": "assistant",
        "content": "",
        "docs": [],
        "trace": [],
        "replay": replay,
    }
    # 먼저 넣어 두면 도중에 다른 버튼을 눌러도 그때까지의 내용이 남는다.
    st.session_state.messages.append(message)

    with st.chat_message("assistant"):
        if replay:
            render_replay_note()
        summary = st.empty()
        status = st.status("질문을 이해하는 중", expanded=True)
        answer = st.empty()

        try:
            for event in events:
                content = event["content"]

                if event["type"] == "trace":
                    message["trace"].append(content)
                    with status:
                        render_trace_event(content)
                    # with를 벗어나면 완료로 바뀌므로 진행 중으로 되돌린다.
                    status.update(
                        label=NEXT_STEP[content["step"]],
                        state="running",
                    )

                elif event["type"] == "answer":
                    message["content"] += content
                    render_answer(answer, message["content"])

                elif event["type"] == "docs":
                    message["docs"] = content

                elif event["type"] == "error":
                    message["error"] = content
                    break

        except Exception:
            logger.exception("chat request failed")
            message["error"] = "failed"

        if message.get("error"):
            message.update(content=ERROR_TEXT[message["error"]], docs=[])
            status.update(label=trace_label(message["trace"]), state="error", expanded=False)
            answer.error(message["content"])
            if message["error"] == "invalid_key":
                # 상단 바의 이용 상태까지 다시 그린다.
                st.session_state.access = None
                st.rerun()
        else:
            with summary:
                render_trace_summary(message["trace"])
            status.update(label=trace_label(message["trace"]), state="complete", expanded=False)
            render_evidence(message["docs"])


# =========================================================
# 화면
# =========================================================

def go(view):
    st.session_state.view = view


def start_new_chat():
    st.session_state.messages = []
    st.session_state.queued = None
    go("home")


def render_nav():
    access = st.session_state.access

    with st.container(key="nav"):
        brand, about, new_chat, setting = st.columns(4, vertical_alignment="center")
        brand.button("Ask HYU", key="brand", help="홈으로", on_click=go, args=("home",))
        about.button("작동 원리", key="about_link", on_click=go, args=("about",))
        new_chat.button(
            "새 대화",
            key="new_chat",
            on_click=start_new_chat,
            disabled=st.session_state.view == "home" and not st.session_state.messages,
        )
        if setting.button(access["label"] if access else "이용 설정", key="setting"):
            open_access_dialog()


def ask(question):
    """질문을 넘겨 두고 대화 화면으로 간다. 이용 방법을 고르기 전이면 먼저 묻는다."""

    if st.session_state.access:
        st.session_state.pending = question
        st.rerun()
    st.session_state.queued = question
    open_access_dialog()


def answer_queued():
    st.session_state.pending = st.session_state.queued


def render_queued():
    """이용 방법을 고른 뒤, 먼저 입력해 둔 질문을 답변 받기 버튼과 함께 보여 준다."""

    if not (st.session_state.queued and st.session_state.access):
        return

    with st.container(key="queued"):
        st.text(st.session_state.queued)
        st.button("답변 받기", key="answer_queued", type="primary", on_click=answer_queued)


def render_home():
    with st.container(key="home"):
        st.html(
            f"""
            <h1>한양대학교 학칙,<br>조문으로 답합니다</h1>
            <p>
                학칙과 시행세칙 {RULE_COUNT}개에서 관련 조문을 찾아
                근거와 함께 알려드립니다.
            </p>
            """
        )
        question = st.chat_input("학칙에 대해 질문하세요", key="home_input")
        render_queued()
        st.html(
            """
            <p class="notice">
                학교 공식 서비스가 아닙니다.
                중요한 내용은 규정 원문과 담당 부서에서 확인하세요.
            </p>
            """
        )

        if st.session_state.messages:
            st.button(
                "이전 대화 이어 보기",
                key="resume",
                icon=":material/arrow_forward:",
                type="tertiary",
                on_click=go,
                args=("chat",),
            )

        st.html(
            """
            <h2>예시로 보기</h2>
            <p class="guide">
                조문을 찾아 답하는 과정을 실제 실행 기록으로 보여 드립니다.
                API 키나 비밀번호가 필요 없습니다.
            </p>
            """
        )
        with st.container(key="examples"):
            for number, example in enumerate(EXAMPLES):
                questions = " → ".join(turn["question"] for turn in example["turns"])
                if st.button(
                    f"{questions} :gray[{example['point']}]",
                    key=f"example_{number}",
                    use_container_width=True,
                ):
                    st.session_state.example = example
                    st.rerun()

    if question:
        ask(question)


def render_about():
    turn = EXAMPLES[1]["turns"][0]
    steps = {
        event["content"]["step"]: event["content"]
        for event in turn["events"]
        if event["type"] == "trace"
    }
    candidates = steps["rerank"]["docs"]
    methods = {key: docs[:3] for key, docs in steps["search"]["methods"].items()}
    answer = "".join(
        event["content"] for event in turn["events"] if event["type"] == "answer"
    )
    keywords = "".join(
        f"<span>{escape(word)}</span>" for word in steps["query"]["keywords"]
    )
    page = Template((BASE_DIR / "about.html").read_text(encoding="utf-8"))

    with st.container(key="about"):
        st.html(
            page.substitute(
                rules=RULE_COUNT,
                question=escape(turn["question"]),
                keywords=f'<div class="stage keywords">{keywords}</div>',
                search=f'<div class="stage">{search_stage({"methods": methods})}</div>',
                candidates=len(candidates),
                ranking=f'<div class="stage">{rerank_stage({"docs": candidates[:6]})}</div>',
                answer=escape(answer.strip()),
            )
        )
        # st.html의 링크는 새 탭으로 열리지 않아 따로 둔다.
        st.markdown(
            "[GitHub에서 코드 보기](https://github.com/restvatikan/HYU_Chatbot) · "
            "[한양대학교 규정집](https://portal.hanyang.ac.kr/huas/iycy/ruleBook.do)"
        )


def add_turn(question, events, replay=False):
    user_message = {"role": "user", "content": question}
    render_message(user_message)
    st.session_state.messages.append(user_message)
    stream_response(events, replay)


def render_chat(question, example):
    messages = st.session_state.messages
    typed = st.chat_input("학칙에 대해 질문하세요", key="chat_input")

    for message in messages:
        render_message(message)

    if not typed:
        render_queued()

    if typed:
        if st.session_state.access:
            question = typed
        else:
            ask(typed)

    if example:
        for turn in example["turns"]:
            add_turn(turn["question"], replay_events(turn), replay=True)

    if question:
        history = [
            {"role": m["role"], "content": m["content"]}
            for m in messages
            if not m.get("error")
        ]
        add_turn(question, live_events(question, history))


# 다른 화면에서 넘겨받은 질문이나 예시
pending = st.session_state.pop("pending", None)
example = st.session_state.pop("example", None)
if pending or example:
    st.session_state.queued = None
    go("chat")

render_nav()

# 다른 화면으로 넘어갈 때 이전 화면이 남아 보이지 않게 자리를 비운다.
home = st.empty()
about = st.empty()

if st.session_state.view == "home":
    with home.container():
        render_home()
elif st.session_state.view == "about":
    with about.container():
        render_about()
else:
    render_chat(pending, example)
