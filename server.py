import os
import re
import json
import asyncio
import logging

import numpy as np
import tiktoken

from collections import defaultdict
from typing import List, Dict, Optional, Tuple

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage

from ingest import (
    EMBEDDING_MODEL,
    index_text,
    load_chunks,
    load_vectors,
)


# =========================================================
# 환경설정
# =========================================================

load_dotenv()

logger = logging.getLogger("uvicorn.error")

app = FastAPI(
    title="Hanyang RAG Chatbot"
)

MODEL_NAME = "gpt-6-luna"
REASONING_EFFORT = "low"

DENSE_K = int(
    os.getenv("DENSE_K", "6")
)

BM25_K = int(
    os.getenv("BM25_K", "6")
)

RERANK_BASE_CANDIDATES = int(
    os.getenv(
        "RERANK_BASE_CANDIDATES",
        "6",
    )
)

RERANK_MAX_CANDIDATES = int(
    os.getenv(
        "RERANK_MAX_CANDIDATES",
        "8",
    )
)

FINAL_DOCS = int(
    os.getenv("FINAL_DOCS", "4")
)

HISTORY_MESSAGES = int(
    os.getenv("HISTORY_MESSAGES", "8")
)


# =========================================================
# 문서 / 벡터 인덱스
# =========================================================

doc_store = load_chunks()

vectors = load_vectors(doc_store)

if vectors is None:
    raise RuntimeError(
        "임베딩 인덱스가 없거나 학칙 원문과 맞지 않습니다. "
        "`python ingest.py`를 먼저 실행하세요."
    )

embeddings = OpenAIEmbeddings(
    model=EMBEDDING_MODEL
)


def dense_search(
    search_query: str,
):

    # OpenAI 임베딩은 정규화되어 있어 내적이 곧 코사인 유사도다.
    scores = vectors @ np.asarray(
        embeddings.embed_query(search_query),
        dtype=np.float32,
    )

    return [
        doc_store[index]
        for index
        in np.argsort(-scores)[:DENSE_K]
    ]


# =========================================================
# Tokenizer
# =========================================================

try:
    tokenizer = tiktoken.encoding_for_model(
        MODEL_NAME
    )
except KeyError:
    tokenizer = tiktoken.get_encoding(
        "cl100k_base"
    )


def tiktoken_tokenizer(
    text: str,
):
    return [
        str(token_id)
        for token_id in tokenizer.encode(text)
    ]


bm25 = BM25Okapi(
    [
        tiktoken_tokenizer(index_text(doc))
        for doc in doc_store
    ]
)


# =========================================================
# Reranker / LLM
# =========================================================

reranker = CrossEncoder(
    "BAAI/bge-reranker-v2-m3",
    max_length=512,
)

llm = ChatOpenAI(
    model=MODEL_NAME,
    reasoning_effort=REASONING_EFFORT,
)


# =========================================================
# Request model
# =========================================================

class ChatRequest(BaseModel):
    query: str

    history: List[Dict[str, str]] = Field(
        default_factory=list
    )


# =========================================================
# Regex
# =========================================================

ARTICLE_REF_RE = re.compile(
    r"제\s*(\d+)\s*조"
    r"(?:의\s*(\d+))?"
)


def article_id_from_match(
    match,
) -> str:
    """제6조 -> "6", 제6조의2 -> "6의2" """

    number, sub_number = match.groups()

    return (
        f"{number}의{sub_number}"
        if sub_number
        else number
    )


# =========================================================
# 문서 index 보조자료
# =========================================================

DOCS_BY_SOURCE = defaultdict(list)

DOCS_BY_SOURCE_ARTICLE = defaultdict(
    lambda: defaultdict(list)
)


for doc in doc_store:

    source = doc.metadata["source"]

    DOCS_BY_SOURCE[source].append(doc)

    DOCS_BY_SOURCE_ARTICLE[
        source
    ][
        doc.metadata["article_id"]
    ].append(doc)


SOURCE_NAMES = list(
    DOCS_BY_SOURCE.keys()
)


# =========================================================
# 기본 Utility
# =========================================================

def ndjson(
    msg_type: str,
    content,
):

    return json.dumps(
        {
            "type": msg_type,
            "content": content,
        },
        ensure_ascii=False,
    ) + "\n"


def trace_event(
    step: str,
    title: str,
    detail: str,
):
    """
    발표/디버깅용 구조화 이벤트.
    app.py의 진행 과정 UI에서 그대로 사용한다.
    """

    return ndjson(
        "trace",
        {
            "step": step,
            "title": title,
            "detail": detail,
        },
    )


def normalize_text(
    text: str,
) -> str:

    if not text:
        return ""

    text = text.lower()

    # "학칙 시행세칙(Ⅰ)"과 "학칙 시행세칙 1"을 같게 취급한다.
    for roman, digit in (
        ("ⅰ", "1"),
        ("ⅱ", "2"),
        ("ⅲ", "3"),
    ):
        text = text.replace(roman, digit)

    return re.sub(
        r"[^0-9a-z가-힣]",
        "",
        text,
    )


def clean_source_name(
    source: str,
) -> str:
    """
    사용자에게 보이는 규정명 정리.

    예:
    다중전공_시행세칙
        ->
    다중전공 시행세칙
    """

    if not source:
        return "규정"

    source = source.replace(
        "_",
        " ",
    )

    source = re.sub(
        r"\.txt$",
        "",
        source,
        flags=re.IGNORECASE,
    )

    source = re.sub(
        r"\s+",
        " ",
        source,
    )

    return source.strip()


def unique_docs(
    docs,
):

    result = []
    seen = set()

    for doc in docs:

        key = (
            doc.page_content,
            doc.metadata.get(
                "source",
                "",
            ),
        )

        if key in seen:
            continue

        seen.add(key)

        result.append(doc)

    return result


# =========================================================
# Source 감지
# =========================================================

MAIN_RULE_SOURCE = "한양대학교_학칙"

SOURCE_GENERIC_WORDS = {
    "한양대학교",
    "학칙",
    "규정",
    "시행세칙",
    "운영",
    "교육과정",
}


def make_source_aliases(
    source: str,
):

    aliases = set()

    normalized = normalize_text(
        source
    )

    if normalized:
        aliases.add(normalized)

    # "한양대학교 학칙 시행세칙(Ⅰ)" -> "학칙시행세칙1", "학칙시행세칙"
    if normalized.startswith(
        "한양대학교학칙시행세칙"
    ):
        short = normalized.removeprefix(
            "한양대학교"
        )

        return {
            normalized,
            short,
            short.rstrip("123"),
        }

    cleaned = normalized

    for word in [
        "한양대학교",
        "시행세칙",
        "운영규정",
        "규정",
    ]:

        cleaned = cleaned.replace(
            word,
            "",
        )

    if (
        len(cleaned) >= 2
        and cleaned not in SOURCE_GENERIC_WORDS
    ):
        aliases.add(cleaned)

    first = source.split("_")[0]

    first = normalize_text(
        first
    )

    if (
        len(first) >= 2
        and first not in SOURCE_GENERIC_WORDS
    ):
        aliases.add(first)

    return aliases


SOURCE_ALIAS_MAP = {}

for source in SOURCE_NAMES:

    SOURCE_ALIAS_MAP[source] = (
        make_source_aliases(source)
    )


def detect_source_hints(
    query: str,
) -> List[str]:

    normalized_query = normalize_text(
        query
    )

    matched = {}

    for source, aliases in (
        SOURCE_ALIAS_MAP.items()
    ):

        found = [
            alias
            for alias in aliases
            if (
                len(alias) >= 2
                and alias in normalized_query
            )
        ]

        if found:
            matched[source] = max(
                found,
                key=len,
            )

    # 더 긴 규정명에 포함된 짧은 규정명은 제외한다.
    # "한양대학교 학칙 시행세칙"은 "한양대학교 학칙"이 아니다.
    matches = [
        (source, alias)
        for source, alias in matched.items()
        if not any(
            alias != other
            and alias in other
            for other in matched.values()
        )
    ]

    # 다른 규정명 없이 "학칙"만 언급하면 본 학칙을 뜻한다.
    if (
        not matches
        and "학칙" in normalized_query
    ):
        return [MAIN_RULE_SOURCE]

    matches.sort(
        key=lambda x: len(x[1]),
        reverse=True,
    )

    return [
        source
        for source, _
        in matches
    ]


# =========================================================
# History
# =========================================================

def clean_history(
    history: List[Dict[str, str]],
):

    result = []

    for item in history:

        role = item.get(
            "role"
        )

        content = item.get(
            "content"
        )

        if role not in {
            "user",
            "assistant",
        }:
            continue

        if not isinstance(
            content,
            str,
        ):
            continue

        content = content.strip()

        if not content:
            continue

        result.append(
            {
                "role": role,
                "content": content,
            }
        )

    return result[
        -HISTORY_MESSAGES:
    ]


def history_to_langchain(
    history,
):

    messages = []

    for item in history:

        if item["role"] == "user":

            messages.append(
                HumanMessage(
                    content=item[
                        "content"
                    ]
                )
            )

        elif item["role"] == "assistant":

            messages.append(
                AIMessage(
                    content=item[
                        "content"
                    ]
                )
            )

    return messages


# =========================================================
# 멀티턴 검색 Query 재작성
# =========================================================

QUESTION_INTENT_WORDS = (
    "학점",
    "이수",
    "취득",
    "신청",
    "자격",
    "기간",
    "방법",
    "조건",
    "기준",
    "몇",
    "언제",
    "어떻게",
    "가능",
    "포기",
    "취소",
    "선발",
    "성적",
    "졸업",
    "학위",
)


def strip_short_topic(
    text: str,
):

    text = text.strip()

    text = re.sub(
        r"[?？]\s*$",
        "",
        text,
    )

    text = re.sub(
        r"(은|는|도)\s*$",
        "",
        text,
    )

    return text.strip()


def split_subject_predicate(
    question: str,
) -> Optional[Tuple[str, str]]:

    question = question.strip()

    question = re.sub(
        r"[?？]\s*$",
        "",
        question,
    )

    match = re.match(
        r"^(.+?)(?:은|는)\s*(.+)$",
        question,
    )

    if not match:
        return None

    subject = match.group(1).strip()
    predicate = match.group(2).strip()

    if not subject or not predicate:
        return None

    return (
        subject,
        predicate,
    )


def find_recent_predicate(
    history,
) -> Optional[str]:

    for item in reversed(history):

        if item["role"] != "user":
            continue

        result = split_subject_predicate(
            item["content"]
        )

        if not result:
            continue

        _, predicate = result

        if any(
            word in predicate
            for word in QUESTION_INTENT_WORDS
        ):
            return predicate

    return None


def find_recent_topic(
    history,
) -> Optional[str]:

    for item in reversed(history):

        if item["role"] != "user":
            continue

        text = item["content"]

        source_hints = (
            detect_source_hints(text)
        )

        if not source_hints:
            continue

        split_result = (
            split_subject_predicate(
                text
            )
        )

        if split_result:

            subject, _ = split_result

            return subject

        return strip_short_topic(
            text
        )

    return None


def is_topic_only_question(
    query: str,
):
    """
    예:

    다중전공은?
    부전공은?
    복수전공은?
    """

    if len(query.strip()) > 25:
        return False

    # "학칙 제24조 알려줘"는 그 자체로 완결된 질문이다.
    if ARTICLE_REF_RE.search(query):
        return False

    if not detect_source_hints(
        query
    ):
        return False

    if any(
        word in query
        for word in QUESTION_INTENT_WORDS
    ):
        return False

    return True


def build_contextual_query(
    query: str,
    history,
):
    """
    별도 LLM 호출 없이 간단한 멀티턴 검색 질의를 구성한다.

    예:

    Q1:
    부전공은 몇 학점 이수해야 해?

    Q2:
    다중전공은?

    ->
    다중전공 몇 학점 이수해야 해


    Q1:
    다중전공은 몇 학점 이수해야 해?

    Q2:
    그럼 ERICA는?

    ->
    다중전공 ERICA 몇 학점 이수해야 해
    """

    query = query.strip()

    if not history:
        return query

    recent_predicate = (
        find_recent_predicate(
            history
        )
    )

    recent_topic = (
        find_recent_topic(
            history
        )
    )

    # -----------------------------------------------------
    # 새 주제 + 생략된 술어
    # -----------------------------------------------------

    if (
        is_topic_only_question(
            query
        )
        and recent_predicate
    ):

        current_topic = (
            strip_short_topic(
                query
            )
        )

        return (
            f"{current_topic} "
            f"{recent_predicate}"
        )

    # -----------------------------------------------------
    # 이전 주제를 그대로 이어가는 짧은 후속 질문
    # -----------------------------------------------------

    followup_words = (
        "그럼",
        "그러면",
        "그렇다면",
        "그 경우",
        "이 경우",
        "그건",
        "그거",
        "거기는",
        "여기는",
    )

    explicit_followup = any(
        word in query
        for word in followup_words
    )

    short_elliptical = (
        len(query) <= 20
        and re.search(
            r"(은|는|도)\s*[?？]?$",
            query,
        )
        is not None
    )

    if (
        recent_topic
        and recent_predicate
        and (
            explicit_followup
            or short_elliptical
        )
    ):

        modifier = query

        for word in followup_words:

            modifier = modifier.replace(
                word,
                "",
            )

        modifier = strip_short_topic(
            modifier
        )

        return (
            f"{recent_topic} "
            f"{modifier} "
            f"{recent_predicate}"
        ).strip()

    return query


# =========================================================
# 검색어 보강
# =========================================================

def expand_search_query(
    query: str,
):
    """
    반환값:

    (
        확장된 검색 질의,
        실제로 추가한 키워드 리스트
    )
    """

    additions = []

    if "학점" in query:

        additions.extend(
            [
                "이수학점",
                "취득학점",
            ]
        )

    if (
        "신청" in query
        or "지원" in query
    ):

        additions.extend(
            [
                "신청자격",
                "신청절차",
            ]
        )

    if "자격" in query:

        additions.append(
            "자격요건"
        )

    if (
        "몇 년" in query
        or "기간" in query
    ):

        additions.append(
            "기간"
        )

    if "졸업" in query:

        additions.extend(
            [
                "졸업요건",
                "학위수여",
            ]
        )

    if "학위" in query:

        additions.append(
            "학위수여"
        )

    unique_additions = []

    for word in additions:

        if (
            word not in query
            and word not in unique_additions
        ):
            unique_additions.append(
                word
            )

    if not unique_additions:

        return (
            query,
            [],
        )

    expanded_query = (
        query
        + " "
        + " ".join(
            unique_additions
        )
    )

    return (
        expanded_query,
        unique_additions,
    )


# =========================================================
# BM25
# =========================================================

def bm25_search(
    search_query: str,
):

    tokenized_query = (
        tiktoken_tokenizer(
            search_query
        )
    )

    scores = bm25.get_scores(
        tokenized_query
    )

    # score 0인 문서는 제외
    ranked = sorted(
        (
            (
                index,
                float(score),
            )
            for index, score
            in enumerate(scores)
            if score > 0
        ),
        key=lambda x: x[1],
        reverse=True,
    )[:BM25_K]

    return [
        doc_store[index]
        for index, _
        in ranked
    ]


# =========================================================
# 명시적 조문 Rule Search
# =========================================================

def exact_article_rule_search(
    query: str,
):
    """
    예:

    부전공 시행세칙 제4조
    제25조
    """

    match = ARTICLE_REF_RE.search(
        query
    )

    if not match:
        return [], 0.0

    article = article_id_from_match(
        match
    )

    source_hints = (
        detect_source_hints(
            query
        )
    )

    # -----------------------------------------------------
    # 규정명까지 명시된 경우
    # -----------------------------------------------------

    if source_hints:

        results = []

        for source in source_hints:

            results.extend(
                DOCS_BY_SOURCE_ARTICLE[
                    source
                ].get(
                    article,
                    [],
                )
            )

        results = unique_docs(
            results
        )

        if results:
            return results, 3.0

    # -----------------------------------------------------
    # 규정명 없이 "제4조"만 있는 경우
    #
    # 여러 규정의 동일 조문 번호가 섞일 수 있으므로
    # 가중치를 낮춘다.
    # -----------------------------------------------------

    results = []

    for source in SOURCE_NAMES:

        results.extend(
            DOCS_BY_SOURCE_ARTICLE[
                source
            ].get(
                article,
                [],
            )
        )

    return (
        unique_docs(results),
        1.3,
    )


# =========================================================
# 조문 제목 기반 Rule Search
# =========================================================

def detect_title_intents(
    query: str,
):

    title_keywords = set()

    if "학점" in query:

        title_keywords.update(
            [
                "이수학점",
                "학점",
            ]
        )

    if "신청" in query:

        title_keywords.update(
            [
                "신청",
                "신청자격",
                "신청절차",
            ]
        )

    if "자격" in query:

        title_keywords.update(
            [
                "자격",
                "신청자격",
            ]
        )

    if (
        "기간" in query
        or "몇 년" in query
    ):

        title_keywords.add(
            "기간"
        )

    if "선발" in query:

        title_keywords.add(
            "선발"
        )

    if "포기" in query:

        title_keywords.add(
            "포기"
        )

    if "취소" in query:

        title_keywords.add(
            "취소"
        )

    if "졸업" in query:

        title_keywords.update(
            [
                "졸업",
                "학위수여",
            ]
        )

    if "학위" in query:

        title_keywords.add(
            "학위수여"
        )

    return title_keywords


def title_rule_search(
    query: str,
):
    """
    source가 특정되고 질문 의도가 조문 제목과 맞을 경우
    해당 chunk를 직접 후보에 추가한다.

    예:

    부전공 + 학점
    ->
    부전공 시행세칙의 제4조(이수학점)
    """

    sources = detect_source_hints(
        query
    )

    if not sources:
        return []

    title_keywords = (
        detect_title_intents(
            query
        )
    )

    if not title_keywords:
        return []

    matched = []

    for source in sources:

        for doc in DOCS_BY_SOURCE[
            source
        ]:

            title = doc.metadata[
                "article_title"
            ]

            if any(
                keyword in title
                for keyword in title_keywords
            ):

                matched.append(
                    doc
                )

    return unique_docs(
        matched
    )[:4]


# =========================================================
# Cross-reference expansion
# =========================================================

def find_cross_reference_docs(
    docs,
    max_extra=2,
):
    """
    검색된 조문 안에서
    "제4조", "제7조" 등을 참조하면

    같은 source의 해당 조문 chunk도
    reranker 후보에 추가한다.
    """

    if max_extra <= 0:
        return []

    extras = []

    existing_keys = {
        (
            doc.page_content,
            doc.metadata.get(
                "source",
                "",
            ),
        )
        for doc in docs
    }

    for doc in docs:

        source = doc.metadata.get(
            "source",
            "",
        )

        if not source:
            continue

        current_article = doc.metadata[
            "article_id"
        ]

        references = []

        for match in (
            ARTICLE_REF_RE.finditer(
                doc.page_content
            )
        ):

            article = article_id_from_match(
                match
            )

            if article == current_article:
                continue

            if article not in references:

                references.append(
                    article
                )

        for article in references:

            ref_docs = (
                DOCS_BY_SOURCE_ARTICLE[
                    source
                ].get(
                    article,
                    [],
                )
            )

            for ref_doc in ref_docs:

                key = (
                    ref_doc.page_content,
                    ref_doc.metadata.get(
                        "source",
                        "",
                    ),
                )

                if key in existing_keys:
                    continue

                existing_keys.add(key)

                extras.append(
                    ref_doc
                )

                if len(extras) >= max_extra:

                    return extras

    return extras


# =========================================================
# Main RAG
# =========================================================

async def generate_chat_stream(
    query: str,
    history: List[Dict[str, str]],
):

    try:

        # =================================================
        # 1. History / 멀티턴 질의 해석
        # =================================================

        history = clean_history(
            history
        )

        contextual_query = (
            build_contextual_query(
                query,
                history,
            )
        )

        if contextual_query != query:

            yield trace_event(
                "01",
                "이전 대화 반영",
                (
                    f'"{query}" → '
                    f'"{contextual_query}"'
                ),
            )

        else:

            yield trace_event(
                "01",
                "질문 해석",
                (
                    f'"{query}"을 현재 질문의 '
                    "검색 기준으로 사용합니다."
                ),
            )

        # =================================================
        # 2. Query expansion
        # =================================================

        (
            search_query,
            added_keywords,
        ) = expand_search_query(
            contextual_query
        )

        if added_keywords:

            yield trace_event(
                "02",
                "검색어 확장",
                (
                    "추가 키워드: "
                    + ", ".join(
                        added_keywords
                    )
                ),
            )

        else:

            yield trace_event(
                "02",
                "검색어 확장",
                (
                    "추가 키워드 없이 "
                    "질의를 그대로 사용합니다."
                ),
            )

        # =================================================
        # 3. Dense + BM25 병렬 검색
        # =================================================

        dense_task = asyncio.to_thread(
            dense_search,
            search_query,
        )

        bm25_task = asyncio.to_thread(
            bm25_search,
            search_query,
        )

        dense_results, bm25_results = (
            await asyncio.gather(
                dense_task,
                bm25_task,
            )
        )

        # 삭제된 조문은 번호로 직접 물었을 때만 후보로 쓴다.
        dense_results, bm25_results = (
            [
                doc
                for doc in docs
                if not doc.metadata["deleted"]
            ]
            for docs in (dense_results, bm25_results)
        )

        article_rule_results, (
            article_rule_weight
        ) = exact_article_rule_search(
            contextual_query
        )

        title_rule_results = (
            title_rule_search(
                search_query
            )
        )

        yield trace_event(
            "03",
            "Hybrid Search",
            (
                f"Dense {len(dense_results)}개 · "
                f"BM25 {len(bm25_results)}개 · "
                f"조문 규칙 {len(article_rule_results)}개 · "
                f"제목 규칙 {len(title_rule_results)}개"
            ),
        )

        # =================================================
        # 4. RRF
        # =================================================

        RRF_K = 60

        doc_scores = {}
        doc_obj_map = {}

        def update_rrf(
            docs,
            weight=1.0,
        ):

            for rank, doc in enumerate(
                docs
            ):

                unique_key = (
                    doc.page_content
                    + doc.metadata.get(
                        "source",
                        "",
                    )
                )

                if (
                    unique_key
                    not in doc_scores
                ):

                    doc_scores[
                        unique_key
                    ] = 0.0

                    doc_obj_map[
                        unique_key
                    ] = doc

                doc_scores[
                    unique_key
                ] += (
                    weight
                    / (
                        RRF_K
                        + rank
                        + 1
                    )
                )

        update_rrf(
            dense_results,
            weight=1.0,
        )

        update_rrf(
            bm25_results,
            weight=1.0,
        )

        if article_rule_results:

            update_rrf(
                article_rule_results,
                weight=(
                    article_rule_weight
                ),
            )

        if title_rule_results:

            update_rrf(
                title_rule_results,
                weight=2.5,
            )

        sorted_docs = sorted(
            doc_scores.items(),
            key=lambda x: x[1],
            reverse=True,
        )

        base_candidates = [
            doc_obj_map[key]
            for key, _
            in sorted_docs[
                :RERANK_BASE_CANDIDATES
            ]
        ]

        yield trace_event(
            "04",
            "RRF 후보 통합",
            (
                "Dense, BM25, 규칙 검색의 순위를 결합해 "
                f"상위 {len(base_candidates)}개 후보를 선별했습니다."
            ),
        )

        # =================================================
        # 5. 조문 cross-reference 확장
        # =================================================

        reference_docs = (
            find_cross_reference_docs(
                base_candidates,
                max_extra=max(
                    0,
                    (
                        RERANK_MAX_CANDIDATES
                        - len(base_candidates)
                    ),
                ),
            )
        )

        if reference_docs:

            yield trace_event(
                "05",
                "조문 참조 확장",
                (
                    "후보 문서가 참조하는 같은 규정의 "
                    f"관련 조문 {len(reference_docs)}개를 추가했습니다."
                ),
            )

        else:

            yield trace_event(
                "05",
                "조문 참조 확인",
                (
                    "추가로 따라갈 관련 조문 참조는 "
                    "없었습니다."
                ),
            )

        candidates = unique_docs(
            base_candidates
            + reference_docs
        )

        candidates = candidates[
            :RERANK_MAX_CANDIDATES
        ]

        # =================================================
        # 6. Cross-Encoder reranking
        # =================================================

        final_docs = []

        if candidates:

            pairs = []

            for doc in candidates:

                source = clean_source_name(
                    doc.metadata.get(
                        "source",
                        "규정",
                    )
                )

                article_label = (
                    doc.metadata["article_label"]
                )

                document_text = (
                    f"[규정] {source}\n"
                    f"[조문] {article_label}\n"
                    f"{doc.page_content}"
                )

                pairs.append(
                    [
                        search_query,
                        document_text,
                    ]
                )

            scores = (
                await asyncio.to_thread(
                    reranker.predict,
                    pairs,
                    batch_size=min(
                        8,
                        len(pairs),
                    ),
                    show_progress_bar=False,
                )
            )

            scored_docs = sorted(
                zip(
                    candidates,
                    scores,
                ),
                key=lambda x: float(
                    x[1]
                ),
                reverse=True,
            )

            final_docs = [
                doc
                for doc, _
                in scored_docs[
                    :FINAL_DOCS
                ]
            ]

            rerank_summary = []

            for index, (
                doc,
                score,
            ) in enumerate(
                scored_docs[:3],
                start=1,
            ):

                source = clean_source_name(
                    doc.metadata.get(
                        "source",
                        "규정",
                    )
                )

                article = (
                    doc.metadata["article_label"]
                )

                label = source

                label += (
                    f" · {article}"
                )

                rerank_summary.append(
                    (
                        f"{index}. "
                        f"{label} "
                        f"({float(score):.3f})"
                    )
                )

            yield trace_event(
                "06",
                "Cross-Encoder Reranking",
                " / ".join(
                    rerank_summary
                ),
            )

        else:

            yield trace_event(
                "06",
                "Cross-Encoder Reranking",
                (
                    "재순위화할 후보 문서를 "
                    "찾지 못했습니다."
                ),
            )

        # =================================================
        # 7. 최종 규정 원문 구성
        # =================================================

        context_parts = []

        for doc in final_docs:

            source = clean_source_name(
                doc.metadata.get(
                    "source",
                    "규정",
                )
            )

            article_label = (
                doc.metadata["article_label"]
            )

            context_parts.append(
                (
                    f"[규정] {source}\n"
                    f"[조문] {article_label}\n"
                    f"[본문]\n"
                    f"{doc.page_content}"
                )
            )

        if context_parts:

            context_text = (
                "\n\n"
                "--------------------"
                "\n\n"
            ).join(
                context_parts
            )

        else:

            context_text = (
                "현재 질문과 직접 관련된 규정 원문을 "
                "선별하지 못했습니다."
            )

        yield trace_event(
            "07",
            "답변 생성",
            (
                f"최종 근거 {len(final_docs)}개를 사용해 "
                "답변을 구성합니다."
            ),
        )

        # =================================================
        # 8. GPT
        # =================================================

        system_prompt = """
당신은 한양대학교 학칙 및 규정 안내 서비스입니다.

사용자에게는 자연스럽고 직접적인 한국어로 답하세요.

반드시 다음 원칙을 따르세요.

1. 질문에 대한 답을 첫 문장부터 직접 제시하세요.

2. 사용자에게 필요한 내용만 설명하세요.
검색된 규정에 관련 내용이 더 있더라도,
현재 질문에 직접 필요하지 않으면 나열하지 마세요.

3. 다음과 같은 내부 시스템 표현은 사용자에게 절대로 사용하지 마세요.

- Context
- 제공된 Context
- 주어진 Context
- 검색 결과
- 검색된 문서
- retrieval
- RAG
- 모델에게 제공된 정보
- 제공된 자료에 따르면

사용자는 내부 검색 시스템의 존재를 알 필요가 없습니다.

4. 근거를 표시할 때는 규정명과 조문을 자연스럽게 언급하세요.

좋은 예:
"다중전공 시행세칙 제7조에 따르면 ..."

좋지 않은 예:
"제공된 Context에 따르면 ..."
"검색 결과에서는 ..."

5. 규정 파일명의 밑줄(_)이나 파일 확장자는 사용자에게 노출하지 마세요.

예:
다중전공_시행세칙 -> 다중전공 시행세칙
부전공_시행세칙 -> 부전공 시행세칙

6. 질문하지 않은 캠퍼스, 학과, 예외사항을 불필요하게 덧붙이지 마세요.
다만 질문의 답이 예외에 따라 크게 달라지는 경우에는
필요한 예외만 짧게 설명하세요.

7. 규정 원문에서 확인되지 않는 내용을 추측하지 마세요.
확인이 꼭 필요한 사항인데 근거가 충분하지 않을 경우에는
"해당 사항은 관련 규정에서 명확히 확인되지 않습니다."
정도로만 자연스럽게 말하세요.
"Context에 없다", "제공되지 않았다"라는 표현은 사용하지 마세요.

8. "결론:", "상세 요지:", "참고:"처럼
기계적인 보고서 제목을 붙이지 마세요.

9. 답변은 기본적으로 간결하게 작성하세요.
한두 문단으로 충분하면 bullet list를 만들지 마세요.
조건이 여러 개일 때만 bullet list를 사용하세요.

10. 같은 내용을 결론, 본문, 참고에서 반복하지 마세요.

11. 수치가 중요한 질문에는 정확한 숫자를 우선해서 답하세요.

12. 숫자의 범위를 표현할 때 Markdown 취소선으로 해석될 수 있는
"~~"를 사용하지 마세요.
"200~300단위" 또는 "200–300단위"처럼 작성하세요.

13. 이전 대화는 생략된 표현이나 지칭 대상을 이해하기 위해 사용하되,
현재 질문과 관련 없는 이전 주제는 섞지 마세요.

14. 이전 답변과 현재 확인된 규정 원문이 충돌하면
항상 현재 규정 원문을 우선하세요.

15. 서울캠퍼스와 ERICA캠퍼스의 기준이 실제로 다르고
현재 질문에 그 구분이 필요할 때만 캠퍼스를 구분해서 설명하세요.

16. 근거 조문이 보이면 가능한 한 규정명과 조문을 함께 적되,
모든 문장 뒤에 반복해서 출처를 달지는 마세요.

17. 삭제된 조항과 현행 조항이 함께 있으면 현행 규정을 우선하세요.
""".strip()

        prompt = (
            ChatPromptTemplate
            .from_messages(
                [
                    (
                        "system",
                        system_prompt,
                    ),

                    MessagesPlaceholder(
                        variable_name=(
                            "history"
                        )
                    ),

                    (
                        "user",
                        """
아래 규정 원문을 근거로 사용자 질문에 답하세요.

이 규정 원문은 답변 작성을 위한 내부 근거입니다.
사용자에게 이 블록의 존재나 내부 처리 과정을 언급하지 마세요.

[규정 원문]
{context}

[사용자 질문]
{question}
""".strip(),
                    ),
                ]
            )
        )

        chain = (
            prompt
            | llm
            | StrOutputParser()
        )

        lc_history = (
            history_to_langchain(
                history
            )
        )

        async for token in (
            chain.astream(
                {
                    "context": (
                        context_text
                    ),
                    "question": query,
                    "history": (
                        lc_history
                    ),
                }
            )
        ):

            yield ndjson(
                "answer",
                token,
            )

        # =================================================
        # Evidence
        # =================================================

        doc_info = []

        for doc in final_docs:

            content = (
                doc.page_content
                .removeprefix(
                    doc.metadata["article_label"]
                )
                .strip()
            )

            doc_info.append(
                {
                    "source": (
                        clean_source_name(
                            doc.metadata.get(
                                "source",
                                "규정",
                            )
                        )
                    ),

                    "article_id": (
                        doc.metadata.get(
                            "article_id"
                        )
                    ),

                    "article_label": (
                        doc.metadata["article_label"]
                    ),

                    "content": content,
                }
            )

        yield ndjson(
            "docs",
            doc_info,
        )

    except Exception:

        # 자세한 원인은 서버 로그에만 남긴다.
        logger.exception("chat failed")

        yield ndjson(
            "error",
            "답변 생성에 실패했습니다.",
        )


# =========================================================
# API
# =========================================================

@app.get("/health")
def health():

    return {
        "status": "ok"
    }


@app.post("/chat")
async def chat_endpoint(
    req: ChatRequest,
):

    return StreamingResponse(
        generate_chat_stream(
            req.query,
            req.history,
        ),
        media_type=(
            "application/x-ndjson"
        ),
    )


# =========================================================
# Run
# =========================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
    )