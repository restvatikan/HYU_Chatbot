import os
import re
import json
import asyncio
import logging

import numpy as np

from collections import defaultdict
from itertools import zip_longest
from typing import List, Dict, Optional

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from openai import AuthenticationError, PermissionDeniedError, RateLimitError
from pydantic import BaseModel, Field, SecretStr
from dotenv import load_dotenv

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from torch.nn import Sigmoid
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
RERANKER_MODEL = "nlpai-lab/KURE-Reranker-nano"
# 이 점수보다 낮은 조문은 근거로 쓰지 않는다.
MIN_RERANK_SCORE = 0.1
NO_EVIDENCE_ANSWER = (
    "관련 규정을 찾지 못했습니다. "
    "학칙이나 시행세칙에 대해 질문해 주세요."
)
DENSE_K = int(
    os.getenv("DENSE_K", "6")
)

BM25_K = int(
    os.getenv("BM25_K", "6")
)

# 두 검색이 찾은 조문(최대 6 + 6)을 모두 리랭커가 채점한다.
# 여기서 줄이면 한쪽 검색만 찾은 정답이 채점도 받지 못하고 빠진다.
RERANK_BASE_CANDIDATES = int(
    os.getenv(
        "RERANK_BASE_CANDIDATES",
        "12",
    )
)

RERANK_MAX_CANDIDATES = int(
    os.getenv(
        "RERANK_MAX_CANDIDATES",
        "14",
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

def interleave(rankings, limit):
    """질의별 순위를 번갈아 합쳐 질의마다 상위 결과가 남게 한다."""

    merged = dict.fromkeys(
        index
        for same_rank in zip_longest(*rankings)
        for index in same_rank
        if index is not None
    )
    return [doc_store[index] for index in list(merged)[:limit]]


def dense_search(
    embeddings: OpenAIEmbeddings,
    queries: List[str],
):
    # OpenAI 임베딩은 정규화되어 있어 내적이 곧 코사인 유사도다.
    scores = (
        np.asarray(
            embeddings.embed_documents(queries),
            dtype=np.float32,
        )
        @ vectors.T
    )
    return interleave(
        [np.argsort(-row)[:DENSE_K].tolist() for row in scores],
        DENSE_K,
    )


# =========================================================
# Tokenizer
# =========================================================

def bm25_tokenizer(
    text: str,
):
    """한글은 두 글자씩 겹쳐 자른다. "휴학은"과 "휴학기간"이 "휴학"으로 만난다."""

    tokens = []
    for word in re.findall(
        r"[0-9a-z]+|[가-힣]+",
        text.lower(),
    ):
        if len(word) <= 2 or word.isascii():
            tokens.append(word)
        else:
            tokens.extend(
                word[i:i + 2]
                for i in range(len(word) - 1)
            )
    return tokens


bm25 = BM25Okapi(
    [
        bm25_tokenizer(index_text(doc))
        for doc in doc_store
    ]
)


# =========================================================
# Reranker
# =========================================================

reranker = CrossEncoder(
    RERANKER_MODEL,
    max_length=512,
    # 점수를 0~1로 맞춘다. 이 모델의 기본 출력은 범위가 없는 원점수다.
    activation_fn=Sigmoid(),
)

# =========================================================
# Request model
# =========================================================

class ChatRequest(BaseModel):
    query: str

    history: List[Dict[str, str]] = Field(
        default_factory=list
    )

    # 방문자가 입력한 OpenAI API 키. 없으면 서버의 키를 쓴다.
    # SecretStr이라 로그에 원문이 찍히지 않는다.
    api_key: Optional[SecretStr] = None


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
    **data,
):
    """app.py의 검색 과정 화면이 그대로 사용하는 구조화 이벤트."""

    return ndjson(
        "trace",
        {"step": step, **data},
    )


def article_key(doc):
    return (
        doc.metadata["source"],
        doc.metadata["article_id"],
    )


def article_info(doc):
    return {
        "article": doc.metadata["article_label"],
        "source": clean_source_name(
            doc.metadata["source"]
        ),
    }


def unique_articles(docs):
    """긴 조문은 여러 조각으로 나뉘므로 조문마다 하나만 남긴다."""

    first = {}
    for doc in docs:
        first.setdefault(article_key(doc), doc)
    return list(first.values())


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
    # 여러 규정에 두루 나오는 말이라 규정명으로 보지 않는다.
    "서울캠퍼스",
    "erica캠퍼스",
    "외국인",
    "건축학",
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
# 검색 질의 작성
# =========================================================

class SearchQuery(BaseModel):
    """검색에 사용할 질의"""

    question: str = Field(
        description="이전 대화 없이도 뜻이 통하는 완전한 질문"
    )
    keywords: List[str] = Field(
        description="관련 조문에 나올 법한 학칙 용어 2~5개"
    )


SEARCH_QUERY_PROMPT = """
한양대학교 학칙과 시행세칙에서 조문을 찾기 위한 검색 질의를 만드세요.
질문에 답하지 마세요.

question
- 마지막 질문이 이전 대화에 기대고 있으면, 생략된 주제와 묻는 내용을 채워 완전한 질문으로 쓰세요.
- 이미 완전한 질문이면 그대로 쓰세요.
- 규정명, 조문 번호, 캠퍼스, 학과, 숫자는 바꾸거나 새로 지어내지 마세요.
- "한양대학교", "학칙과 시행세칙에서"처럼 어느 질문에나 붙일 수 있는 말은 넣지 마세요.
- 예: "휴학은 몇 년까지 돼?" 다음의 "그럼 입대하면?" -> 입대하면 휴학은 몇 년까지 돼?

keywords
- 일상 표현을 학칙에서 쓰는 용어로 바꿔 쓰세요.
- 예: "학교 쉬고 싶은데 얼마나 쉴 수 있어?" -> 휴학, 휴학기간
- 조문 번호나 답이 될 숫자는 추측해서 넣지 마세요.
""".strip()


# 질문을 고쳐 쓸 때 모델이 습관처럼 붙이는 말. 특정 규정을 가리키는 것으로 오해된다.
GENERIC_PHRASE_RE = re.compile(
    r"한양대학교(?:에서|의)?\s*"
    r"|학칙(?:과|\s*및)\s*시행세칙(?:에서|상|의)?\s*"
)


def make_query_writer(**credentials):
    return ChatOpenAI(
        model=MODEL_NAME,
        reasoning_effort=REASONING_EFFORT,
        timeout=8,
        max_retries=0,
        **credentials,
    ).with_structured_output(
        SearchQuery,
        method="json_schema",
        strict=True,
    )


async def write_search_query(
    query_writer,
    query: str,
    history,
) -> SearchQuery:
    """질의 작성에 실패해도 원래 질문으로 검색을 이어간다."""

    try:
        result = await query_writer.ainvoke(
            [
                ("system", SEARCH_QUERY_PROMPT),
                *history_to_langchain(history),
                ("user", f"[마지막 질문]\n{query}"),
            ]
        )
    except Exception as error:
        # 오류 본문에는 API 키 일부가 들어갈 수 있어 종류만 남긴다.
        logger.warning("query rewriting failed: %s", type(error).__name__)
        result = None

    if result is None:
        return SearchQuery(question=query, keywords=[])

    return SearchQuery(
        # 이어지는 질문이 아니면 사용자의 표현을 그대로 검색한다.
        question=(
            GENERIC_PHRASE_RE.sub("", result.question).strip() or query
        )
        if history
        else query,
        keywords=[word.strip() for word in result.keywords if word.strip()][:5],
    )


# =========================================================
# BM25
# =========================================================

def bm25_search(
    queries: List[str],
):
    rankings = []
    for query in queries:
        scores = bm25.get_scores(
            bm25_tokenizer(query)
        )
        # score 0인 문서는 제외
        rankings.append(
            [
                index
                for index in np.argsort(-scores)[:BM25_K].tolist()
                if scores[index] > 0
            ]
        )
    return interleave(rankings, BM25_K)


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


def is_article_lookup(
    query: str,
) -> bool:
    """"부전공 시행세칙 제4조 알려줘"처럼 조문 하나를 그대로 찾는 질문인지 본다."""

    if len(ARTICLE_REF_RE.findall(query)) != 1:
        return False

    sources = detect_source_hints(query)
    if len(sources) != 1:
        return False

    # 규정명과 조문 번호를 빼고 남은 말이 짧으면 따로 묻는 내용이 없는 것이다.
    rest = normalize_text(ARTICLE_REF_RE.sub("", query))
    for alias in sorted(SOURCE_ALIAS_MAP[sources[0]], key=len, reverse=True):
        rest = rest.replace(alias, "")
    return len(rest) <= 8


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

    matched = [
        [
            doc
            for doc in DOCS_BY_SOURCE[source]
            if any(
                keyword in doc.metadata["article_title"]
                for keyword in title_keywords
            )
        ]
        for source in sources
    ]

    # 규정이 여럿이면 번갈아 뽑아, 한 규정이 자리를 모두 차지하지 않게 한다.
    return unique_docs(
        doc
        for same_rank in zip_longest(*matched)
        for doc in same_rank
        if doc is not None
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
# 검색 과정 표시
# =========================================================

def rerank_trace(
    candidates,
    scored_docs,
    final_docs,
    methods,
):
    """리랭커가 매긴 순서대로, 조문마다 어디서 찾았고 몇 위였는지 정리한다."""

    before = {
        article_key(doc): rank
        for rank, doc in enumerate(
            unique_articles(candidates), start=1
        )
    }
    selected = {article_key(doc) for doc in final_docs}
    scores = {}
    for doc, score in scored_docs:
        scores.setdefault(article_key(doc), float(score))

    return [
        {
            **article_info(doc),
            # 어느 검색에도 없으면 다른 조문이 참조해서 추가된 것이다.
            "methods": [
                name
                for name, docs in methods.items()
                if article_key(doc) in map(article_key, docs)
            ],
            "before": before[article_key(doc)],
            "score": scores[article_key(doc)],
            "selected": article_key(doc) in selected,
        }
        for doc in unique_articles(
            [doc for doc, _ in scored_docs]
        )
    ]


# =========================================================
# Main RAG
# =========================================================

async def generate_chat_stream(
    query: str,
    history: List[Dict[str, str]],
    api_key: Optional[SecretStr] = None,
):

    try:

        credentials = (
            {"api_key": api_key} if api_key else {}
        )

        # =================================================
        # 1. History / 멀티턴 질의 해석
        # =================================================

        history = clean_history(
            history
        )

        search_query = await write_search_query(
            make_query_writer(**credentials),
            query,
            history,
        )
        question = search_query.question
        expanded_query = " ".join(
            [question, *search_query.keywords]
        )

        yield trace_event(
            "query",
            question=question,
            keywords=search_query.keywords,
        )

        # =================================================
        # 2. Dense + BM25 병렬 검색, 규칙 검색
        # =================================================

        queries = list(
            dict.fromkeys([question, expanded_query])
        )
        dense_results, bm25_results = await asyncio.gather(
            asyncio.to_thread(
                dense_search,
                OpenAIEmbeddings(
                    model=EMBEDDING_MODEL,
                    **credentials,
                ),
                queries,
            ),
            asyncio.to_thread(bm25_search, queries),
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
            question
        )

        title_rule_results = (
            title_rule_search(
                expanded_query
            )
        )

        methods = {
            "dense": dense_results,
            "bm25": bm25_results,
            "rule": unique_docs(
                article_rule_results
                + title_rule_results
            ),
        }

        yield trace_event(
            "search",
            methods={
                name: [
                    article_info(doc)
                    for doc in unique_articles(docs)
                ]
                for name, docs in methods.items()
            },
        )

        # =================================================
        # 3. RRF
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

        # =================================================
        # 4. 조문 cross-reference 확장
        # =================================================

        reference_docs = (
            find_cross_reference_docs(
                base_candidates,
                max_extra=2,
            )
        )

        candidates = unique_docs(
            base_candidates
            + reference_docs
        )

        candidates = candidates[
            :RERANK_MAX_CANDIDATES
        ]

        # =================================================
        # 5. Cross-Encoder reranking
        # =================================================

        scored_docs = []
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
                        question,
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

            # 관련 없는 조문은 1위라도 근거로 쓰지 않는다.
            # 조문 번호를 직접 적은 질문은 점수가 낮아도 1위를 남긴다.
            final_docs = [
                doc
                for index, (doc, score)
                in enumerate(scored_docs[:FINAL_DOCS])
                if score >= MIN_RERANK_SCORE
                or (index == 0 and article_rule_results)
            ]

            if article_rule_results and is_article_lookup(question):
                final_docs = [
                    doc
                    for doc, _ in scored_docs
                    if doc in article_rule_results
                ]

        yield trace_event(
            "rerank",
            docs=rerank_trace(
                candidates,
                scored_docs,
                final_docs,
                methods,
            ),
        )

        # 근거가 없으면 답을 지어내지 않도록 답변 모델을 부르지 않는다.
        if not final_docs:
            yield ndjson("answer", NO_EVIDENCE_ANSWER)
            yield ndjson("docs", [])
            return

        # =================================================
        # 6. 최종 규정 원문 구성
        # =================================================

        context_parts = []

        # 조각이 아니라 조문 전체를 준다. 예외나 뒤쪽 항이 빠지지 않게 하기 위해서다.
        for doc in unique_articles(final_docs):

            context_parts.append(
                f"[규정] {clean_source_name(doc.metadata['source'])}\n"
                f"[조문] {doc.metadata['article_label']}\n"
                f"[본문]\n{doc.metadata['body']}"
            )

        context_text = (
            "\n\n"
            "--------------------"
            "\n\n"
        ).join(
            context_parts
        )

        # =================================================
        # 7. GPT
        # =================================================

        system_prompt = """
당신은 한양대학교 학칙 안내 서비스입니다. 주어진 규정 원문만 근거로 답하세요.

답변 방식
1. 첫 문장에서 질문에 바로 답하세요. 묻지 않은 내용은 나열하지 마세요.
2. 간결하게 "~합니다"체로 쓰세요. 한두 문단이면 충분하고, 조건이 여러 개일 때만 목록을 쓰세요. "결론:" 같은 제목은 붙이지 마세요.
3. 예외는 답이 크게 달라지는 것만 짧게 덧붙이세요. 기간, 횟수, 학점의 한도를 묻는 질문이면 원문에서 그 한도에 산입하지 않거나 한도를 넘길 수 있는 경우를 찾아 함께 밝히세요. 캠퍼스마다 기준이 다르면 나눠서 알려 주세요.
4. 근거는 첫 문장에서 "다중전공 시행세칙 제7조에 따르면"처럼 규정명과 조문으로 밝히고, 끝에서 되풀이하지 마세요.

정확성
5. 등급, 점수, 학점의 범위와 "이상", "이하", "초과", "미만"은 원문 그대로 옮기세요. 범위를 숫자 하나로 줄이지 마세요.
6. 원문에서 확인되지 않는 내용은 추측하지 말고 "관련 규정에서 명확히 확인되지 않습니다."라고 하세요.
7. 삭제된 조항은 현행 기준으로 쓰지 마세요.
8. 답에 필요한 기준을 원문이 별표나 별지에 맡기고 있으면, 별표에서 정한다는 점을 반드시 알리고 [한양대학교 규정집](https://portal.hanyang.ac.kr/huas/iycy/ruleBook.do)에서 확인하도록 안내하세요. 원문에 기준이 적혀 있으면 이 안내와 링크를 붙이지 마세요.

대화
9. 이전 대화는 생략된 말을 이해하는 데만 쓰세요. 이전 답변과 규정 원문이 다르면 원문을 따르세요.
10. "제공된 자료", "검색 결과", "Context"처럼 내부 처리 과정을 드러내는 말은 쓰지 마세요.
11. 숫자 범위는 "200~300단위"처럼 쓰고 "~~"는 쓰지 마세요.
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

답하기 전에 근거로 쓸 호(1., 2., …)가 속한 항의 첫머리를 다시 읽고, 거기 적힌 조건과 산입 여부도 답에 반영하세요.
질문에 해당하지 않는 예외와 세부 조건은 나열하지 말고, 꼭 필요하면 한 문장으로 줄이세요.
""".strip(),
                    ),
                ]
            )
        )

        chain = (
            prompt
            | ChatOpenAI(
                model=MODEL_NAME,
                reasoning_effort=REASONING_EFFORT,
                **credentials,
            )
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

        doc_info = [
            {
                "source": clean_source_name(
                    doc.metadata["source"]
                ),
                "article_label": (
                    doc.metadata["article_label"]
                ),
                "date": doc.metadata["date"],
                "content": doc.metadata["body"],
            }
            for doc in unique_articles(final_docs)
        ]

        yield ndjson(
            "docs",
            doc_info,
        )

    except (
        AuthenticationError,
        PermissionDeniedError,
    ) as error:

        logger.warning("chat failed: %s", type(error).__name__)

        yield ndjson("error", "invalid_key")

    except RateLimitError as error:

        logger.warning("chat failed: %s", type(error).__name__)

        yield ndjson("error", "rate_limit")

    except Exception:

        # 자세한 원인은 서버 로그에만 남긴다.
        logger.exception("chat failed")

        yield ndjson(
            "error",
            "failed",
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
            req.api_key,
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