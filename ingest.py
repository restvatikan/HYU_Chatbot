"""학칙 원문을 조문 단위로 나누고 임베딩 인덱스를 만든다.

인덱스(index/embeddings.npz)는 저장소에 포함한다.
data/ 나 청킹 방식이 바뀌었을 때만 `python ingest.py`가 OpenAI API를 호출한다.
"""

import glob
import hashlib
import json
import os
import re

import numpy as np
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

DATA_DIR = "./data"
INDEX_PATH = "./index/embeddings.npz"
EXAMPLES_PATH = "./examples.json"
EMBEDDING_MODEL = "text-embedding-3-small"

# 조문 제목 줄: "제4조(이수학점)", "제6조의2(학위수여)", "제2조", "제74조 내지 제76조"
HEADING_RE = re.compile(
    r"^[^\S\n]*제\s*(\d+)\s*조(?:의\s*(\d+))?"
    r"[^\S\n]*(?:\((.+)\)|내지[^\n]*조)?[^\S\n]*$",
    re.MULTILINE,
)

# 장/절 제목 줄: "제9장 휴학, 자퇴 및 제적"
CHAPTER_RE = re.compile(
    r"^[^\S\n]*제\s*\d+\s*[장절](?:\s[^\n]*)?$",
    re.MULTILINE,
)

# 본문이 "삭제 <2018.12.7.>"뿐인 조문
DELETED_RE = re.compile(r"삭제(?:\s*<[^>]*>)*")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=600,
    chunk_overlap=100,
    separators=["\n", " ", ""],
)


def clean_text(text):
    lines = (line.strip() for line in text.splitlines())
    return "\n".join(line for line in lines if line)


def split_articles(text, source):
    """조문 하나를 한 청크로 만든다. 긴 조문만 나누고, 나눈 조각마다 제목을 붙인다."""

    text = CHAPTER_RE.sub("", text)
    headings = list(HEADING_RE.finditer(text))
    docs = []

    for i, match in enumerate(headings):
        end = headings[i + 1].start() if i + 1 < len(headings) else len(text)
        heading = match.group(0).strip()
        body = clean_text(text[match.end():end])

        number, sub_number, title = match.groups()
        metadata = {
            "source": source,
            "article_id": f"{number}의{sub_number}" if sub_number else number,
            "article_title": title or "",
            "article_label": heading,
            "deleted": bool(DELETED_RE.fullmatch(body)),
            # 검색은 조각으로 하고, 답변에는 조문 전체를 쓴다.
            "body": body,
        }

        for part in text_splitter.split_text(body) or [""]:
            docs.append(
                Document(
                    page_content=f"{heading}\n{part}".strip(),
                    metadata=dict(metadata),
                )
            )

    return docs


def read_rule(path):
    """규정 파일을 첫 줄("개정일: 2025-09-01")과 본문으로 나눈다."""

    with open(path, encoding="utf-8") as f:
        date, _, text = f.read().partition("\n")
    return date, text


def load_chunks():
    docs = []

    for path in sorted(glob.glob(os.path.join(DATA_DIR, "*.txt"))):
        source = os.path.basename(path).removesuffix(".txt")
        date, text = read_rule(path)
        for doc in split_articles(text, source):
            doc.metadata["date"] = date
            docs.append(doc)

    if not docs:
        raise RuntimeError(f"{DATA_DIR}에서 학칙 원문을 찾지 못했습니다.")

    return docs


def index_text(doc):
    """임베딩과 BM25에 넣는 텍스트. 어느 규정의 조문인지 함께 담는다."""

    return f"{doc.metadata['source'].replace('_', ' ')}\n{doc.page_content}"


def fingerprint(docs):
    digest = hashlib.sha256(EMBEDDING_MODEL.encode())
    for doc in docs:
        digest.update(b"\0" + index_text(doc).encode())
    return digest.hexdigest()


def load_vectors(docs):
    """현재 청크와 일치하는 인덱스를 읽는다. 없거나 오래됐으면 None."""

    if not os.path.exists(INDEX_PATH):
        return None

    with np.load(INDEX_PATH) as index:
        if str(index["fingerprint"]) != fingerprint(docs):
            return None
        return index["vectors"]


def build_index():
    docs = load_chunks()

    if load_vectors(docs) is not None:
        print(f"✅ Index is up to date ({len(docs)} chunks). Skipping embedding.")
        return

    print(f"🚀 Embedding {len(docs)} chunks...")
    vectors = OpenAIEmbeddings(model=EMBEDDING_MODEL).embed_documents(
        [index_text(doc) for doc in docs]
    )

    os.makedirs(os.path.dirname(INDEX_PATH), exist_ok=True)
    np.savez(
        INDEX_PATH,
        vectors=np.asarray(vectors, dtype=np.float32),
        fingerprint=fingerprint(docs),
    )
    print(f"✅ Saved {INDEX_PATH}")


def check_examples():
    """첫 화면의 예시가 지금의 규정으로 기록한 것인지 확인한다."""

    if not os.path.exists(EXAMPLES_PATH):
        return
    with open(EXAMPLES_PATH, encoding="utf-8") as f:
        recorded = json.load(f)["fingerprint"]
    if recorded != fingerprint(load_chunks()):
        print("⚠️ 규정이 바뀌어 예시가 오래됐습니다. `python record_examples.py`로 다시 기록하세요.")


if __name__ == "__main__":
    load_dotenv()
    build_index()
    check_examples()
