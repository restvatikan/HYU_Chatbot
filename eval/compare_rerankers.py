"""리랭커 비교. OpenAI API를 쓰지 않는다.

질문마다 정답 조문과 BM25 상위 조문을 섞어 리랭커에게 주고,
정답 조문을 몇 위로 올리는지와 실행한 컴퓨터의 CPU 속도를 잰다.

    python eval/compare_rerankers.py
"""

import json
import os
import statistics
import sys
import time
from pathlib import Path

import tiktoken
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ingest import index_text, load_chunks  # noqa: E402

MODELS = [
    "BAAI/bge-reranker-v2-m3",
    "nlpai-lab/KURE-Reranker-nano",
    "CheezOne/reranker-chinese-japanese-korean-small",
]
RESULTS = ROOT / "eval/results.jsonl"
BM25_NEGATIVES = 20
TIMED_CANDIDATES = 8
TIMED_QUESTIONS = 10

torch.set_num_threads(os.cpu_count())


def article_key(doc):
    return f"{doc.metadata['source']}:{doc.metadata['article_id']}"


def build_pools():
    docs = [doc for doc in load_chunks() if not doc.metadata["deleted"]]
    encode = tiktoken.get_encoding("cl100k_base").encode
    bm25 = BM25Okapi([encode(index_text(doc)) for doc in docs])

    lines = (ROOT / "eval/questions.jsonl").read_text(encoding="utf-8").splitlines()
    for item in map(json.loads, lines):
        answers = set(item["answers"])
        scores = bm25.get_scores(encode(item["question"]))
        negatives = [
            docs[i]
            for i in (-scores).argsort()
            if article_key(docs[i]) not in answers
        ][:BM25_NEGATIVES]
        # 정답을 뒤에 두어 동점일 때 유리해지지 않게 한다.
        yield item["question"], answers, negatives + [
            doc for doc in docs if article_key(doc) in answers
        ]


def evaluate(model, question, answers, pool, timed):
    pairs = [[question, index_text(doc)] for doc in pool]
    scores = model.predict(pairs, batch_size=8, show_progress_bar=False).tolist()
    ranked = sorted(zip(scores, pool), key=lambda x: -x[0])
    result = {
        "rank": next(
            i for i, (_, doc) in enumerate(ranked, 1) if article_key(doc) in answers
        ),
        "top": [[article_key(doc), round(score, 4)] for score, doc in ranked[:6]],
    }
    if timed:
        start = time.perf_counter()
        model.predict(pairs[:TIMED_CANDIDATES], batch_size=8, show_progress_bar=False)
        result["seconds"] = round(time.perf_counter() - start, 3)
    return result


def main():
    pools = list(build_pools())
    results = {}
    if RESULTS.exists():
        for row in map(json.loads, RESULTS.read_text(encoding="utf-8").splitlines()):
            results[row["model"], row["question"]] = row

    for name in sys.argv[1:] or MODELS:
        # 이미 잰 질문은 건너뛰므로 중간에 끊겨도 이어서 돌릴 수 있다.
        todo = [
            (index, pool)
            for index, pool in enumerate(pools)
            if (name, pool[0]) not in results
        ]
        if todo:
            model = CrossEncoder(name, max_length=512, device="cpu")
            # 첫 호출은 느리므로 속도를 재기 전에 한 번 돌려 둔다.
            model.predict([["준비", "준비"]] * 8, show_progress_bar=False)

        for index, (question, answers, pool) in todo:
            row = {"model": name, "question": question} | evaluate(
                model, question, answers, pool, index < TIMED_QUESTIONS
            )
            results[name, question] = row
            with RESULTS.open("a", encoding="utf-8", newline="\n") as file:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")

        rows = [results[name, pool[0]] for pool in pools]
        ranks = [row["rank"] for row in rows]
        seconds = statistics.median(r["seconds"] for r in rows if "seconds" in r)
        print(
            f"{name}: 1위 정답 {sum(r == 1 for r in ranks)}/{len(ranks)}, "
            f"4위 안 정답 {sum(r <= 4 for r in ranks)}/{len(ranks)}, "
            f"MRR {sum(1 / r for r in ranks) / len(ranks):.3f}, "
            f"후보 {TIMED_CANDIDATES}개 {seconds:.2f}초",
            flush=True,
        )
        for row in rows:
            if row["rank"] > 1:
                print(f"  {row['rank']}위: {row['question']} (1위 {row['top'][0][0]})")


if __name__ == "__main__":
    main()
