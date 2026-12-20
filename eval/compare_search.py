"""검색 방식별로 정답 조문을 상위 4개 안에 찾는지 잰다.

서버가 질문을 처리하면서 내보내는 검색 과정 기록을 그대로 채점한다.
규정이 있는 질문은 근거를 고른 데서 멈추고, 규정에 없는 질문(answers가 빈 질문)은
답변까지 받는다. 질문마다 OpenAI API를 2~3회 호출한다.

실행: python eval/compare_search.py
"""

import asyncio
import json
import sys
from contextlib import aclosing
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import server  # noqa: E402

TOP_K = 4
METHODS = {
    "dense": "의미 검색",
    "bm25": "키워드 검색",
    "rrf": "세 검색 결합",
    "final": "결합 + 리랭커(최종)",
}
KEYS = {
    (info["source"], info["article"]): ":".join(server.article_key(doc))
    for doc in server.doc_store
    for info in [server.article_info(doc)]
}
OUTPUT = ROOT / "eval/search_results.jsonl"


def keys(docs):
    """화면에 보여 줄 이름을 questions.jsonl의 "규정 파일명:조문 번호"로 바꾼다."""
    return [KEYS[doc["source"], doc["article"]] for doc in docs]


async def run(question, answers):
    result = {"question": question, "answers": answers}
    async with aclosing(server.generate_chat_stream(question, [])) as stream:
        async for line in stream:
            event = json.loads(line)
            if event["type"] == "error":
                raise RuntimeError(event["content"])
            if event["type"] == "answer":
                result["answer"] = result.get("answer", "") + event["content"]
            if event["type"] != "trace":
                continue
            data = event["content"]
            if data["step"] == "query":
                result["keywords"] = data["keywords"]
            elif data["step"] == "search":
                for name in ("dense", "bm25"):
                    result[name] = keys(data["methods"][name])[:TOP_K]
            elif data["step"] == "rerank":
                docs = data["docs"]
                result["rrf"] = keys(sorted(docs, key=lambda d: d["before"]))[:TOP_K]
                result["final"] = keys(d for d in docs if d["selected"])
                result["top_score"] = round(docs[0]["score"], 4) if docs else 0
                if answers:
                    break
    return result


def report(name, results):
    print(f"\n{name} ({len(results)}문항)")
    for method, label in METHODS.items():
        ranks = [
            next((i for i, key in enumerate(r[method], 1) if key in r["answers"]), 0)
            for r in results
        ]
        found = sum(rank > 0 for rank in ranks)
        mrr = sum(1 / rank for rank in ranks if rank) / len(ranks)
        print(f"  {label}: 상위 {TOP_K} 포함 {found}/{len(ranks)}, MRR {mrr:.3f}")
    print("  근거를 하나도 못 고른 질문:", sum(not r["final"] for r in results))


async def main():
    results = []
    with OUTPUT.open("w", encoding="utf-8", newline="\n") as output:
        for file in ("questions.jsonl", "questions_new.jsonl"):
            for line in (ROOT / "eval" / file).read_text(encoding="utf-8").splitlines():
                results.append(await run(**json.loads(line)))
                output.write(json.dumps(results[-1], ensure_ascii=False) + "\n")
                output.flush()

    report("규정에 관한 질문", [r for r in results if r["answers"]])

    print("\n규정에 없는 질문")
    for r in results:
        if not r["answers"]:
            print(f"  근거 {len(r['final'])}개 ({r['top_score']}) {r['question']}\n    → {r['answer']}")


if __name__ == "__main__":
    asyncio.run(main())
