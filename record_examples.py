"""첫 화면의 예시를 실제로 실행해 examples.json에 기록한다.

서버(server.py)를 켜 둔 상태에서 실행한다. 질문마다 OpenAI API를 호출한다.

    python record_examples.py        # 전부
    python record_examples.py 2 3    # 2번, 3번 예시만
"""

import json
import os
import sys
import time

import requests

from ingest import EXAMPLES_PATH, fingerprint, load_chunks

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000/chat")

# (보여 주려는 점, 이어서 묻는 질문들)
EXAMPLES = [
    ("일상 표현을 학칙 용어로 바꿔 찾기", ["학교 쉬고 싶은데 최대 얼마나 쉴 수 있어?"]),
    ("비슷한 조문 중에서 정답 고르기", ["C+ 받은 과목 다시 들으면 성적을 최고 어디까지 받을 수 있어?"]),
    ("이전 대화를 이어서 이해하기", ["다중전공은 몇 학점 들어야 해?", "그럼 부전공은?"]),
    ("조문 번호로 정확히 찾기", ["부전공 시행세칙 제4조 알려줘"]),
]


def record_turn(question, history):
    """이벤트마다 직전 이벤트로부터 걸린 시간을 함께 남긴다."""

    events = []
    last = time.perf_counter()

    with requests.post(
        BACKEND_URL,
        json={"query": question, "history": history},
        stream=True,
        timeout=180,
    ) as response:
        response.raise_for_status()
        # 이벤트가 도착하는 즉시 시간을 재기 위해 한 글자씩 읽는다.
        for line in response.iter_lines(chunk_size=1, decode_unicode=True):
            now = time.perf_counter()
            event = json.loads(line)
            if event["type"] == "error":
                raise RuntimeError(f"{question}: {event['content']}")
            events.append({"wait": round(now - last, 3), **event})
            last = now

    return {"question": question, "events": events}


def record_example(point, questions):
    turns = []
    history = []
    for question in questions:
        print("기록 중:", question)
        turn = record_turn(question, history)
        turns.append(turn)
        answer = "".join(e["content"] for e in turn["events"] if e["type"] == "answer")
        print(answer, "\n")
        history += [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ]
    return {"point": point, "turns": turns}


def main():
    numbers = [int(value) for value in sys.argv[1:]]
    examples = []
    if numbers:
        with open(EXAMPLES_PATH, encoding="utf-8") as f:
            examples = json.load(f)["examples"]

    for number in numbers or range(1, len(EXAMPLES) + 1):
        examples[number - 1:number] = [record_example(*EXAMPLES[number - 1])]
        # 도중에 실패해도 이미 기록한 예시는 남긴다.
        with open(EXAMPLES_PATH, "w", encoding="utf-8", newline="\n") as f:
            json.dump(
                {"fingerprint": fingerprint(load_chunks()), "examples": examples},
                f,
                ensure_ascii=False,
                indent=1,
            )


if __name__ == "__main__":
    main()
