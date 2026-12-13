---
title: Hanyang Chatbot
emoji: 🌖
colorFrom: green
colorTo: red
sdk: docker
pinned: false
license: mit
short_description: 한양대학교 학칙 chatbot
---

# 한양대학교 학칙 안내 챗봇

한양대학교 학칙과 시행세칙 25개를 검색해, 근거 조문과 함께 답변하는 Hybrid RAG 챗봇입니다.

> 학습용 프로젝트이며 학교의 공식 서비스가 아닙니다. 중요한 내용은 학교 규정 원문과 담당 부서에서 확인하세요.

## 왜 만들었나

규정은 여러 페이지에 흩어져 있고, 키워드 검색은 "학교 쉬고 싶을 때"가 휴학을 뜻한다는 것을 알지 못합니다.
반대로 임베딩 검색만 쓰면 "제5조" 같은 조문 번호나 "LIONS칼리지" 같은 교내 고유명사를 놓칩니다.
그래서 의미, 키워드, 규칙 기반 검색을 함께 사용합니다.

## 동작 방식

```mermaid
flowchart TD
    Q[질문] --> C[이전 대화 반영 · 검색어 확장]
    C --> D[Dense<br/>OpenAI 임베딩]
    C --> B[BM25<br/>키워드]
    C --> R[규칙<br/>조문 번호 · 조문 제목]
    D --> F[RRF 순위 통합]
    B --> F
    R --> F
    F --> X[참조 조문 확장]
    X --> K[Cross-Encoder 재순위화<br/>bge-reranker-v2-m3]
    K --> G[gpt-6-luna 답변 + 근거 조문]
```

- **조문 단위 청킹:** 조문 하나를 한 청크로 만들고, 600자가 넘는 조문만 나눠 조각마다 조문 제목을 붙입니다.
- **사전 생성 인덱스:** 임베딩은 `index/embeddings.npz`에 저장합니다. 원문과 청킹 방식이 그대로면 시작할 때 임베딩 API를 호출하지 않습니다.
- **검색 과정 공개:** 단계별 검색 과정과 근거 조문을 화면에서 볼 수 있습니다.

## 구성

| 파일 | 역할 |
| --- | --- |
| `ingest.py` | 조문 분리, 임베딩 인덱스 생성 |
| `server.py` | 검색, 재순위화, 답변 생성 (FastAPI) |
| `app.py`, `style.css` | 채팅 화면 (Streamlit) |
| `data/` | 학칙 및 시행세칙 원문 |
| `index/` | 미리 만든 임베딩 인덱스 (Git LFS) |

## 로컬 실행

Python 3.11 이상과 Git LFS가 필요합니다. 처음 실행할 때 리랭커 모델(약 2.3GB)을 내려받습니다.

```bash
git lfs install
pip install -r requirements.txt
cp .env.example .env   # OPENAI_API_KEY와 APP_PASSWORD 입력
python server.py       # 터미널 1
streamlit run app.py   # 터미널 2
```

`data/`의 원문을 바꿨다면 `python ingest.py`로 인덱스를 다시 만드세요.

## 배포

`main`에 push하면 GitHub Actions(`.github/workflows/deploy.yml`)가 Hugging Face Space에 파일을 올리고, Space가 다시 빌드됩니다.

- GitHub Actions secret: `HF_TOKEN` (Space 쓰기 권한)
- Space secret: `OPENAI_API_KEY`, `APP_PASSWORD`
