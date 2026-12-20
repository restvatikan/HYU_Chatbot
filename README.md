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

# 학칙문답

**학칙문답**은 한양대학교 학칙과 시행세칙 47개(2026년 12월 기준)를 검색해, 근거 조문과 함께 답변하는 Hybrid RAG 챗봇입니다.

**[바로 써 보기](https://restvatikan-hanyang-chatbot.hf.space)**: 첫 화면의 예시는 API 키나 비밀번호 없이 볼 수 있습니다.

> 학습용 프로젝트이며 학교의 공식 서비스가 아닙니다. 중요한 내용은 학교 규정 원문과 담당 부서에서 확인하세요.

## 왜 만들었나

규정은 여러 페이지에 흩어져 있고, 키워드 검색은 "학교 쉬고 싶을 때"가 휴학을 뜻한다는 것을 알지 못합니다.
반대로 임베딩 검색만 쓰면 "제5조" 같은 조문 번호나 "LIONS칼리지" 같은 교내 고유명사를 놓칩니다.
그래서 의미, 키워드, 규칙 기반 검색을 함께 사용합니다.

## 동작 방식

```mermaid
flowchart TD
    Q[질문] --> C[gpt-6-luna 질의 작성<br/>이전 대화 반영 · 학칙 용어로 확장]
    C --> D[Dense<br/>OpenAI 임베딩]
    C --> B[BM25<br/>키워드]
    C --> R[규칙<br/>조문 번호 · 조문 제목]
    D --> F[RRF 순위 통합]
    B --> F
    R --> F
    F --> X[참조 조문 확장]
    X --> K[Cross-Encoder 재순위화<br/>KURE-Reranker-nano]
    K --> G[gpt-6-luna 답변 + 근거 조문]
```

- **조문 단위 청킹:** 조문 하나를 한 청크로 만들고, 600자가 넘는 조문만 나눠 조각마다 조문 제목을 붙입니다. 검색은 조각으로 하고, 답변에는 조문 전체를 넣어 뒤쪽 예외가 빠지지 않게 합니다.
- **질의 작성:** "학교 쉬고 싶은데"를 "휴학, 휴학기간"처럼 학칙 용어로 넓힙니다. 출력은 Pydantic 스키마(Structured Outputs)로 고정하고, 호출이 실패하면 원래 질문만으로 검색합니다.
- **한국어 BM25:** 한글을 두 글자씩 겹쳐 잘라 "휴학은"과 "휴학기간"이 서로 만나게 합니다.
- **근거 선별:** 리랭커 점수가 0.1보다 낮은 조문은 답변 근거에서 뺍니다.
- **사전 생성 인덱스:** 임베딩은 `index/embeddings.npz`에 저장합니다. 원문과 청킹 방식이 그대로면 시작할 때 임베딩 API를 호출하지 않습니다.
- **검색 과정 시각화:** 검색 방법마다 어떤 조문을 찾았고, 리랭커가 순위를 어떻게 바꿔 무엇을 골랐는지 화면에서 볼 수 있습니다. 답변 뒤에도 요약이 남습니다.

## 이용 방식

| 방법 | 비용 |
| --- | --- |
| **예시 보기:** 실제 실행 기록(검색 과정, 점수, 답변)을 같은 화면으로 재생 | 없음 |
| **내 OpenAI API 키로 질문** | 키 주인이 부담 |
| **비밀번호로 질문** | 운영자가 부담 |

방문자의 API 키는 접속 중인 세션 메모리에만 두고, 파일이나 로그에 남기지 않습니다.

## 규정 데이터

- 본문만 저장합니다. 부칙, 별표, 별지는 빼고, 별표에서 정하는 내용은 규정집에서 확인하도록 안내합니다.
- `<개정 2006.6.13., …>` 같은 개정 이력은 지우고 최종 개정일만 남겨, 근거 조문과 함께 보여 줍니다.
- 본문 속 표는 합쳐진 칸의 값을 채워 한 행을 한 줄로 바꿉니다.

## 검색 성능 실험

학생이 물을 법한 질문 40개와 정답 조문을 짝지은 세트(`eval/questions.jsonl`)로 로컬에서 비교했습니다. 질문과 정답은 LLM으로 초안을 만들었고, 문항 수가 적어 한두 문항 차이는 우열로 보기 어렵습니다. 결과는 규정을 47개로 늘리기 전, 25개일 때 측정한 값입니다.

### 리랭커

정답 조문과 BM25 상위 조문 20개를 섞어 주고 순위를 매기게 했습니다. (Core Ultra 7 258V, CPU 8코어)

| 모델 | 파라미터 | 1위 정답 | 4위 안 정답 | MRR | 후보 8개 처리 |
| --- | --- | --- | --- | --- | --- |
| BAAI/bge-reranker-v2-m3 (이전) | 568M | 35/40 | 40/40 | 0.927 | 4.40초 |
| **nlpai-lab/KURE-Reranker-nano (채택)** | 149M | 34/40 | 39/40 | 0.904 | 2.24초 |
| CheezOne/reranker-chinese-japanese-korean-small | 141M | 34/40 | 39/40 | 0.903 | 1.37초 |

세 모델의 정확도는 비슷했습니다. 그중 이전 모델보다 약 2배 빠르고, [공개 한국어 벤치마크](https://github.com/instructkr/reranker-simple-benchmark) 9종 평균에서도 이전 모델보다 높은(0.876, 이전 모델 0.852) KURE를 골랐습니다.

### BM25 토큰화

질문 원문만으로 검색했을 때 정답 조문이 상위 6개에 든 비율입니다.

| 토큰화 | 6위 안 정답 |
| --- | --- |
| tiktoken (이전) | 21/40 |
| **한글 두 글자 단위 (채택)** | 32/40 |

## 구성

| 파일 | 역할 |
| --- | --- |
| `ingest.py` | 조문 분리, 임베딩 인덱스 생성 |
| `server.py` | 검색, 재순위화, 답변 생성 (FastAPI) |
| `app.py`, `style.css` | 채팅 화면 (Streamlit) |
| `about.html` | 작동 원리 화면의 내용 |
| `record_examples.py`, `examples.json` | 첫 화면 예시의 실행 기록 |
| `eval/` | 평가 질문 세트, 리랭커 비교 스크립트 |
| `data/` | 학칙 및 시행세칙 본문 |
| `index/` | 미리 만든 임베딩 인덱스 (Git LFS) |

## 로컬 실행

Python 3.11 이상과 Git LFS가 필요합니다. 처음 실행할 때 리랭커 모델(약 0.6GB)을 내려받습니다.

```bash
git lfs install
pip install -r requirements.txt
cp .env.example .env   # OPENAI_API_KEY와 APP_PASSWORD 입력
python server.py       # 터미널 1
streamlit run app.py   # 터미널 2
```

규정이 개정되면 `data/`의 txt를 고친 뒤 아래 순서로 갱신합니다. 1번과 3번은 OpenAI API를 호출합니다.

```bash
python ingest.py           # 1. 인덱스 다시 만들기
python server.py           # 2. 서버 실행 (다른 터미널)
python record_examples.py  # 3. 예시 다시 기록하기
```

`about.html`에 적힌 조문 수와 기준 월도 함께 고칩니다.

## 배포

`main`에 push하면 GitHub Actions(`.github/workflows/deploy.yml`)가 Hugging Face Space에 파일을 올리고, Space가 다시 빌드됩니다.

- GitHub Actions secret: `HF_TOKEN` (Space 쓰기 권한)
- Space secret: `OPENAI_API_KEY`, `APP_PASSWORD`
