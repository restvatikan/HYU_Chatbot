FROM python:3.11-slim

# Hugging Face Spaces는 UID 1000으로 컨테이너를 실행한다.
RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:$PATH"

WORKDIR /app

# CPU 전용 torch를 먼저 설치해 CUDA 패키지를 받지 않는다.
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir torch==2.9.0 --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

# 리랭커(약 0.6GB)를 이미지에 포함해 시작할 때마다 받지 않는다.
RUN python -c "from sentence_transformers import CrossEncoder; CrossEncoder('nlpai-lab/KURE-Reranker-nano')"
ENV HF_HUB_OFFLINE=1

COPY --chown=user . .

EXPOSE 7860

CMD ["bash", "start.sh"]
