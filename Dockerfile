FROM python:3.9-slim

# Hugging Face Spaces run containers as user 1000, who must be able to
# write training results (runs/, training_results.json, uploads/)
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=3 \
    FLWR_TELEMETRY_ENABLED=0 \
    PRIVAMED_BEHIND_PROXY=1 \
    PRIVAMED_TRAINING_COOLDOWN=120 \
    PRIVAMED_TRAINING_TIMEOUT=900

WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

COPY --chown=user . .

EXPOSE 7860

# one worker: training status is kept in memory by that process
CMD ["gunicorn", "--bind", "0.0.0.0:7860", "--workers", "1", "--threads", "4", "--timeout", "600", "app:app"]
