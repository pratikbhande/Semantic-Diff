FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && apt-get install -y git build-essential
COPY pyproject.toml .
RUN pip install --no-cache-dir -e ".[full]"
COPY semantic_diff/ semantic_diff/
VOLUME ["/root/.cache/semantic_diff"]
ENTRYPOINT ["semantic-diff"]
