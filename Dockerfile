FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml ./
COPY src ./src
COPY examples ./examples
COPY baselines ./baselines

RUN pip install --no-cache-dir -e .

ENV PYTHONPATH=/app/src

CMD ["python", "-m", "examples.demo"]
