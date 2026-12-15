FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY schema.sql ./
COPY src ./src
COPY data ./data

EXPOSE 8000

CMD ["uvicorn", "src.api.app:create_fastapi_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
