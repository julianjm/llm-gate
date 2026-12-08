FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt /app/
RUN pip install --no-cache-dir -r requirements.txt

COPY store.py gateway.py admin.py main.py safeguards.py maintenance.py ui.html /app/

ENV DATA_DIR=/var/lib/llm-gate
RUN mkdir -p /var/lib/llm-gate

ENTRYPOINT ["python3", "-u", "/app/main.py"]
