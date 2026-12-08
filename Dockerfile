FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt /app/
RUN pip install --no-cache-dir -r requirements.txt

COPY store.py gateway.py admin.py main.py safeguards.py maintenance.py ui.html /app/

# Runs as an unprivileged user. A bind-mounted data directory must be
# writable by it: chown -R 10001:10001 ./data
ENV DATA_DIR=/var/lib/llm-gate
RUN useradd --system --uid 10001 --no-create-home llm-gate \
 && mkdir -p /var/lib/llm-gate && chown llm-gate:llm-gate /var/lib/llm-gate
USER 10001:10001

ENTRYPOINT ["python3", "-u", "/app/main.py"]
