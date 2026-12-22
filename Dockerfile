# Runs the curator itself inside a container for an extra isolation layer
# around the sandbox subprocess (defense in depth, not a substitute for
# the in-process rlimits in sandbox.py).
FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY data/ data/
COPY config.yaml ./
RUN pip install --no-cache-dir -e .

# Run as a non-root user; candidate code never needs root.
RUN useradd --create-home taskforge
USER taskforge

ENTRYPOINT ["python", "-m", "taskforge.cli"]
CMD ["--config", "config.yaml"]
