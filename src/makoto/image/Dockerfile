# The sandbox for generated code. Built by `makoto build-image`.
FROM python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76

COPY requirements.txt /requirements.txt
# Every file is checked against its hash, so the extra index can't substitute a package.
RUN pip install --no-cache-dir --root-user-action=ignore --require-hashes \
    --extra-index-url https://download.pytorch.org/whl/cu132 -r /requirements.txt

# The root filesystem is read-only when code runs, so caches and settings go to /tmp.
ENV HOME=/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /tmp
USER 65534:65534
