# syntax=docker/dockerfile:1

# Python 3.11.15 on Debian trixie (slim). Pinned by tag and digest for
# patch-level parity with the local uv-managed Python 3.11.15.
FROM python:3.11.15-slim-trixie@sha256:90744cff8f32887f075c47d747a173ff333e9e98801667af93c357fa9f5e28ff

# PyTorch accelerator profile: selects the matching extra from pyproject.toml.
# Supported values: cpu | cuda
ARG ACCELERATOR=cpu

RUN case "${ACCELERATOR}" in \
        cpu|cuda) echo "Building dl-labs image for ACCELERATOR=${ACCELERATOR}" ;; \
        *) echo "ERROR: invalid ACCELERATOR='${ACCELERATOR}' (expected: cpu or cuda)" >&2; exit 1 ;; \
    esac

# Pin uv to the same version used to generate uv.lock locally.
COPY --from=ghcr.io/astral-sh/uv:0.11.7@sha256:240fb85ab0f263ef12f492d8476aa3a2e4e1e333f7d67fbdd923d00a506a516a /uv /uvx /usr/local/bin/

# The virtual environment lives outside /app so that bind mounts under /app
# never hide it, and the host .venv is never used inside the container.
# uv must use the image's Python interpreter, never download its own.
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never \
    UV_PYTHON=/usr/local/bin/python3.11 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app

# Dependency layer: rebuilt only when the dependency definition changes.
# The PyTorch build (CPU or CUDA wheels) is selected by the accelerator extra;
# CUDA runtime libraries come from the locked wheels, so no GPU is needed at build time.
COPY pyproject.toml uv.lock .python-version README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --extra "${ACCELERATOR}" --no-install-project

# Unprivileged runtime user. /opt/venv stays root-owned and read-only for it.
RUN useradd --create-home --uid 1000 --shell /bin/bash labuser \
    && chown labuser:labuser /app

USER labuser

ENV DL_LABS_ACCELERATOR=${ACCELERATOR}

EXPOSE 8888

# Token authentication stays enabled: Jupyter generates a random token at startup
# and prints the access URL to the container logs.
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--ServerApp.root_dir=/app"]
