#!/bin/sh
set -eu

# Ensure configured storage directory exists and is writable by the container user.
if [ -n "${STORAGE_DIR:-}" ]; then
    if ! mkdir -p "${STORAGE_DIR}" 2>/dev/null; then
        echo "ERROR: Cannot create STORAGE_DIR='${STORAGE_DIR}' as uid=$(id -u) gid=$(id -g)." >&2
        echo "Verify persistent disk mount ownership and permissions." >&2
        exit 1
    fi
    if [ ! -w "${STORAGE_DIR}" ]; then
        echo "ERROR: STORAGE_DIR='${STORAGE_DIR}' is not writable by uid=$(id -u) gid=$(id -g)." >&2
        echo "Verify persistent disk mount ownership and permissions." >&2
        exit 1
    fi
fi

# Ensure Hugging Face cache directory exists when configured.
if [ -n "${HF_HOME:-}" ]; then
    mkdir -p "${HF_HOME}" 2>/dev/null || true
fi

# Run startup migrations unless disabled (e.g., when Render Pre-Deploy runs alembic)
# or when the container was explicitly invoked with an alembic command.
if [ "${RUN_MIGRATIONS_ON_STARTUP:-true}" = "true" ] && [ "${1:-}" != "alembic" ]; then
    echo "Applying database migrations..."
    alembic upgrade head
fi

if [ "$#" -gt 0 ]; then
    exec "$@"
fi

BIND_PORT="${PORT:-8000}"
WORKERS="${UVICORN_WORKERS:-1}"
# Default to loopback only so local dev never trusts spoofed X-Forwarded-For headers.
# In Render production, render.yaml sets RFC-1918 private proxy CIDRs instead of '*'.
PROXY_ALLOW_IPS="${FORWARDED_ALLOW_IPS:-127.0.0.1}"

exec uvicorn app.main:app \
    --host 0.0.0.0 \
    --port "${BIND_PORT}" \
    --workers "${WORKERS}" \
    --proxy-headers \
    --forwarded-allow-ips="${PROXY_ALLOW_IPS}"
