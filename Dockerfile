# syntax=docker/dockerfile:1
#
# RoomVision multi-target Dockerfile (CPU-only, no GPU/external models).
#
# Targets:
#   backend   FastAPI + FFmpeg/OpenCV/Trimesh API server (python:3.12-slim)
#   frontend  Nginx serving the built Vite SPA and proxying /api to backend:8000

# ---------------------------------------------------------------------------
# Backend: Python 3.12 + FFmpeg (CPU-only)
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS backend

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STORAGE_DIR=/data

# FFmpeg for video probing/decoding; libglib2.0-0/libgomp1 support OpenCV wheels.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ffmpeg \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY backend ./backend
RUN mkdir -p /data

EXPOSE 8000

# Single CPU worker: background tasks run in-process; do not scale workers
# without replacing the in-process room locks/job model.
CMD ["uvicorn", "app.main:app", "--app-dir", "backend", "--host", "0.0.0.0", "--port", "8000"]

# ---------------------------------------------------------------------------
# Frontend build: Node 20 + Vite production bundle
# ---------------------------------------------------------------------------
FROM node:20-alpine AS frontend-build

WORKDIR /web

COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci

COPY frontend/ ./
RUN npm run build

# ---------------------------------------------------------------------------
# Frontend runtime: Nginx static server + same-origin /api reverse proxy
# ---------------------------------------------------------------------------
FROM nginx:1.27-alpine AS frontend

COPY --from=frontend-build /web/dist /usr/share/nginx/html

# Uploads can be large (MAX_VIDEO_SIZE_MB); SfM/bundle processing can be slow.
RUN printf '%s\n' \
    'server {' \
    '    listen 80;' \
    '    server_name _;' \
    '    root /usr/share/nginx/html;' \
    '    index index.html;' \
    '    client_max_body_size 512m;' \
    '' \
    '    location /api/ {' \
    '        proxy_pass http://backend:8000;' \
    '        proxy_http_version 1.1;' \
    '        proxy_set_header Host $host;' \
    '        proxy_set_header X-Real-IP $remote_addr;' \
    '        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;' \
    '        proxy_set_header X-Forwarded-Proto $scheme;' \
    '        proxy_request_buffering off;' \
    '        proxy_read_timeout 600s;' \
    '        proxy_send_timeout 600s;' \
    '    }' \
    '' \
    '    location / {' \
    '        try_files $uri $uri/ /index.html;' \
    '    }' \
    '}' \
    > /etc/nginx/conf.d/default.conf

EXPOSE 80
