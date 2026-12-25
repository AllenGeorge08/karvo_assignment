SHELL := /bin/bash
PYTHON ?= .venv/bin/python
UVICORN ?= .venv/bin/uvicorn
BACKEND_HOST ?= 0.0.0.0
BACKEND_PORT ?= 8000

.PHONY: help install backend frontend dev test test-backend test-integration test-frontend build docker-up docker-down clean

help:
	@echo "RoomVision targets:"
	@echo "  make install          Install backend (venv) and frontend (npm) dependencies"
	@echo "  make backend          Run FastAPI backend on $(BACKEND_HOST):$(BACKEND_PORT)"
	@echo "  make frontend         Run Vite dev server on http://localhost:5173"
	@echo "  make dev              Run backend and frontend together (Ctrl-C stops both)"
	@echo "  make test             Run backend, integration, and frontend test suites"
	@echo "  make test-backend     Run backend pytest suite"
	@echo "  make test-integration Run end-to-end API integration tests"
	@echo "  make test-frontend    Run frontend typecheck and vitest suite"
	@echo "  make build            Build the frontend production bundle"
	@echo "  make docker-up        Build and start Docker Compose stack"
	@echo "  make docker-down      Stop Docker Compose stack"
	@echo "  make clean            Remove local build/test caches"

install:
	@test -d .venv || python3 -m venv .venv
	$(PYTHON) -m pip install -r requirements.txt
	cd frontend && npm install

backend:
	$(UVICORN) app.main:app --app-dir backend --host $(BACKEND_HOST) --port $(BACKEND_PORT)

frontend:
	cd frontend && npm run dev

dev:
	@set -euo pipefail; \
	$(UVICORN) app.main:app --app-dir backend --host $(BACKEND_HOST) --port $(BACKEND_PORT) & \
	backend_pid=$$!; \
	(cd frontend && npm run dev) & \
	frontend_pid=$$!; \
	cleanup() { kill $$backend_pid $$frontend_pid 2>/dev/null || true; wait 2>/dev/null || true; }; \
	trap cleanup EXIT INT TERM; \
	wait -n $$backend_pid $$frontend_pid

test: test-backend test-integration test-frontend

test-backend:
	$(PYTHON) -m pytest backend/tests -q

test-integration:
	$(PYTHON) -m pytest integration_tests -q

test-frontend:
	cd frontend && npm run typecheck && npm test

build:
	cd frontend && npm run build

docker-up:
	docker compose up --build

docker-down:
	docker compose down

clean:
	rm -rf frontend/dist frontend/node_modules/.vite .pytest_cache
