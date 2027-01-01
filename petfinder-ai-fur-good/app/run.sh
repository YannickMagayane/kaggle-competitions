#!/bin/sh
# Starts the app on this computer: http://127.0.0.1:5173 (Ctrl+C stops both servers).
set -e
cd "$(dirname "$0")"
export DJANGO_DEBUG=1
DJANGO="uv run -q --no-project --python 3.12 --with-requirements backend/requirements.txt python backend/manage.py"
[ -d frontend/node_modules ] || (cd frontend && npm ci)
$DJANGO migrate -v 0
$DJANGO seed_demo
trap 'kill 0' INT TERM EXIT
$DJANGO runserver 127.0.0.1:8000 &
cd frontend && npm run dev
