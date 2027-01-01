FROM node:22-alpine AS interface
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
COPY shared/ ../shared/
# The engine of the networks comes from a CDN (network.ts): no need to ship it.
RUN npm run build && rm -f dist/assets/*.wasm

FROM python:3.12-slim
LABEL app=parrain-animal
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 DJANGO_DB=/data/db.sqlite3
WORKDIR /app/backend
COPY backend/requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY backend/ ./
COPY shared/ ../shared/
COPY --from=interface /app/frontend/dist ../frontend/dist
RUN DJANGO_DEBUG=1 python manage.py collectstatic --noinput -v 0 \
    && python -m whitenoise.compress -q ../frontend/dist \
    && useradd --uid 10001 --no-create-home app && mkdir /data && chown app /data
USER app
VOLUME /data
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD ["python", "healthcheck.py"]
ENTRYPOINT ["sh", "start.sh"]
