#!/bin/sh
# Container start: a secret key kept in the volume if none is given, then the database, then the server.
set -e
if [ -z "$DJANGO_SECRET_KEY" ]; then
  [ -s /data/secret_key ] || (umask 077 && python -c "import secrets; print(secrets.token_urlsafe(50))" > /data/secret_key)
  DJANGO_SECRET_KEY=$(cat /data/secret_key)
  export DJANGO_SECRET_KEY
fi
python manage.py migrate -v 0
python manage.py seed_demo
python manage.py refresh_risks
# One process: the limits on payments and sign-ins are counted in its memory.
exec gunicorn config.wsgi --bind 0.0.0.0:8000 --workers 1 --threads 8 --no-control-socket --access-logfile -
