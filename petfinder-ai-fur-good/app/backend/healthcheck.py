"""Fails when the site does not answer. Used by Docker."""
import urllib.request

request = urllib.request.Request("http://127.0.0.1:8000/api/pets/", headers={"X-Forwarded-Proto": "https"})
urllib.request.urlopen(request, timeout=4)
