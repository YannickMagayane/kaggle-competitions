from django.contrib import admin

from .models import Pet, Shelter, Sponsorship

admin.site.register([Shelter, Pet, Sponsorship])
