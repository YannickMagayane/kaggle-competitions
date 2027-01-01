from django.contrib import admin
from django.urls import include, path
from pets import pages

urlpatterns = [path("admin/", admin.site.urls), path("api/", include("pets.urls")), path("", pages.home), path("p/<int:pet_id>/", pages.pet)]
