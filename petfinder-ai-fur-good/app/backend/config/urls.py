from django.urls import include, path
from pets import pages, photos

urlpatterns = [
    path("api/", include("pets.urls")),
    path("", pages.home), path("p/<int:pet_id>/", pages.pet), path("photos/<uuid:photo_id>.jpg", photos.show),
]
