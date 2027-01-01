from django.urls import path

from . import manage_views, views

urlpatterns = [
    path("pets/", views.PetList.as_view()),
    path("pets/<int:pk>/", views.PetPage.as_view()),
    path("pets/<int:pet_id>/sponsor/", views.sponsor),
    path("pets/<int:pet_id>/updates/", views.add_update),
    path("pets/<int:pet_id>/adopted/", views.set_adopted),
    path("pets/<int:pet_id>/photos/", views.add_photo),
    path("photos/<uuid:photo_id>/", views.remove_photo),
    path("shelter/pets/", views.shelter_pets),
    path("sponsorships/", views.my_sponsorships),
    path("groups/", views.groups),
    path("pledges/", views.pledge),
    path("manage/", manage_views.overview),
    path("manage/shelters/<int:shelter_id>/", manage_views.shelter),
    path("manage/photos/<uuid:photo_id>/", manage_views.photo),
    path("session/", views.session),
    path("session/login/", views.SignIn.as_view()),
    path("session/register/", views.Register.as_view()),
]
