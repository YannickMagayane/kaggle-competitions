from django.urls import path

from . import views

urlpatterns = [
    path("pets/", views.PetList.as_view()),
    path("pets/<int:pk>/", views.PetPage.as_view()),
    path("pets/<int:pet_id>/sponsor/", views.sponsor),
    path("pets/<int:pet_id>/updates/", views.add_update),
    path("pets/<int:pet_id>/adopted/", views.set_adopted),
    path("shelter/pets/", views.shelter_pets),
    path("sponsorships/", views.my_sponsorships),
    path("groups/", views.groups),
    path("pledges/", views.pledge),
    path("session/", views.session),
    path("session/login/", views.SignIn.as_view()),
]
