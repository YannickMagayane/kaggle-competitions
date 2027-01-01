from django.urls import path

from . import views

urlpatterns = [
    path("pets/", views.PetList.as_view()),
    path("pets/<int:pet_id>/sponsor/", views.sponsor),
    path("session/", views.session),
    path("session/login/", views.SignIn.as_view()),
]
