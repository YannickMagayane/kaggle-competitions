"""What the managers of the site can do: see the shelters, suspend one, and remove a photo. Staff accounts only."""
from django.db.models import Count, Sum
from rest_framework import serializers, status
from rest_framework.decorators import api_view, permission_classes
from rest_framework.generics import get_object_or_404
from rest_framework.permissions import IsAdminUser
from rest_framework.response import Response

from . import photos
from .models import Pet, Photo, Shelter, Sponsorship


def describe(shelter):
    return {"id": shelter.pk, "name": shelter.name, "city": shelter.city, "account": shelter.owner.username, "active": shelter.active,
            "created": shelter.created, "pets": shelter.pet_count}


def shelters():
    return Shelter.objects.select_related("owner").annotate(pet_count=Count("pets")).order_by("-created", "-id")


@api_view(["GET"])
@permission_classes([IsAdminUser])
def overview(request):
    """Totals of the site and its latest shelters."""
    return Response({
        "pets": Pet.objects.count(), "adopted": Pet.objects.filter(adopted=True).count(), "photos": Photo.objects.count(),
        "gifts": Sponsorship.objects.count(), "raised": Sponsorship.objects.aggregate(total=Sum("amount"))["total"] or 0,
        "shelters": [describe(s) for s in shelters()[:200]]})


class ActiveForm(serializers.Serializer):
    active = serializers.BooleanField()


@api_view(["GET", "PUT"])
@permission_classes([IsAdminUser])
def shelter(request, shelter_id):
    """GET: the pets of a shelter. PUT: suspends the shelter or restores it."""
    found = get_object_or_404(shelters(), pk=shelter_id)
    if request.method == "PUT":
        form = ActiveForm(data=request.data)
        form.is_valid(raise_exception=True)
        found.active = form.validated_data["active"]
        found.save(update_fields=["active"])
        return Response(describe(found))
    pets = found.pets.with_raised().prefetch_related("pictures")[:500]
    return Response([{"id": p.pk, "name": p.name, "risk": p.risk, "raised": p.raised, "goal": p.goal, "adopted": p.adopted,
                      "pictures": [f.url for f in p.pictures.all()]} for p in pets])


@api_view(["DELETE"])
@permission_classes([IsAdminUser])
def photo(request, photo_id):
    photos.remove(get_object_or_404(Photo.objects.select_related("pet"), pk=photo_id))
    return Response(status=status.HTTP_204_NO_CONTENT)
