"""The API. See docs/api.md."""
from django.contrib.auth import authenticate, login, logout
from django.db import transaction
from django.utils.decorators import method_decorator
from django.views.decorators.csrf import csrf_protect, ensure_csrf_cookie
from rest_framework import generics, serializers, status
from rest_framework.decorators import api_view, permission_classes, throttle_classes
from rest_framework.exceptions import PermissionDenied
from rest_framework.permissions import AllowAny
from rest_framework.response import Response
from rest_framework.throttling import ScopedRateThrottle

from .models import MIN_PAYMENT, Pet, Species, Sponsorship
from .serializers import PetSerializer, SponsorshipSerializer


class SponsorThrottle(ScopedRateThrottle):
    """Limits payments per address."""

    def allow_request(self, request, view):
        view.throttle_scope = "sponsor"
        return super().allow_request(request, view)


class LoginThrottle(ScopedRateThrottle):
    """Limits password tries per address."""

    def allow_request(self, request, view):
        view.throttle_scope = "login"
        return super().allow_request(request, view)


class PetList(generics.ListCreateAPIView):
    """Pets still waiting, highest risk first. Only a shelter can add one; the server computes the risk itself."""

    serializer_class = PetSerializer

    def get_queryset(self):
        pets = Pet.objects.filter(adopted=False).select_related("shelter").with_raised()
        species = self.request.query_params.get("species")
        if species is not None:
            if species not in {str(s.value) for s in Species}:
                raise serializers.ValidationError({"species": "Use 1 for dogs or 2 for cats."})
            pets = pets.filter(species=species)
        return pets

    def perform_create(self, serializer):
        shelter = getattr(self.request.user, "shelter", None)
        if shelter is None:
            raise PermissionDenied("This account has no shelter.")
        serializer.save(shelter=shelter)


@api_view(["POST"])
@permission_classes([AllowAny])
@throttle_classes([SponsorThrottle])
def sponsor(request, pet_id):
    """Simulated payment. Sending the same key again returns the first payment instead of making another one."""
    form = SponsorshipSerializer(data=request.data)
    form.is_valid(raise_exception=True)
    data = {k: v for k, v in form.validated_data.items() if k != "website"}
    pets = Pet.objects.with_raised()
    with transaction.atomic():
        pet = generics.get_object_or_404(Pet.objects.select_for_update(), pk=pet_id)
        past = Sponsorship.objects.filter(key=data["key"]).first()
        if past and (past.pet_id, past.amount) != (pet.pk, data["amount"]):
            return Response({"detail": "This payment key was already used."}, status=status.HTTP_409_CONFLICT)
        if not past and pet.adopted:
            return Response({"detail": f"{pet.name} has just been adopted."}, status=status.HTTP_409_CONFLICT)
        if not past:
            # The lock above makes other payments for this pet wait, so this total cannot change before we save.
            left = pet.goal - pets.get(pk=pet_id).raised
            if left <= 0:
                return Response({"detail": f"{pet.name}'s goal is already reached. Please pick another pet."}, status=status.HTTP_409_CONFLICT)
            most = max(left, MIN_PAYMENT)
            if data["amount"] > most:
                return Response({"detail": f"Only RM {left} is missing. Give RM {most} at most."}, status=status.HTTP_409_CONFLICT)
            Sponsorship.objects.create(pet=pet, **data)
    raised = pets.get(pk=pet_id).raised
    return Response({"simulated": True, "raised": raised}, status=status.HTTP_200_OK if past else status.HTTP_201_CREATED)


def who(user):
    """The shelter of this user, or null."""
    shelter = getattr(user, "shelter", None) if user.is_authenticated else None
    return {"shelter": shelter.name if shelter else None}


@ensure_csrf_cookie
@api_view(["GET", "DELETE"])
@permission_classes([AllowAny])
def session(request):
    """GET: who is signed in. DELETE: sign out."""
    if request.method == "DELETE":
        logout(request)
    return Response(who(request.user))


@method_decorator(csrf_protect, name="dispatch")
class SignIn(generics.GenericAPIView):
    """Opens a session. The answer never says whether the name or the password was wrong."""

    permission_classes = [AllowAny]
    throttle_classes = [LoginThrottle]

    class Form(serializers.Serializer):
        username = serializers.CharField(max_length=150)
        password = serializers.CharField(max_length=128, trim_whitespace=False)

    serializer_class = Form

    def post(self, request):
        form = self.get_serializer(data=request.data)
        form.is_valid(raise_exception=True)
        user = authenticate(request, **form.validated_data)
        if user is None:
            return Response({"detail": "Wrong name or password."}, status=status.HTTP_400_BAD_REQUEST)
        login(request, user)
        return Response(who(user))
