"""The API. See docs/api.md."""
from django.contrib.auth import authenticate, get_user_model, login, logout
from django.db import IntegrityError, transaction
from django.db.models import Q
from django.utils.decorators import method_decorator
from django.views.decorators.csrf import csrf_protect, ensure_csrf_cookie
from rest_framework import generics, serializers, status
from rest_framework.decorators import api_view, parser_classes, permission_classes, throttle_classes
from rest_framework.exceptions import PermissionDenied
from rest_framework.parsers import MultiPartParser
from rest_framework.permissions import AllowAny, IsAuthenticated
from rest_framework.response import Response
from rest_framework.throttling import ScopedRateThrottle

from . import photos
from .groups import GROUPS, in_need, pay
from .models import MIN_PAYMENT, Pet, Photo, Pledge, Shelter, Species, Sponsorship
from .serializers import (
    KeysSerializer,
    PetPageSerializer,
    PetSerializer,
    PledgeSerializer,
    RegisterSerializer,
    SponsorshipSerializer,
    UpdateSerializer,
)

MOST_PETS = 50  # per shelter


class SponsorThrottle(ScopedRateThrottle):
    """Limits payments per address."""

    def allow_request(self, request, view):
        view.throttle_scope = "sponsor"
        return super().allow_request(request, view)


class LookupThrottle(ScopedRateThrottle):
    """Limits searches for sponsorships per address."""

    def allow_request(self, request, view):
        view.throttle_scope = "lookup"
        return super().allow_request(request, view)


class LoginThrottle(ScopedRateThrottle):
    """Limits password tries per address."""

    def allow_request(self, request, view):
        view.throttle_scope = "login"
        return super().allow_request(request, view)


class ActiveShelter(IsAuthenticated):
    """A signed-in account whose shelter is not suspended."""

    message = "This shelter is suspended."

    def has_permission(self, request, view):
        shelter = getattr(request.user, "shelter", None)
        return super().has_permission(request, view) and (shelter is None or shelter.active)


class RegisterThrottle(ScopedRateThrottle):
    """Limits new accounts per address."""

    def allow_request(self, request, view):
        view.throttle_scope = "register"
        return super().allow_request(request, view)


class PhotoThrottle(ScopedRateThrottle):
    """Limits photos per address."""

    def allow_request(self, request, view):
        view.throttle_scope = "photo"
        return super().allow_request(request, view)


class PetList(generics.ListCreateAPIView):
    """Pets still waiting, highest risk first. Only a shelter can add one; the server computes the risk itself."""

    serializer_class = PetSerializer

    def get_queryset(self):
        pets = Pet.objects.public().filter(adopted=False).select_related("shelter").prefetch_related("pictures").with_raised()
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
        if not shelter.active:
            raise PermissionDenied(ActiveShelter.message)
        if shelter.pets.count() >= MOST_PETS:
            raise PermissionDenied("This account has reached its number of pets.")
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
        pet = generics.get_object_or_404(Pet.objects.public().select_for_update(), pk=pet_id)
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


class PetPage(generics.RetrieveAPIView):
    """One pet with its news. An adopted pet keeps its page, so that shared links still work."""

    serializer_class = PetPageSerializer
    queryset = Pet.objects.with_raised().select_related("shelter").prefetch_related("updates", "pictures")

    def get_queryset(self):
        return super().get_queryset().visible_to(self.request.user)


@api_view(["POST"])
@permission_classes([AllowAny])
@throttle_classes([LookupThrottle])
def my_sponsorships(request):
    """News for a sponsor. The payment keys act as the password: they come in the body, so that no log keeps them."""
    form = KeysSerializer(data=request.data)
    form.is_valid(raise_exception=True)
    keys = form.validated_data["keys"]
    found = list(Sponsorship.objects.filter(Q(key__in=keys) | Q(pledge__key__in=keys))[:200])
    pets = {p.pk: p for p in PetPage.queryset.filter(pk__in={s.pet_id for s in found})}
    others = list(in_need().exclude(pk__in=pets))
    answer = []
    for s in found:
        pet, following = pets[s.pet_id], None
        if pet.adopted or pet.raised >= pet.goal:  # the pet needs nothing more: propose the same kind first, highest risk first
            following = next((p for p in others if p.species == pet.species), others[0] if others else None)
        answer.append({"id": s.pk, "amount": s.amount, "monthly": s.monthly, "created": s.created, "pet": PetPageSerializer(pet).data,
                       "next": PetSerializer(following).data if following else None})
    return Response(answer)


@api_view(["GET"])
def groups(request):
    """Groups that a company can sponsor: how many pets need help, and how much is missing."""
    answer = []
    for slug, (label, facts) in GROUPS.items():
        pets = list(in_need(**facts))
        answer.append({"slug": slug, "label": label, "pets": len(pets), "missing": sum(p.goal - p.raised for p in pets),
                       "first": [p.name for p in pets[:3]]})
    return Response(answer)


@api_view(["POST"])
@permission_classes([AllowAny])
@throttle_classes([SponsorThrottle])
def pledge(request):
    """Simulated payment of a company, shared out from the highest risk down. A retry with the same key adds nothing."""
    form = PledgeSerializer(data=request.data)
    form.is_valid(raise_exception=True)
    data = {k: v for k, v in form.validated_data.items() if k != "website"}
    with transaction.atomic():
        saved, new = Pledge.objects.get_or_create(key=data.pop("key"), defaults=data)
        if not new and any(getattr(saved, k) != v for k, v in data.items()):
            return Response({"detail": "This payment key was already used."}, status=status.HTTP_409_CONFLICT)
        if new and not pay(saved):
            transaction.set_rollback(True)
            return Response({"detail": "Every goal of this group is already reached."}, status=status.HTTP_409_CONFLICT)
    gifts = [{"pet": s.pet.name, "id": s.pet_id, "amount": s.amount}
             for s in saved.sponsorships.select_related("pet").order_by("-pet__risk", "pet_id")]
    return Response({"simulated": True, "used": sum(g["amount"] for g in gifts), "gifts": gifts},
                    status=status.HTTP_201_CREATED if new else status.HTTP_200_OK)


@api_view(["GET"])
@permission_classes([IsAuthenticated])
def shelter_pets(request):
    """The pets of the signed-in shelter, newest first, adopted ones included."""
    pets = Pet.objects.filter(shelter__owner=request.user).order_by("-id").prefetch_related("pictures")[:500]
    return Response([{"id": p.pk, "name": p.name, "adopted": p.adopted, "pictures": [f.url for f in p.pictures.all()]} for p in pets])


@api_view(["POST"])
@permission_classes([ActiveShelter])
@throttle_classes([PhotoThrottle])
@parser_classes([MultiPartParser])
def add_photo(request, pet_id):
    """One photo of a pet, from its own shelter only."""
    pet = generics.get_object_or_404(Pet, pk=pet_id, shelter__owner=request.user)
    if int(request.META.get("CONTENT_LENGTH") or 0) > photos.MAX_BYTES + 10_000:  # before the body is read
        return Response({"detail": "Send one photo of 4 MB at most."}, status=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE)
    return Response({"url": photos.add(pet.pk, request.FILES.get("photo")).url}, status=status.HTTP_201_CREATED)


@api_view(["DELETE"])
@permission_classes([IsAuthenticated])
def remove_photo(request, photo_id):
    photos.remove(generics.get_object_or_404(Photo.objects.select_related("pet"), pk=photo_id, pet__shelter__owner=request.user))
    return Response(status=status.HTTP_204_NO_CONTENT)


@api_view(["POST"])
@permission_classes([ActiveShelter])
def add_update(request, pet_id):
    """News about a pet, from its own shelter only."""
    pet = generics.get_object_or_404(Pet, pk=pet_id, shelter__owner=request.user)
    form = UpdateSerializer(data=request.data)
    form.is_valid(raise_exception=True)
    form.save(pet=pet)
    return Response(form.data, status=status.HTTP_201_CREATED)


class AdoptedForm(serializers.Serializer):
    adopted = serializers.BooleanField()


@api_view(["PUT"])
@permission_classes([IsAuthenticated])
def set_adopted(request, pet_id):
    """Marks a pet as adopted, or back to waiting after a mistake. Only for its own shelter."""
    pet = generics.get_object_or_404(Pet, pk=pet_id, shelter__owner=request.user)
    form = AdoptedForm(data=request.data)
    form.is_valid(raise_exception=True)
    Pet.objects.filter(pk=pet.pk).update(**form.validated_data)
    return Response(form.data)


def who(user):
    """The shelter of this user, or null."""
    shelter = getattr(user, "shelter", None) if user.is_authenticated else None
    return {"shelter": shelter.name if shelter else None, "city": shelter.city if shelter else None, "active": bool(shelter and shelter.active),
            "manager": user.is_staff}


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

        def validate_username(self, value):
            return value.lower() if "@" in value else value  # emails are kept in small letters

    serializer_class = Form

    def post(self, request):
        form = self.get_serializer(data=request.data)
        form.is_valid(raise_exception=True)
        user = authenticate(request, **form.validated_data)
        if user is None:
            return Response({"detail": "Wrong email or password."}, status=status.HTTP_400_BAD_REQUEST)
        login(request, user)
        return Response(who(user))


@method_decorator(csrf_protect, name="dispatch")
class Register(generics.GenericAPIView):
    """Creates a shelter account and opens its session."""

    permission_classes = [AllowAny]
    throttle_classes = [RegisterThrottle]
    serializer_class = RegisterSerializer

    def post(self, request):
        form = self.get_serializer(data=request.data)
        form.is_valid(raise_exception=True)
        data = form.validated_data
        try:
            with transaction.atomic():
                user = get_user_model().objects.create_user(username=data["email"], email=data["email"], password=data["password"])
                Shelter.objects.create(owner=user, name=data["shelter"], city=data["city"])
        except IntegrityError:  # the same email, sent twice at the same moment
            return Response({"email": ["An account already uses this email."]}, status=status.HTTP_400_BAD_REQUEST)
        login(request, user)
        return Response(who(user), status=status.HTTP_201_CREATED)
