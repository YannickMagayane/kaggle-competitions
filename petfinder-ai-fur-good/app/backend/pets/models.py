"""Shelters, pets and simulated payments. The numbers of each choice are those of the training data."""
import uuid

from django.conf import settings
from django.core.validators import MaxValueValidator, MinValueValidator
from django.db import models
from django.db.models import Q, Sum
from django.db.models.functions import Coalesce

from .risk import OTHER, risk

FACTS = ["name", "species", "age_months", "gender", "size", "fur", "color", "colors", "breed", "mixed_breed", "vaccinated", "dewormed",
         "sterilized", "health", "quantity", "fee", "photos", "has_video", "description"]


class Species(models.IntegerChoices):
    DOG = 1
    CAT = 2


class Gender(models.IntegerChoices):
    MALE = 1
    FEMALE = 2
    MIXED = 3


class Size(models.IntegerChoices):
    SMALL = 1
    MEDIUM = 2
    LARGE = 3
    EXTRA_LARGE = 4


class Fur(models.IntegerChoices):
    SHORT = 1
    MEDIUM = 2
    LONG = 3


class Answer(models.IntegerChoices):
    YES = 1
    NO = 2
    UNKNOWN = 3


class Health(models.IntegerChoices):
    HEALTHY = 1
    MINOR_INJURY = 2
    SERIOUS_INJURY = 3


class Color(models.IntegerChoices):
    BLACK = 1
    BROWN = 2
    GOLDEN = 3
    YELLOW = 4
    CREAM = 5
    GRAY = 6
    WHITE = 7


def between(low, high):
    """Limits for a number, both included."""
    return [MinValueValidator(low), MaxValueValidator(high)]


class Shelter(models.Model):
    """A shelter, tied to the one account that may publish its pets."""

    owner = models.OneToOneField(settings.AUTH_USER_MODEL, on_delete=models.PROTECT, related_name="shelter")
    name = models.CharField(max_length=80)
    city = models.CharField(max_length=60)

    def __str__(self):
        return self.name


MIN_PAYMENT = 5  # ringgit


class PetQuerySet(models.QuerySet):
    def with_raised(self):
        """Adds the total of the payments to each pet."""
        return self.annotate(raised=Coalesce(Sum("sponsorships__amount"), 0)).order_by("-risk", "id")  # a sum drops the default order


class Pet(models.Model):
    """A pet and the facts that the model uses. Saving it computes its risk."""

    shelter = models.ForeignKey(Shelter, on_delete=models.PROTECT, related_name="pets")
    name = models.CharField(max_length=40)
    species = models.PositiveSmallIntegerField(choices=Species)
    age_months = models.PositiveSmallIntegerField(validators=between(0, 255))
    gender = models.PositiveSmallIntegerField(choices=Gender)
    size = models.PositiveSmallIntegerField(choices=Size)
    fur = models.PositiveSmallIntegerField(choices=Fur)
    color = models.PositiveSmallIntegerField(choices=Color)
    colors = models.PositiveSmallIntegerField(validators=between(1, 3), help_text="Number of colors")
    breed = models.PositiveSmallIntegerField(default=OTHER, help_text="Number in shared/breeds.json, 0 for any other breed")
    mixed_breed = models.BooleanField()
    vaccinated = models.PositiveSmallIntegerField(choices=Answer)
    dewormed = models.PositiveSmallIntegerField(choices=Answer)
    sterilized = models.PositiveSmallIntegerField(choices=Answer)
    health = models.PositiveSmallIntegerField(choices=Health)
    quantity = models.PositiveSmallIntegerField(default=1, validators=between(1, 20))
    fee = models.PositiveIntegerField(default=0, validators=between(0, 3000), help_text="Adoption fee in ringgit")
    photos = models.PositiveSmallIntegerField(default=0, validators=between(0, 30))
    has_video = models.BooleanField(default=False)
    description = models.TextField(max_length=3000, blank=True)
    need = models.CharField(max_length=80, help_text="What the money pays for")
    goal = models.PositiveIntegerField(validators=between(10, 5000), help_text="Ringgit")
    adopted = models.BooleanField(default=False)
    risk = models.FloatField(editable=False, db_index=True)
    created = models.DateTimeField(auto_now_add=True)

    objects = PetQuerySet.as_manager()

    class Meta:
        ordering = ["-risk", "id"]

    def save(self, *args, **kwargs):
        self.risk = risk({f: getattr(self, f) for f in FACTS})
        if kwargs.get("update_fields") is not None:
            kwargs["update_fields"] = {*kwargs["update_fields"], "risk"}
        super().save(*args, **kwargs)

    def __str__(self):
        return self.name


class Update(models.Model):
    """News about a pet, written by its shelter for the sponsors."""

    pet = models.ForeignKey(Pet, on_delete=models.CASCADE, related_name="updates")
    text = models.CharField(max_length=500)
    created = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created", "-id"]


class Pledge(models.Model):
    """One simulated payment of a company for a whole group. It is shared out as one sponsorship per pet."""

    key = models.UUIDField(unique=True)
    group = models.CharField(max_length=20)
    company = models.CharField(max_length=60)
    asked = models.PositiveIntegerField(help_text="Ringgit offered. The sponsorships hold what was really used")
    created = models.DateTimeField(auto_now_add=True)


class Sponsorship(models.Model):
    """A simulated payment. No card, e-mail or other contact detail is ever stored."""

    key = models.UUIDField(unique=True, default=uuid.uuid4, help_text="Sent by the browser, so a retry never pays twice")
    pet = models.ForeignKey(Pet, on_delete=models.PROTECT, related_name="sponsorships")
    pledge = models.ForeignKey(Pledge, null=True, blank=True, on_delete=models.PROTECT, related_name="sponsorships")
    sponsor = models.CharField(max_length=40, blank=True)
    amount = models.PositiveIntegerField(help_text="Ringgit")
    monthly = models.BooleanField(default=False)
    created = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created"]
        constraints = [models.CheckConstraint(condition=Q(amount__gte=MIN_PAYMENT, amount__lte=1000), name="amount_between_5_and_1000")]
