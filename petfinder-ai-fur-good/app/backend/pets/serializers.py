"""Checks on what the API receives, and shape of what it sends."""
from django.contrib.auth import get_user_model
from django.contrib.auth.password_validation import validate_password
from django.core.exceptions import ValidationError as DjangoValidationError
from rest_framework import serializers

from .groups import GROUPS
from .models import FACTS, Pet, Pledge, Sponsorship, Update
from .risk import BREEDS, OTHER

User = get_user_model()


class PetSerializer(serializers.ModelSerializer):
    """The shelter, the risk and the amount raised are set by the server only."""

    shelter = serializers.StringRelatedField()
    city = serializers.CharField(source="shelter.city", read_only=True)
    raised = serializers.IntegerField(read_only=True, default=0)
    pictures = serializers.SerializerMethodField()

    class Meta:
        model = Pet
        fields = ["id", *FACTS, "need", "goal", "adopted", "risk", "shelter", "city", "raised", "pictures"]
        read_only_fields = ["adopted", "risk"]

    def get_pictures(self, pet) -> list[str]:
        return [photo.url for photo in pet.pictures.all()]

    def validate(self, data):
        if data.get("breed", OTHER) not in {OTHER, *BREEDS[data["species"]]}:
            raise serializers.ValidationError({"breed": "This breed does not match the kind of pet."})
        return data


class UpdateSerializer(serializers.ModelSerializer):
    class Meta:
        model = Update
        fields = ["text", "created"]


class PetPageSerializer(PetSerializer):
    """A pet with its latest news."""

    public = serializers.BooleanField(source="shelter.active", read_only=True)
    updates = serializers.SerializerMethodField()

    class Meta(PetSerializer.Meta):
        fields = [*PetSerializer.Meta.fields, "public", "updates"]

    def get_updates(self, pet):
        return UpdateSerializer(list(pet.updates.all())[:10], many=True).data


class NoRobots(serializers.Serializer):
    """A hidden field that catches simple robots."""

    website = serializers.CharField(required=False, allow_blank=True, write_only=True, help_text="Hidden field: only robots fill it")

    def validate_website(self, value):
        if value:
            raise serializers.ValidationError("Leave this field empty.")
        return value


class PledgeSerializer(NoRobots, serializers.ModelSerializer):
    """A simulated payment of a company for a group of pets."""

    key = serializers.UUIDField()
    group = serializers.ChoiceField(choices=list(GROUPS))
    asked = serializers.IntegerField(min_value=50, max_value=20000)

    class Meta:
        model = Pledge
        fields = ["key", "group", "company", "asked", "website"]


class RegisterSerializer(NoRobots):
    """A new shelter account. Its email is also its account name, so two accounts can never be mixed up."""

    email = serializers.EmailField(max_length=150)
    password = serializers.CharField(max_length=128, trim_whitespace=False)
    shelter = serializers.CharField(min_length=2, max_length=80)
    city = serializers.CharField(min_length=2, max_length=60)

    def validate_email(self, value):
        return value.lower()

    def validate(self, data):
        try:
            validate_password(data["password"], User(username=data["email"], email=data["email"]))
        except DjangoValidationError as error:
            raise serializers.ValidationError({"password": error.messages}) from error
        if User.objects.filter(username=data["email"]).exists():
            raise serializers.ValidationError({"email": "An account already uses this email."})
        return data


class KeysSerializer(serializers.Serializer):
    keys = serializers.ListField(child=serializers.UUIDField(), min_length=1, max_length=20)


class SponsorshipSerializer(NoRobots, serializers.ModelSerializer):
    """A simulated payment for one pet."""

    key = serializers.UUIDField()
    amount = serializers.IntegerField(min_value=5, max_value=1000)

    class Meta:
        model = Sponsorship
        fields = ["key", "sponsor", "amount", "monthly", "website"]
