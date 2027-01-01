"""Checks on what the API receives, and shape of what it sends."""
from rest_framework import serializers

from .groups import GROUPS
from .models import FACTS, Pet, Pledge, Sponsorship, Update
from .risk import BREEDS, OTHER


class PetSerializer(serializers.ModelSerializer):
    """The shelter, the risk and the amount raised are set by the server only."""

    shelter = serializers.StringRelatedField()
    city = serializers.CharField(source="shelter.city", read_only=True)
    raised = serializers.IntegerField(read_only=True, default=0)

    class Meta:
        model = Pet
        fields = ["id", *FACTS, "need", "goal", "adopted", "risk", "shelter", "city", "raised"]
        read_only_fields = ["adopted", "risk"]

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

    updates = serializers.SerializerMethodField()

    class Meta(PetSerializer.Meta):
        fields = [*PetSerializer.Meta.fields, "updates"]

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


class KeysSerializer(serializers.Serializer):
    keys = serializers.ListField(child=serializers.UUIDField(), min_length=1, max_length=20)


class SponsorshipSerializer(NoRobots, serializers.ModelSerializer):
    """A simulated payment for one pet."""

    key = serializers.UUIDField()
    amount = serializers.IntegerField(min_value=5, max_value=1000)

    class Meta:
        model = Sponsorship
        fields = ["key", "sponsor", "amount", "monthly", "website"]
