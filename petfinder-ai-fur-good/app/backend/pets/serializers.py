"""Checks on what the API receives, and shape of what it sends."""
from rest_framework import serializers

from .models import FACTS, Pet, Sponsorship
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


class SponsorshipSerializer(serializers.ModelSerializer):
    """A simulated payment, with a hidden field that catches simple robots."""

    key = serializers.UUIDField()
    amount = serializers.IntegerField(min_value=5, max_value=1000)
    website = serializers.CharField(required=False, allow_blank=True, write_only=True, help_text="Hidden field: only robots fill it")

    class Meta:
        model = Sponsorship
        fields = ["key", "sponsor", "amount", "monthly", "website"]

    def validate_website(self, value):
        if value:
            raise serializers.ValidationError("Leave this field empty.")
        return value
