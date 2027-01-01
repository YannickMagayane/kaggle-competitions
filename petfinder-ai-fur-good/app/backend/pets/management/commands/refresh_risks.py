"""Computes every risk again with the current model. Runs at each start, since a new version may bring a new model."""
from django.core.management.base import BaseCommand

from pets.models import FACTS, Pet
from pets.risk import risk


class Command(BaseCommand):
    help = "Computes every pet's risk again with the current model."

    def handle(self, *args, **options):
        changed = []
        for pet in Pet.objects.iterator():
            new = risk({f: getattr(pet, f) for f in FACTS})
            if abs(new - pet.risk) > 1e-12:
                pet.risk = new
                changed.append(pet)
        Pet.objects.bulk_update(changed, ["risk"], batch_size=500)
        self.stdout.write(f"Risks updated: {len(changed)}.")
