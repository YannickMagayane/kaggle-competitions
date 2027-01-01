"""Made-up shelter and pets for the demo. No competition data, no real shelter."""
import os
import random

from django.contrib.auth import get_user_model
from django.core.management.base import BaseCommand
from django.db import transaction

from pets.models import Pet, Shelter, Update
from pets.risk import MIXED, OTHER

NAMES = ["Milo", "Kopi", "Luna", "Teh", "Bruno", "Mochi", "Nala", "Rex", "Satay", "Bella", "Oreo", "Coco",
         "Simba", "Ginger", "Max", "Pepper", "Suki", "Tiger", "Lucky", "Momo", "Rocky", "Kiki", "Biscuit", "Shadow"]
STORIES = ["Found near the market with a hurt paw. Calm with people and loves a slow evening walk.",
           "Shy on the first day, then follows you everywhere. Would suit a quiet home.",
           "Plays with everyone, sleeps like a stone. House trained and good on a lead.",
           "Was left behind when the family moved. Gentle, curious, and always first at the food bowl."]
NEEDS = [("Food for a month", 120), ("Vaccination", 90), ("Sterilisation", 250), ("Skin treatment", 180), ("A dental check", 150)]

DOMESTIC_SHORT_HAIR = 266
NEWS = ["Ate well this week and gained a little weight.", "Met a family on Saturday. They will come back next week.",
        "Saw the vet today: all good.", "Made friends with the pet next door. They nap at the same time."]


def add_news(shelter):
    """One made-up piece of news per pet, only for a demo that has none."""
    if Update.objects.filter(pet__shelter=shelter).exists():
        return
    Update.objects.bulk_create(Update(pet=pet, text=NEWS[i % len(NEWS)]) for i, pet in enumerate(shelter.pets.order_by("id")))


class Command(BaseCommand):
    help = "Creates the demo shelter and 24 pets. Does nothing if the demo is already there."

    @transaction.atomic
    def handle(self, *args, **options):
        user, created = get_user_model().objects.get_or_create(username="demo-shelter")
        if not created:
            shelter = Shelter.objects.filter(owner=user).first()
            if shelter:
                add_news(shelter)
            self.stdout.write("The demo is already there.")
            return
        password = os.environ.get("DEMO_SHELTER_PASSWORD")
        user.set_password(password) if password else user.set_unusable_password()
        user.save()
        shelter = Shelter.objects.create(owner=user, name="Happy Paws (demo)", city="Ipoh")
        rng = random.Random(7)
        for i, name in enumerate(NAMES):
            need, goal = rng.choice(NEEDS)
            species, mixed = 1 + i % 2, rng.random() < 0.6
            Pet.objects.create(
                shelter=shelter, name=name, species=species, breed=DOMESTIC_SHORT_HAIR if species == 2 else MIXED if mixed else OTHER,
                age_months=rng.choice([2, 3, 6, 12, 24, 36, 60, 96]),
                gender=rng.randint(1, 2), size=rng.randint(1, 3), fur=rng.randint(1, 3), color=rng.randint(1, 7),
                colors=rng.randint(1, 3), mixed_breed=mixed, vaccinated=rng.randint(1, 3),
                dewormed=rng.randint(1, 2), sterilized=rng.randint(1, 3), health=1 if rng.random() < 0.85 else 2,
                fee=rng.choice([0, 0, 0, 100]), photos=rng.randint(0, 6), description=rng.choice(STORIES), need=need, goal=goal)
        add_news(shelter)
        self.stdout.write(f"Created {len(NAMES)} pets." + ("" if password else " No password set: the demo shelter cannot sign in."))
