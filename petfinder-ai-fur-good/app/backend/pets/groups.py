"""Groups of pets that a company can sponsor at once, and how its money is shared out."""
from django.db.models import F

from .models import MIN_PAYMENT, Answer, Pet, Species, Sponsorship

MAX_PAYMENT = 1000  # for one pet, as in the database
GROUPS = {  # the notebook measures the same groups on past listings
    "not_vaccinated": ("Pets not vaccinated yet", {"vaccinated": Answer.NO}),
    "not_sterilised": ("Pets not sterilised yet", {"sterilized": Answer.NO}),
    "over_one_year": ("Pets over one year old", {"age_months__gt": 12}),
    "dogs": ("All waiting dogs", {"species": Species.DOG}),
    "cats": ("All waiting cats", {"species": Species.CAT}),
}


def in_need(**facts):
    """Pets still waiting whose goal is not reached, highest risk first."""
    return Pet.objects.public().filter(adopted=False, **facts).with_raised().filter(raised__lt=F("goal")).select_related("shelter").prefetch_related("pictures")


def share(pets, amount):
    """Gives to the pet with the highest risk first, up to its goal. Returns [(pet, ringgit)]; what is left is not charged."""
    gifts = []
    for pet in pets:
        gift = min(amount, max(pet.goal - pet.raised, MIN_PAYMENT), MAX_PAYMENT)
        if gift < MIN_PAYMENT:
            break
        gifts.append((pet, gift))
        amount -= gift
    return gifts


def pay(pledge):
    """Saves the sponsorships of a pledge. Call it inside a transaction."""
    gifts = share(in_need(**GROUPS[pledge.group][1]), pledge.asked)
    Sponsorship.objects.bulk_create(
        Sponsorship(pet=pet, pledge=pledge, amount=gift, sponsor=pledge.company[:40]) for pet, gift in gifts)
    return gifts
