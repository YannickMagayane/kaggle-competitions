import json
import uuid
from pathlib import Path

from django.contrib.auth import get_user_model
from django.core.cache import cache
from django.core.management import call_command
from django.test import TestCase
from rest_framework.test import APIClient

from pets.models import Pet, Shelter, Sponsorship
from pets.risk import risk

CASES = json.loads((Path(__file__).resolve().parents[3] / "shared/risk_cases.json").read_text())


class RiskTests(TestCase):
    def test_same_risk_as_the_browser(self):
        for case in CASES:
            self.assertAlmostEqual(risk(case["pet"]), case["risk"], places=9)


class ApiTests(TestCase):
    def setUp(self):
        cache.clear()
        call_command("seed_demo", verbosity=0, stdout=open("/dev/null", "w"))
        self.client = APIClient()
        self.pet = Pet.objects.first()
        self.url = f"/api/pets/{self.pet.pk}/sponsor/"

    def pay(self, **changes):
        return self.client.post(self.url, {"key": str(uuid.uuid4()), "amount": 20, "monthly": False, **changes}, format="json")

    def test_pets_are_listed_by_risk_without_the_adopted_ones(self):
        self.pet.adopted = True
        self.pet.save()
        data = self.client.get("/api/pets/").json()
        risks = [p["risk"] for p in data["results"]]
        self.assertEqual((data["count"], risks), (23, sorted(risks, reverse=True)))
        self.assertEqual({p["species"] for p in self.client.get("/api/pets/?species=2").json()["results"]}, {2})
        self.assertEqual(self.client.get("/api/pets/?species=x").status_code, 400)

    def test_a_page_of_pets_needs_few_queries(self):
        with self.assertNumQueries(2):
            self.client.get("/api/pets/")

    def test_a_retry_never_pays_twice(self):
        key = str(uuid.uuid4())
        self.assertEqual(self.pay(key=key).status_code, 201)
        again = self.pay(key=key)
        self.assertEqual((again.status_code, again.json()["raised"]), (200, 20))
        self.assertEqual(self.pay(key=key, amount=50).status_code, 409)
        self.assertEqual(Sponsorship.objects.count(), 1)

    def test_bad_payments_are_refused(self):
        for bad in ({"amount": 4}, {"amount": 1001}, {"amount": "x"}, {"key": "x"}, {"website": "http://spam"}):
            self.assertEqual(self.pay(**bad).status_code, 400, bad)
        self.assertEqual(self.client.post("/api/pets/9999/sponsor/", {"key": str(uuid.uuid4()), "amount": 20}, format="json").status_code, 404)

    def test_an_adopted_pet_cannot_be_sponsored(self):
        Pet.objects.filter(pk=self.pet.pk).update(adopted=True)
        self.assertEqual(self.pay().status_code, 409)

    def test_payments_stop_at_the_goal(self):
        Pet.objects.filter(pk=self.pet.pk).update(goal=52)
        Sponsorship.objects.filter(pet=self.pet).delete()
        self.assertEqual(self.pay(amount=53).status_code, 409)
        self.assertEqual(self.pay(amount=50).status_code, 201)
        self.assertEqual(self.pay(amount=6).status_code, 409)
        last = str(uuid.uuid4())
        self.assertEqual(self.pay(amount=5, key=last).status_code, 201)  # RM 2 missing, but RM 5 is the smallest payment
        self.assertEqual(self.pay(amount=5).status_code, 409)
        self.assertEqual(self.pay(amount=5, key=last).status_code, 200)
        self.assertEqual(Sponsorship.objects.filter(pet=self.pet).count(), 2)

    def test_many_payments_in_a_row_are_slowed_down(self):
        Pet.objects.filter(pk=self.pet.pk).update(goal=5000)
        self.assertEqual([self.pay().status_code for _ in range(11)][-2:], [201, 429])

    def test_only_a_shelter_can_add_a_pet_and_cannot_choose_its_risk(self):
        body = {**CASES[0]["pet"], "need": "Food", "goal": 100, "risk": 1, "adopted": True}
        self.assertEqual(self.client.post("/api/pets/", body, format="json").status_code, 403)
        user = get_user_model().objects.create_user("visitor")
        self.client.force_authenticate(user)
        self.assertEqual(self.client.post("/api/pets/", body, format="json").status_code, 403)
        Shelter.objects.create(owner=user, name="New", city="Ipoh")
        self.client.force_authenticate(get_user_model().objects.get(pk=user.pk))
        answer = self.client.post("/api/pets/", body, format="json")
        self.assertEqual(answer.status_code, 201, answer.content)
        self.assertAlmostEqual(answer.json()["risk"], CASES[0]["risk"], places=9)
        self.assertFalse(answer.json()["adopted"])
        self.assertEqual(self.client.post("/api/pets/", {**body, "species": 9}, format="json").status_code, 400)
        self.assertEqual(self.client.post("/api/pets/", {**body, "species": 2, "breed": 307}, format="json").status_code, 400)

    def test_sign_in_checks_the_password_and_the_csrf_token(self):
        user = Shelter.objects.get().owner
        user.set_password("only-for-this-test")
        user.save()
        body = {"username": user.username, "password": "only-for-this-test"}
        strict = APIClient(enforce_csrf_checks=True)
        self.assertEqual(strict.post("/api/session/login/", body, format="json").status_code, 403)
        token = strict.get("/api/session/").cookies["csrftoken"].value
        bad = strict.post("/api/session/login/", {**body, "password": "no"}, format="json", HTTP_X_CSRFTOKEN=token)
        good = strict.post("/api/session/login/", body, format="json", HTTP_X_CSRFTOKEN=token)
        self.assertEqual((bad.status_code, good.status_code), (400, 200))
        self.assertEqual(strict.get("/api/session/").json(), {"shelter": "Happy Paws (demo)"})

    def test_risks_follow_a_new_model(self):
        before = self.pet.risk
        Pet.objects.filter(pk=self.pet.pk).update(risk=0)
        call_command("refresh_risks", stdout=open("/dev/null", "w"))
        self.pet.refresh_from_db()
        self.assertAlmostEqual(self.pet.risk, before, places=12)
