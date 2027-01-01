import json
import uuid
from pathlib import Path
from unittest import mock

from django.contrib.auth import get_user_model
from django.core.cache import cache
from django.core.management import call_command
from django.test import TestCase
from rest_framework.test import APIClient

from pets import pages
from pets.groups import GROUPS, in_need
from pets.models import Pet, Pledge, Shelter, Sponsorship
from pets.risk import risk

CASES = json.loads((Path(__file__).resolve().parents[3] / "shared/risk_cases.json").read_text())


class RiskTests(TestCase):
    def test_the_notebook_measures_the_groups_of_the_app(self):
        facts = json.loads((Path(__file__).resolve().parents[3] / "shared/facts.json").read_text())
        self.assertEqual(set(facts["money"]["groups"]), set(GROUPS))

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
        with self.assertNumQueries(3):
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
        self.assertEqual(strict.get("/api/session/").json(), {"shelter": "Happy Paws (demo)", "city": "Ipoh", "active": True, "manager": False})

    def test_risks_follow_a_new_model(self):
        before = self.pet.risk
        Pet.objects.filter(pk=self.pet.pk).update(risk=0)
        call_command("refresh_risks", stdout=open("/dev/null", "w"))
        self.pet.refresh_from_db()
        self.assertAlmostEqual(self.pet.risk, before, places=12)

    def sign_in_as_shelter(self):
        self.client.force_authenticate(get_user_model().objects.get(username="demo-shelter"))

    def test_a_sponsor_gets_the_news_and_then_another_pet(self):
        key = str(uuid.uuid4())
        self.pay(key=key)
        self.sign_in_as_shelter()
        self.assertEqual(self.client.post(f"/api/pets/{self.pet.pk}/updates/", {"text": "Saw the vet."}, format="json").status_code, 201)
        mine, = self.client.post("/api/sponsorships/", {"keys": [key]}, format="json").json()
        self.assertEqual((mine["amount"], mine["pet"]["updates"][0]["text"], mine["next"]), (20, "Saw the vet.", None))
        self.assertEqual(self.client.put(f"/api/pets/{self.pet.pk}/adopted/", {"adopted": True}, format="json").status_code, 200)
        mine, = self.client.post("/api/sponsorships/", {"keys": [key]}, format="json").json()
        expected = in_need(species=self.pet.species).exclude(pk=self.pet.pk).first()
        self.assertEqual((mine["pet"]["adopted"], mine["next"]["id"]), (True, expected.pk))

    def test_sponsorships_need_a_valid_key(self):
        self.pay()
        self.assertEqual(self.client.post("/api/sponsorships/", {"keys": [str(uuid.uuid4())]}, format="json").json(), [])
        for keys in ([], ["x"], [str(uuid.uuid4())] * 21):
            self.assertEqual(self.client.post("/api/sponsorships/", {"keys": keys}, format="json").status_code, 400)

    def test_only_the_shelter_of_a_pet_can_change_it(self):
        other = get_user_model().objects.create_user("other")
        Shelter.objects.create(owner=other, name="Other", city="Ipoh")
        for user, code in ((None, 403), (other, 404)):
            self.client.force_authenticate(user)
            self.assertEqual(self.client.post(f"/api/pets/{self.pet.pk}/updates/", {"text": "x"}, format="json").status_code, code)
            self.assertEqual(self.client.put(f"/api/pets/{self.pet.pk}/adopted/", {"adopted": True}, format="json").status_code, code)
        self.assertEqual(self.client.get("/api/shelter/pets/").json(), [])
        self.sign_in_as_shelter()
        self.assertEqual(len(self.client.get("/api/shelter/pets/").json()), 24)
        self.assertEqual(self.client.post(f"/api/pets/{self.pet.pk}/updates/", {"text": " "}, format="json").status_code, 400)

    def pledge(self, **changes):
        body = {"key": str(uuid.uuid4()), "group": "dogs", "company": "Kedai Demo", "asked": 300, **changes}
        return self.client.post("/api/pledges/", body, format="json")

    def test_a_company_pays_for_the_highest_risks_first_and_never_twice(self):
        first = in_need(species=1).first()
        key = str(uuid.uuid4())
        answer = self.pledge(key=key)
        self.assertEqual((answer.status_code, answer.json()["used"], answer.json()["gifts"][0]["id"]), (201, 300, first.pk))
        self.assertEqual(answer.json()["gifts"][0]["amount"], min(300, first.goal))
        self.assertEqual(self.pledge(key=key).status_code, 200)
        self.assertEqual(self.pledge(key=key, asked=400).status_code, 409)
        self.assertEqual(sum(Sponsorship.objects.values_list("amount", flat=True)), 300)
        self.assertEqual(len(self.client.post("/api/sponsorships/", {"keys": [key]}, format="json").json()), len(answer.json()["gifts"]))

    def test_a_company_is_charged_only_for_what_is_missing(self):
        missing = next(g["missing"] for g in self.client.get("/api/groups/").json() if g["slug"] == "dogs")
        self.assertEqual(self.pledge(asked=20000).json()["used"], missing)
        self.assertEqual(self.pledge().status_code, 409)
        self.assertEqual(Pledge.objects.count(), 1)
        self.assertFalse(any(p.raised > p.goal for p in Pet.objects.with_raised()))
        self.assertEqual(self.pledge(group="birds").status_code, 400)
        self.assertEqual({g["slug"] for g in self.client.get("/api/groups/").json()}, set(GROUPS))


class PageTests(TestCase):
    def setUp(self):
        call_command("seed_demo", verbosity=0, stdout=open("/dev/null", "w"))
        pages.template.cache_clear()
        self.enterContext(mock.patch.object(pages, "template", lambda: "<head></head><body></body>"))

    def test_a_shared_link_shows_the_pet_and_escapes_its_name(self):
        pet = Pet.objects.first()
        Pet.objects.filter(pk=pet.pk).update(name='"><script>')
        text = self.client.get(f"/p/{pet.pk}/").content.decode()
        self.assertIn(f"/share/{pet.species}-{pet.color}-{min(pet.colors, 2)}.png", text)
        self.assertNotIn("<script>", text)
        Pet.objects.filter(pk=pet.pk).update(name="Milo", adopted=True)
        self.assertIn("Milo has found a home", self.client.get(f"/p/{pet.pk}/").content.decode())
        self.assertEqual((self.client.get("/").status_code, self.client.get("/p/9999/").status_code), (200, 404))
