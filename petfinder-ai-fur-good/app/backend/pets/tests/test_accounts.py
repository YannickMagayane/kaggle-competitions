"""Shelter accounts, photos, and what managers can do."""
import io
import tempfile
import uuid
from pathlib import Path

from django.contrib.auth import get_user_model
from django.core.cache import cache
from django.core.files.uploadedfile import SimpleUploadedFile
from django.db import connection
from django.db.migrations.executor import MigrationExecutor
from django.test import TestCase, TransactionTestCase, override_settings
from PIL import Image
from rest_framework.test import APIClient

from pets.models import Pet, Photo, Shelter
from pets.tests.test_api import CASES

NEW = {"email": "team@paws.example", "password": "tr0pical-Rain-77", "shelter": "Paws KL", "city": "Kuala Lumpur"}
PET = {**CASES[0]["pet"], "name": "Milo", "photos": 0, "need": "Food", "goal": 100}


def picture(size=(900, 600), kind="JPEG", **options):
    file = io.BytesIO()
    Image.new("RGB", size, "orange").save(file, kind, **options)
    return SimpleUploadedFile("pet.jpg", file.getvalue(), content_type="image/jpeg")


class AccountTests(TestCase):
    def setUp(self):
        cache.clear()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        settings = override_settings(MEDIA_ROOT=self.folder)
        settings.enable()
        self.addCleanup(settings.disable)
        self.client, self.visitor = APIClient(), APIClient()

    def register(self, **changes):
        return self.client.post("/api/session/register/", {**NEW, **changes}, format="json")

    def publish(self):
        self.assertEqual(self.register().status_code, 201)
        return self.client.post("/api/pets/", PET, format="json").data["id"]

    def send(self, pet, file, client=None):
        return (client or self.client).post(f"/api/pets/{pet}/photos/", {"photo": file}, format="multipart")

    def test_a_new_shelter_is_signed_in(self):
        answer = self.register()
        self.assertEqual(answer.data, {"shelter": "Paws KL", "city": "Kuala Lumpur", "active": True, "manager": False})
        self.assertEqual(self.client.get("/api/session/").data["shelter"], "Paws KL")
        user = get_user_model().objects.get()
        self.assertFalse(user.is_staff or user.is_superuser)
        self.assertNotIn(NEW["password"], user.password)

    def test_a_shelter_signs_in_with_its_email(self):
        self.register()
        for email in ("team@paws.example", " Team@Paws.Example "):
            answer = self.visitor.post("/api/session/login/", {"username": email, "password": NEW["password"]}, format="json")
            self.assertEqual(answer.data["shelter"], "Paws KL")

    def test_bad_accounts_are_refused(self):
        self.assertEqual(self.register(password="12345678").status_code, 400)
        self.assertEqual(self.register(website="x").status_code, 400)
        self.assertEqual(self.register(email="a b").status_code, 400)
        self.assertFalse(Shelter.objects.exists())

    def test_an_email_is_used_once_whatever_its_capitals(self):
        self.register()
        self.assertIn("email", self.visitor.post("/api/session/register/", {**NEW, "email": "TEAM@Paws.example"}, format="json").data)

    def test_new_accounts_are_limited(self):
        codes = [self.visitor.post("/api/session/register/", {}, format="json").status_code for _ in range(6)]
        self.assertEqual(codes, [400] * 5 + [429])

    def test_registering_needs_the_csrf_token(self):
        self.assertEqual(APIClient(enforce_csrf_checks=True).post("/api/session/register/", NEW, format="json").status_code, 403)

    def test_the_pets_of_a_suspended_shelter_are_seen_by_itself_only(self):
        pet = self.publish()
        photo = self.send(pet, picture()).data["url"]
        Shelter.objects.update(active=False)
        self.assertEqual(self.client.get(f"/api/pets/{pet}/").status_code, 200)
        self.assertEqual(self.client.get(photo).status_code, 200)
        self.assertFalse(self.client.get(f"/api/pets/{pet}/").data["public"])
        pay = {"key": str(uuid.uuid4()), "amount": 20, "monthly": False}
        gift = {"key": str(uuid.uuid4()), "group": "dogs" if PET["species"] == 1 else "cats", "company": "X", "asked": 100}

        def seen():
            return [self.visitor.get("/api/pets/").data["count"], self.visitor.get(f"/api/pets/{pet}/").status_code, self.visitor.get(photo).status_code,
                    self.visitor.post(f"/api/pets/{pet}/sponsor/", pay, format="json").status_code,
                    self.visitor.post("/api/pledges/", gift, format="json").status_code]

        self.assertEqual(seen(), [0, 404, 404, 404, 409])
        Shelter.objects.update(active=True)
        self.assertEqual(seen(), [1, 200, 200, 201, 201])

    def test_a_photo_is_made_smaller_and_loses_its_hidden_data(self):
        pet = self.publish()
        exif = Image.Exif()
        exif[0x010E] = "secret place"
        answer = self.send(pet, picture((3000, 2000), exif=exif))
        self.assertEqual(answer.status_code, 201)
        file = next(self.folder.iterdir())
        self.assertNotIn(b"secret place", file.read_bytes())
        with Image.open(file) as image:
            self.assertEqual((image.size, len(image.getexif())), ((1200, 800), 0))
        self.assertEqual(self.client.get(f"/api/pets/{pet}/").data["pictures"], [answer.data["url"]])

    def test_files_that_are_not_photos_are_refused(self):
        pet = self.publish()
        for content in (b"", b"<script>alert(1)</script>", b"\xff\xd8\xff" + b"0" * 200, b"0" * 4_000_001,
                        picture((20, 20)).read(), picture(kind="GIF").read()):
            self.assertIn(self.send(pet, SimpleUploadedFile("pet.jpg", content)).status_code, (400, 413))
        self.assertEqual((Photo.objects.count(), list(self.folder.iterdir())), (0, []))

    def test_the_risk_follows_the_real_photos(self):
        pet = self.publish()
        risks = [Pet.objects.get(pk=pet).risk]
        urls = [self.send(pet, picture()).data["url"] for _ in range(5)]
        found = Pet.objects.get(pk=pet)
        self.assertEqual(found.photos, 5)
        self.assertLess(found.risk, risks[0])
        self.assertEqual(self.send(pet, picture()).status_code, 400)
        with self.captureOnCommitCallbacks(execute=True):
            for url in urls:
                self.assertEqual(self.client.delete("/api" + url.removesuffix(".jpg") + "/").status_code, 204)
        self.assertEqual((Pet.objects.get(pk=pet).risk, list(self.folder.iterdir())), (risks[0], []))

    def test_only_its_shelter_can_change_the_photos_of_a_pet(self):
        pet = self.publish()
        url = self.send(pet, picture()).data["url"]
        self.assertEqual(self.send(pet, picture(), self.visitor).status_code, 403)
        self.visitor.post("/api/session/register/", {**NEW, "email": "other@paws.example"}, format="json")
        self.assertEqual(self.send(pet, picture(), self.visitor).status_code, 404)
        self.assertEqual(self.visitor.delete("/api" + url.removesuffix(".jpg") + "/").status_code, 404)

    def test_a_shelter_has_a_limited_number_of_pets(self):
        self.publish()
        shelter, pet = Shelter.objects.get(), Pet.objects.get()
        for _ in range(49):
            pet.pk = None
            pet.save()
        self.assertEqual(shelter.pets.count(), 50)
        self.assertEqual(self.client.post("/api/pets/", PET, format="json").status_code, 403)

    def test_a_suspended_shelter_cannot_publish_until_it_is_restored(self):
        pet = self.publish()

        def tries():
            return [self.client.post("/api/pets/", PET, format="json").status_code, self.send(pet, picture()).status_code,
                    self.client.post(f"/api/pets/{pet}/updates/", {"text": "Ate well this week."}, format="json").status_code]

        Shelter.objects.update(active=False)
        self.assertEqual(tries(), [403] * 3)
        self.assertEqual((Pet.objects.count(), Photo.objects.count()), (1, 0))
        Shelter.objects.update(active=True)
        self.assertEqual(tries(), [201] * 3)

    def test_managers_can_suspend_a_shelter_and_remove_a_photo(self):
        pet = self.publish()
        photo = self.send(pet, picture()).data["url"]
        shelter, manager = f"/api/manage/shelters/{Shelter.objects.get().pk}/", APIClient()
        manager.force_login(get_user_model().objects.create_superuser("team", password="x"))
        self.assertTrue(manager.get("/api/session/").data["manager"])
        self.assertEqual(manager.get("/api/manage/").data["shelters"][0]["pets"], 1)
        self.assertEqual(manager.get(shelter).data[0]["pictures"], [photo])
        self.assertEqual(manager.put(shelter, {"active": False}, format="json").data["active"], False)
        self.assertEqual([c.get(photo).status_code for c in (self.visitor, self.client, manager)], [404, 200, 200])
        self.assertEqual(self.visitor.get("/api/pets/").data["count"], 0)
        self.assertEqual(manager.delete("/api/manage" + photo.removesuffix(".jpg") + "/").status_code, 204)
        self.assertFalse(Photo.objects.exists())

    def test_nobody_else_can_manage(self):
        self.publish()
        shelter = f"/api/manage/shelters/{Shelter.objects.get().pk}/"
        for client in (self.client, self.visitor):
            codes = [client.get("/api/manage/").status_code, client.get(shelter).status_code, client.put(shelter, {"active": False}, format="json").status_code,
                     client.delete(f"/api/manage/photos/{uuid.uuid4()}/").status_code]
            self.assertEqual(codes, [403] * 4)
        self.assertFalse(self.client.get("/api/session/").data["manager"])

    def test_the_admin_of_django_is_gone(self):
        self.assertEqual([self.visitor.get(u).status_code for u in ("/admin/", "/admin/login/")], [404, 404])


class MigrationTests(TransactionTestCase):
    def test_shelters_from_before_stay_active(self):
        executor = MigrationExecutor(connection)
        executor.migrate([("pets", "0003_news_and_pledges")])
        old = executor.loader.project_state([("pets", "0003_news_and_pledges")]).apps
        user = old.get_model("auth", "User").objects.create(username="before")
        old.get_model("pets", "Shelter").objects.create(owner=user, name="Before", city="Ipoh")
        executor = MigrationExecutor(connection)
        executor.migrate(executor.loader.graph.leaf_nodes())
        self.assertTrue(Shelter.objects.get(name="Before").active)
