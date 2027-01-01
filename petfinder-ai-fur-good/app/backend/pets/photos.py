"""Photos sent by shelters. Each one is opened, made smaller and written again: hidden data such as the GPS position is lost."""
import warnings

from django.conf import settings
from django.db import transaction
from django.http import FileResponse, Http404
from django.views.decorators.http import require_GET
from PIL import Image, ImageOps
from rest_framework.exceptions import ValidationError

from .models import Pet, Photo

MOST, MAX_BYTES, MAX_PIXELS, SIDE = 5, 4_000_000, 16_000_000, 1200


def path(photo_id):
    return settings.MEDIA_ROOT / f"{photo_id}.jpg"


def read(file):
    """The photo as a small RGB image. Refuses anything that is not a real JPEG, PNG or WebP."""
    if file is None or file.size > MAX_BYTES:
        raise ValidationError({"photo": "Send one photo of 4 MB at most."})
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            image = Image.open(file, formats=["JPEG", "PNG", "WEBP"])
            if image.width * image.height > MAX_PIXELS or min(image.size) < 50:
                raise ValidationError({"photo": "Send a photo between 50 pixels and 16 megapixels."})
            image.draft("RGB", (SIDE, SIDE))  # a large JPEG is read at a smaller size, which saves memory
            image = ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise ValidationError({"photo": "This file is not a photo that we can read. Use JPEG, PNG or WebP."}) from error
    image.thumbnail((SIDE, SIDE))
    return image


def count(pet):
    """The model uses the number of real photos as soon as there is one."""
    pet.photos = pet.pictures.count()
    pet.save(update_fields=["photos"])


def add(pet_id, file):
    image = read(file)
    settings.MEDIA_ROOT.mkdir(parents=True, exist_ok=True)
    with transaction.atomic():
        pet = Pet.objects.select_for_update().get(pk=pet_id)
        if pet.pictures.count() >= MOST:
            raise ValidationError({"photo": f"A pet has {MOST} photos at most."})
        photo = Photo.objects.create(pet=pet)
        image.save(path(photo.pk), "JPEG", quality=82, optimize=True)
        count(pet)
    return photo


def remove(photo):
    with transaction.atomic():
        pet = photo.pet
        file = path(photo.pk)
        photo.delete()
        count(pet)
        transaction.on_commit(lambda: file.unlink(missing_ok=True))


@require_GET
def show(request, photo_id):
    """A photo. When its shelter is suspended, only its own account and the managers see it."""
    photo = Photo.objects.select_related("pet__shelter").filter(pk=photo_id).first()
    if photo is None or not path(photo_id).is_file():
        raise Http404
    if not (photo.pet.shelter.active or photo.pet.shelter.owner_id == request.user.id or request.user.is_staff):
        raise Http404
    answer = FileResponse(path(photo_id).open("rb"), content_type="image/jpeg")
    answer["Cache-Control"] = "public, max-age=86400" if photo.pet.shelter.active else "private, no-store"
    return answer
