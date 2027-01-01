"""The interface's page, with a title, a text and an image for the previews of WhatsApp, Facebook and others."""
from functools import lru_cache

from django.conf import settings
from django.http import Http404, HttpResponse
from django.utils.html import format_html, format_html_join

from .models import Pet, Species


@lru_cache(maxsize=1)
def template():
    file = settings.FRONTEND / "index.html"
    if not file.is_file():
        raise Http404("The interface is not built. Use the address of the development server.")
    return file.read_text()


def page(request, title, text, image, status=200, photo=None):
    """Every value is escaped: names and needs are typed by shelters."""
    tags = {"og:type": "website", "og:site_name": "Long Wait Club", "og:title": title, "og:description": text,
            "og:url": request.build_absolute_uri(request.path), "og:image": request.build_absolute_uri(photo or f"/share/{image}.png"),
            **({} if photo else {"og:image:width": "1200", "og:image:height": "630"}), "twitter:card": "summary_large_image"}
    head = format_html_join("", '<meta property="{}" content="{}" />', tags.items())
    return HttpResponse(template().replace("</head>", format_html("{}</head>", head), 1), status=status)


def home(request):
    return page(request, "Some pets wait and wait. Sponsor them first.",
                "A model finds the shelter pets that risk waiting more than 100 days. See them first, and fund one need.", "home")


def pet(request, pet_id):
    found = Pet.objects.visible_to(request.user).with_raised().select_related("shelter").filter(pk=pet_id).first()
    if found is None:
        return page(request, "This pet has no page", "See the pets that are waiting now.", "home", status=404)
    photo = found.pictures.first()
    image = f"{found.species}-{found.color}-{min(found.colors, 2)}"
    if found.adopted:
        return page(request, f"{found.name} has found a home", "Other pets are still waiting. See who needs help first.", image)
    kind = "dog" if found.species == Species.DOG else "cat"
    return page(request, f"{found.name} is waiting for a home in {found.shelter.city}",
                f"{found.need} for this {kind}: RM {min(found.raised, found.goal)} of {found.goal} raised. "
                f"{round(found.risk * 100)} in 100 similar pets still wait after 100 days.", image, photo=photo.url if photo else None)
