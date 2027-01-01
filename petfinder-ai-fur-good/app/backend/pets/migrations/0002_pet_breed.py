from django.db import migrations, models


def usual_breeds(apps, schema_editor):
    """Pets saved before this field: mixed dogs become "mixed breed", cats the most common breed. Others stay at 0, "other"."""
    Pet = apps.get_model("pets", "Pet")
    Pet.objects.filter(species=1, mixed_breed=True).update(breed=307)
    Pet.objects.filter(species=2).update(breed=266)


class Migration(migrations.Migration):
    dependencies = [("pets", "0001_initial")]
    operations = [
        migrations.AddField("pet", "breed", models.PositiveSmallIntegerField(default=0, help_text="Number in shared/breeds.json, 0 for any other breed")),
        migrations.RunPython(usual_breeds, migrations.RunPython.noop),
    ]
