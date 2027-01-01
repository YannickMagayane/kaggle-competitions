from django.db import migrations, models


def all_active(apps, schema_editor):
    """Shelters no longer wait for a check: each one is active until a manager suspends it."""
    apps.get_model("pets", "Shelter").objects.update(active=True)


class Migration(migrations.Migration):

    dependencies = [("pets", "0004_shelter_accounts_and_photos")]

    operations = [
        migrations.RenameField("shelter", "verified", "active"),
        migrations.AlterField("shelter", "active", models.BooleanField(default=True, help_text="False: suspended by a manager. Its pets are hidden and it cannot publish")),
        migrations.RunPython(all_active, migrations.RunPython.noop),
    ]
