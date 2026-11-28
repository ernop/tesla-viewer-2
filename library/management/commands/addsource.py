from pathlib import Path

from django.core.management.base import BaseCommand, CommandError

from jobs.models import Job
from jobs.queue import enqueue
from library.models import MediaSource


class Command(BaseCommand):
    help = "Register a local video folder as a media source and queue a scan."

    def add_arguments(self, parser):
        parser.add_argument("path", help="Folder containing TeslaCam footage.")
        parser.add_argument("--label", default="", help="Display name for the source.")

    def handle(self, *args, **options):
        path = Path(options["path"]).expanduser().resolve()
        if not path.is_dir():
            raise CommandError(f"Not a folder: {path}")
        source, created = MediaSource.objects.get_or_create(
            path=str(path), defaults={"label": options["label"] or path.name}
        )
        if not created and options["label"]:
            source.label = options["label"]
            source.save(update_fields=["label"])
        job, queued = enqueue(
            Job.Type.SCAN_SOURCE, f"scan:{source.pk}", source=source, priority=50
        )
        state = "created" if created else "already registered"
        queue_note = f"scan job #{job.pk} queued" if queued else f"scan job #{job.pk} already active"
        self.stdout.write(self.style.SUCCESS(f"Source {source} {state}; {queue_note}."))
