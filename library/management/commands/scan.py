from django.core.management.base import BaseCommand, CommandError

from jobs.models import Job
from jobs.queue import enqueue
from library.models import MediaSource


class Command(BaseCommand):
    help = "Queue a rescan of one media source, or all of them."

    def add_arguments(self, parser):
        parser.add_argument("--source", type=int, help="MediaSource id (default: all).")

    def handle(self, *args, **options):
        if options["source"]:
            sources = MediaSource.objects.filter(pk=options["source"])
            if not sources:
                raise CommandError(f"No media source with id {options['source']}.")
        else:
            sources = MediaSource.objects.all()
        if not sources:
            self.stdout.write("No media sources registered. Use addsource first.")
            return
        for source in sources:
            job, queued = enqueue(
                Job.Type.SCAN_SOURCE, f"scan:{source.pk}", source=source, priority=50
            )
            note = "queued" if queued else "already active"
            self.stdout.write(f"{source}: scan job #{job.pk} {note}.")
