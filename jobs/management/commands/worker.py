from django.core.management.base import BaseCommand

from jobs.worker import Worker


class Command(BaseCommand):
    help = "Run the background job worker (scans, plate recognition)."

    def add_arguments(self, parser):
        parser.add_argument(
            "--threads",
            type=int,
            default=2,
            help="Concurrent jobs (one per job type at a time).",
        )

    def handle(self, *args, **options):
        Worker(threads=options["threads"]).run_forever()
