from django.core.management.base import BaseCommand, CommandError

from library.models import VideoSet
from plates.enqueue import enqueue_plate_scan


class Command(BaseCommand):
    help = "Queue plate recognition for video sets."

    def add_arguments(self, parser):
        parser.add_argument("--set", type=int, help="One VideoSet id.")
        parser.add_argument(
            "--all", action="store_true", help="Every unprocessed or failed set."
        )
        parser.add_argument(
            "--force", action="store_true", help="Re-scan even completed sets."
        )

    def handle(self, *args, **options):
        if options["set"]:
            sets = VideoSet.objects.filter(pk=options["set"])
            if not sets:
                raise CommandError(f"No video set with id {options['set']}.")
        elif options["all"]:
            sets = VideoSet.objects.all()
            if not options["force"]:
                sets = sets.filter(
                    plate_scan_state__in=(
                        VideoSet.PlateScanState.NONE,
                        VideoSet.PlateScanState.FAILED,
                    )
                )
        else:
            raise CommandError("Pass --set <id> or --all.")

        candidates = list(sets.order_by("-start"))
        queued = 0
        for video_set in candidates:
            job, created = enqueue_plate_scan(video_set)
            if created:
                queued += 1
        self.stdout.write(
            self.style.SUCCESS(
                f"Queued {queued} plate scan(s) ({len(candidates)} candidates)."
            )
        )
