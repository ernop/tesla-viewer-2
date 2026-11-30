from datetime import datetime

from django.core.management.base import BaseCommand, CommandError

from jobs.models import Job
from library.models import VideoSet
from vehicles.enqueue import ANALYSIS_VERSION, enqueue_vehicle_scan


class Command(BaseCommand):
    help = "Queue or run vehicle detection and make/model/year identification."

    def add_arguments(self, parser):
        parser.add_argument("--set", type=int, help="One VideoSet id.")
        parser.add_argument(
            "--all", action="store_true", help="Every unprocessed or failed set."
        )
        parser.add_argument(
            "--force", action="store_true", help="Re-scan even completed sets."
        )
        parser.add_argument(
            "--model", type=str, default=None, help="Override classifier model name."
        )
        parser.add_argument(
            "--fps", type=float, default=4.0, help="Frame sampling rate (default 4.0)."
        )
        parser.add_argument(
            "--limit",
            type=int,
            default=None,
            help="Optional maximum number of tracked vehicles to classify.",
        )
        parser.add_argument(
            "--sync",
            action="store_true",
            help="Run immediately in this process while keeping a Job row.",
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
                    vehicle_scan_state__in=(
                        VideoSet.PlateScanState.NONE,
                        VideoSet.PlateScanState.FAILED,
                    )
                )
        else:
            raise CommandError("Pass --set <id> or --all.")

        candidates = list(sets.order_by("-start"))
        if not options["sync"]:
            queued = 0
            for video_set in candidates:
                _, created = enqueue_vehicle_scan(video_set)
                if created:
                    queued += 1
            self.stdout.write(
                self.style.SUCCESS(
                    f"Queued {queued} vehicle scan(s) ({len(candidates)} candidates)."
                )
            )
            return

        from vehicles.pipeline import run_vehicle_scan_job

        for video_set in candidates:
            job, created = enqueue_vehicle_scan(video_set, priority=1)
            if not created and job.state == Job.State.RUNNING:
                raise CommandError(f"Vehicle scan job #{job.pk} is already running.")
            Job.objects.filter(pk=job.pk).update(
                state=Job.State.RUNNING,
                started_at=datetime.now(),
                attempts=job.attempts + 1,
                error="",
            )
            job.refresh_from_db()
            try:
                run_vehicle_scan_job(
                    job,
                    model=options["model"],
                    fps=options["fps"],
                    limit=options["limit"],
                )
                Job.objects.filter(pk=job.pk).update(
                    state=Job.State.COMPLETE,
                    finished_at=datetime.now(),
                    error="",
                )
                self.stdout.write(
                    self.style.SUCCESS(
                        f"Completed vehicle scan on VideoSet #{video_set.pk} (v{ANALYSIS_VERSION})."
                    )
                )
            except Exception as exc:
                Job.objects.filter(pk=job.pk).update(
                    state=Job.State.FAILED,
                    finished_at=datetime.now(),
                    error=str(exc)[:2000],
                )
                raise
