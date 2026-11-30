"""
The GPU gate: coordinates which programs may use a single GPU, and when.

Before a program puts anything on the GPU it takes a hold, declaring what it loads,
the most GPU memory it will use (GB = 2^30 bytes, nvidia-smi MiB / 1024), its lane,
and how long it expects to hold. The gate admits it when that claim fits beside what
the GPU already holds and nothing more urgent is waiting; otherwise it waits in line,
or is turned away when it will not wait. A holder in a lane below one that waits is
asked to yield between items (`should_yield`). A hold ends when its program calls
`let_go()` or its process exits (tracked via `/proc/<pid>/stat` start time).

State is file-locked under `~/.local/state/gpu/` (`ledger.json` under `ledger.lock`,
`history.jsonl`, `alerts.json`) -- no daemon or database required. Optional machine
settings (`status_url`, `project_groups`) live in `~/.config/gpu-gate/settings.json`.
Requires only Python 3.10+ stdlib and `nvidia-smi`.

    hold(what, gb) ... let_go(what)    or    with held(what, gb): ...
    should_yield()                     between items: whether a more urgent lane waits
    declare(what, minutes)             remaining booked GPU work
    concern(text)                      surface a concern on status + desktop alerts
    snapshot(), alerts(snapshot)       live state for `gpu status` and status pages
    notify_alerts()                    desktop alert + outside-gate compute tracker (`gpu watch`)
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
import zlib
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, time as dt_time, timedelta
from pathlib import Path

STATE = Path.home() / '.local' / 'state' / 'gpu'
CONFIG = Path.home() / '.config' / 'gpu-gate' / 'settings.json'

# Most urgent first: now (interactive/waited-on), new (keep up with arrivals),
# backfill (everything else; yields to both and settles before re-entering).
LANES = ('now', 'new', 'backfill')
HEADROOM_GB = 1.0  # never claimed: desktop compositor and windows grow
POLL_SECONDS = 2.0
AGAIN_IN_MINUTES = 15.0  # a turned-away request still holds priority against lower lanes this long
# A backfill that stepped aside waits until urgent holders have let go for this long
# so bursty urgent work does not thrash slow engine restarts.
SETTLE_MINUTES = 5.0
QUEUE_WAIT_SECONDS = 120
DECLARED_HOURS = 24  # unrenewed declaration lapses after this (or 2x minutes if longer)
CONCERN_DAYS = 3
# Alert thresholds
NOW_WAIT_MINUTES = 15
WAIT_MINUTES = 60
OVERDUE_TIMES, OVERDUE_GRACE_MINUTES = 2, 30
OVER_CLAIM_GB = 1.0
BOOKED_HOURS = 8
# Bounded timeout because desktop notification daemons can stall.
NOTIFY_SECONDS = 10
NOTIFY_RETRY_MINUTES = 30
HISTORY_DAYS_DEFAULT = 7
HISTORY_DAYS_MAX = 90
OUTSIDE_STALE_MINUTES = 3
COLOR_SLOTS = 12

_DEFAULT = object()
_config: dict = {'who': '', 'lane': 'backfill', 'minutes': 60.0, 'wait': None, 'again_in': AGAIN_IN_MINUTES}


class Busy(RuntimeError):
    """The GPU has no room for the hold now, or something more urgent waits for it: try again later."""


class Unreadable(RuntimeError):
    """nvidia-smi cannot say what the GPU holds, so the gate cannot decide."""


class Broken(RuntimeError):
    """The ledger or settings file is corrupt."""


@dataclass(frozen=True)
class GateSettings:
    status_url: str = ''
    project_groups: tuple[tuple[str, tuple[str, ...]], ...] = ()

    @property
    def color_slots(self) -> dict[str, int]:
        return {name: idx for idx, (name, _) in enumerate(self.project_groups)}


def load_settings(path: Path | None = None) -> GateSettings:
    """Read optional machine settings from CONFIG (`settings.json`).

    Absent file returns empty defaults so zero-config CLI usage works everywhere.
    A present but invalid file raises Broken loudly.
    """
    cfg_path = CONFIG if path is None else path
    try:
        text = cfg_path.read_text(encoding='utf-8')
    except FileNotFoundError:
        return GateSettings()
    except OSError as exc:
        raise Broken(f'Could not read {cfg_path}: {exc}') from exc
    try:
        raw = json.loads(text)
    except ValueError as exc:
        raise Broken(f'{cfg_path} is not valid JSON: {exc}') from exc
    if not isinstance(raw, dict):
        raise Broken(f'{cfg_path} must contain a JSON object')

    status_url = raw.get('status_url', '')
    if not isinstance(status_url, str):
        raise Broken(f'{cfg_path}: status_url must be a string')

    raw_groups = raw.get('project_groups', {})
    if not isinstance(raw_groups, dict):
        raise Broken(f'{cfg_path}: project_groups must be an object mapping label -> list of prefixes')
    groups: list[tuple[str, tuple[str, ...]]] = []
    for label, prefixes in raw_groups.items():
        if not isinstance(label, str) or not label.strip():
            raise Broken(f'{cfg_path}: project_groups keys must be non-empty strings')
        if not isinstance(prefixes, list) or not all(isinstance(p, str) and p for p in prefixes):
            raise Broken(f'{cfg_path}: project_groups[{label!r}] must be a list of non-empty strings')
        groups.append((label.strip(), tuple(prefixes)))
    return GateSettings(status_url=status_url.strip(), project_groups=tuple(groups))


def configure(who: str, lane: str = 'backfill', *, minutes: float | None = 60.0, wait: float | None = None,
              again_in: float = AGAIN_IN_MINUTES) -> None:
    """Set default identity and lane options for holds taken by this process."""
    _check_lane(lane)
    _config.update(who=who, lane=lane, minutes=minutes, wait=wait, again_in=again_in)


def identity() -> dict:
    """configure()'s arguments for this process, for a child process to inherit."""
    return {'who': _who(), **{key: _config[key] for key in ('lane', 'minutes', 'wait', 'again_in')}}


def hold(what: str, gb: float, *, alone: bool = False, via: str = '', lane: str | None = None, who: str | None = None,
         minutes=_DEFAULT, wait=_DEFAULT, again_in=_DEFAULT, report=None) -> None:
    """Hold the GPU for what, at most gb GB; return once admitted, or immediately if already held by this pid.

    alone=True reserves all remaining free room (at least gb) with no other process beside it (e.g. Ollama).
    via='ollama' attributes memory to Ollama's runner processes rather than this pid's children.
    Waits up to `wait` seconds (None = indefinitely, 0 = fail immediately), then raises Busy.
    """
    lane, who = lane or _config['lane'], who or _who()
    minutes = _config['minutes'] if minutes is _DEFAULT else minutes
    wait = _config['wait'] if wait is _DEFAULT else wait
    again_in = _config['again_in'] if again_in is _DEFAULT else again_in
    _check_lane(lane)
    if gb <= 0:
        raise ValueError(f'{what}: claim more than 0 GB')
    me = _me()
    hold_key, request_key = f"{me['pid']}:{what}", f'{who}|{what}'
    give_up = None if wait is None else time.monotonic() + wait
    said = ''
    try:
        while True:
            busy = ''
            with _ledger() as ledger:
                mine = ledger['holds'].get(hold_key)
                if mine:
                    if not alone and gb > mine['gb'] + 0.005:
                        raise ValueError(f"{what} holds {mine['gb']:.1f} GB already; let go before claiming more")
                    new_gb = mine['gb'] if alone else round(float(gb), 2)
                    mine.update(lane=lane, minutes=minutes, gb=new_gb,
                                max_gb=max(mine.get('max_gb', mine['gb']), mine['gb'], new_gb))
                    return
                now = _now()
                request = ledger['requests'].setdefault(request_key, {'who': who, 'what': what, 'first': _iso(now),
                                                                      'times': 0})
                request.update(lane=lane, gb=round(float(gb), 2), alone=alone, via=via, minutes=minutes,
                               pid=me['pid'], active=me, until=None, asked=_iso(now))
                account = _account(ledger, read_memory())
                _note_peaks(ledger, account)
                why = _refusal(ledger, request, account)
                if not why:
                    del ledger['requests'][request_key]
                    ledger['stepped'].pop(who, None)
                    claim = round(_room_for(request, account) if alone else float(gb), 2)
                    ledger['holds'][hold_key] = {
                        'who': who, 'what': what, 'lane': lane, 'alone': alone, 'via': via, 'minutes': minutes,
                        'gb': claim, 'max_gb': claim, 'peak_gb': None, 'since': _iso(now),
                        'asked': request['first'], 'pid': me['pid'], 'start': me['start'],
                    }
                    return
                request['why'] = why
                if give_up is not None and time.monotonic() >= give_up:
                    request.update(active=None, until=_iso(now + timedelta(minutes=again_in)),
                                   times=request['times'] + 1)
                    busy = why
            if busy:
                raise Busy(f'{what} cannot have the GPU now: {busy}')
            if report and why != said:
                report(why)
            said = why
            time.sleep(POLL_SECONDS if give_up is None else max(0.0, min(POLL_SECONDS, give_up - time.monotonic())))
    except Busy:
        raise
    except BaseException:
        with contextlib.suppress(Broken):
            _withdraw(request_key, me)
        raise


def let_go(what: str | None = None, *, peak_gb: float | None = None) -> None:
    """End this process's hold of what (or all its holds) and append finished span(s) to history.jsonl."""
    pid = os.getpid()
    now = _now()
    with _ledger() as ledger:
        for key in [key for key, held_now in ledger['holds'].items()
                    if held_now['pid'] == pid and (what is None or held_now['what'] == what)]:
            held_now = ledger['holds'].pop(key)
            ledger['ended'][held_now['who']] = _iso(now)
            _append_history(_hold_record(held_now, now, 'let_go', peak_gb=peak_gb))


@contextlib.contextmanager
def held(what: str, gb: float, **options):
    """hold() for the block, let_go() after it."""
    hold(what, gb, **options)
    try:
        yield
    finally:
        let_go(what)


def holding(what: str | None = None) -> bool:
    """Whether this process currently holds the GPU for what (or for anything)."""
    pid = os.getpid()
    with _ledger() as ledger:
        return any(held_now['pid'] == pid and (what is None or held_now['what'] == what)
                   for held_now in ledger['holds'].values())


def should_yield(lane: str | None = None, *, who: str | None = None) -> bool:
    """Whether a request in a more urgent lane waits for room it cannot currently get."""
    lane, who = lane or _config['lane'], who or _who()
    with _ledger() as ledger:
        urgent = [request for request in ledger['requests'].values() if _rank(request['lane']) < _rank(lane)]
        if not urgent:
            return False
        account = _account(ledger, read_memory())
        _note_peaks(ledger, account)
        waiting = sorted({request['who'] for request in urgent if _refusal(ledger, request, account)})
        if waiting and lane == 'backfill':
            ledger['stepped'][who] = {'at': _iso(_now()), 'for': waiting}
        return bool(waiting)


def declare(what: str, minutes: float | None, *, items: int | None = None, lane: str | None = None,
            who: str | None = None) -> None:
    """Declare remaining GPU minutes for what (0 or None clears it). Unrenewed entries lapse after DECLARED_HOURS."""
    lane, who = lane or _config['lane'], who or _who()
    _check_lane(lane)
    key = f'{who}|{what}'
    with _ledger() as ledger:
        if not minutes:
            ledger['declared'].pop(key, None)
            return
        now = _now()
        lasts = max(timedelta(hours=DECLARED_HOURS), timedelta(minutes=2 * minutes))
        ledger['declared'][key] = {'who': who, 'what': what, 'lane': lane, 'minutes': round(float(minutes), 1),
                                   'items': items, 'updated': _iso(now), 'until': _iso(now + lasts)}


def concern(text: str | None, *, who: str | None = None) -> None:
    """Surface a concern on status output and desktop alerts (None or '' clears it; lapses after CONCERN_DAYS)."""
    who = who or _who()
    with _ledger() as ledger:
        if not text:
            ledger['concerns'].pop(who, None)
            return
        now = _now()
        ledger['concerns'][who] = {'who': who, 'text': text.strip()[:600], 'since': _iso(now),
                                   'until': _iso(now + timedelta(days=CONCERN_DAYS))}


# GPU memory reading


@dataclass
class Memory:
    total: float  # GB available to programs (total minus driver-reserved)
    used: float  # GB used by all processes, compute and graphics
    apps: dict[int, float]  # GB per compute process pid


def read_memory() -> Memory:
    """Read current GPU memory from nvidia-smi. Raises Unreadable on failure."""
    rows = _smi('--query-gpu=memory.total,memory.reserved,memory.used')
    if len(rows) != 1:
        raise Unreadable(f'nvidia-smi lists {len(rows)} GPUs; the gate knows one')
    try:
        total, reserved, used = (float(value) / 1024 for value in rows[0])
        apps: dict[int, float] = {}
        for pid, mib in _smi('--query-compute-apps=pid,used_memory'):
            apps[int(pid)] = apps.get(int(pid), 0.0) + float(mib) / 1024
    except ValueError as exc:
        raise Unreadable(f'nvidia-smi answered something the gate cannot read: {exc}') from exc
    return Memory(total - reserved, used, apps)


@dataclass
class Snapshot:
    at: datetime
    total: float = 0.0  # GB
    used: float = 0.0
    room: float = 0.0  # GB available for a new hold
    holders: list[dict] = field(default_factory=list)
    waiting: list[dict] = field(default_factory=list)
    outside: list[dict] = field(default_factory=list)
    declared: list[dict] = field(default_factory=list)
    concerns: list[dict] = field(default_factory=list)
    booked_minutes: float = 0.0
    error: str = ''


@dataclass(frozen=True)
class Alert:
    key: str  # stable while the alert persists
    severity: str  # 'problem' or 'check'
    title: str
    text: str
    amount: float = 0.0  # current magnitude for growing alerts (booked minutes)
    again: float = 0.0  # re-notify once amount grows by this much above the minimum since last shown


def snapshot() -> Snapshot:
    """Current GPU holders, waiters, outside processes, booked work, and concerns."""
    snap = Snapshot(at=_now())
    try:
        with _ledger() as ledger:
            try:
                account = _account(ledger, read_memory())
                _note_peaks(ledger, account)
            except Unreadable as exc:
                account, snap.error = None, str(exc)
            _fill(snap, ledger, account)
    except Broken as exc:
        snap.error = str(exc)
    return snap


def alerts(snap: Snapshot) -> list[Alert]:
    """Active alerts derived from a Snapshot."""
    out = []
    if snap.error:
        out.append(Alert('unreadable', 'problem', 'The GPU gate cannot read the GPU', snap.error))
    for waiting in snap.waiting:
        limit = NOW_WAIT_MINUTES if waiting['lane'] == 'now' else WAIT_MINUTES
        if waiting['waited_minutes'] >= limit:
            out.append(Alert(
                f"wait:{waiting['who']}|{waiting['what']}", 'problem' if waiting['lane'] == 'now' else 'check',
                f"{waiting['who']} waits for the GPU",
                f"{waiting['who']} has waited since {_clock(waiting['first'])} to load {waiting['what']} "
                f"({_needs(waiting)}, lane {waiting['lane']}): {waiting['why']}"))
    for holder in snap.holders:
        if holder['overdue']:
            out.append(Alert(
                f"overdue:{holder['pid']}", 'check', f"{holder['who']} holds the GPU past its time",
                f"{holder['who']} has held {holder['gb']:.1f} GB for {holder['what']} since {_clock(holder['since'])}, "
                f"past the {duration(holder['minutes'])} it said; stuck, it keeps that memory from every other "
                f"program (pid {holder['pid']})"))
        if holder['over']:
            out.append(Alert(
                f"over:{holder['pid']}", 'check', f"{holder['who']} uses more of the GPU than it claimed",
                f"{holder['who']} uses {holder['using']:.1f} GB for {holder['what']}, more than the "
                f"{holder['gb']:.1f} GB it claimed, so programs let in beside it may run out of memory"))
    if snap.booked_minutes >= BOOKED_HOURS * 60:
        top = ', '.join(f"{entry['who']}, {entry['what']}: {duration(entry['minutes'])}"
                        for entry in snap.declared[:3])
        more = f' and {len(snap.declared) - 3} more' if len(snap.declared) > 3 else ''
        out.append(Alert(
            'booked', 'check', f'The GPU is booked for {duration(snap.booked_minutes)}',
            f'Programs have declared {duration(snap.booked_minutes)} of GPU work still to do: {top}{more}',
            amount=snap.booked_minutes, again=BOOKED_HOURS * 60))
    for entry in snap.concerns:
        out.append(Alert(f"concern:{entry['who']}", 'check', f"{entry['who']} has a concern about the GPU",
                         f"{entry['who']}: {entry['text']}"))
    return out


def notify_alerts(send=None) -> dict:
    """Send a desktop notification once for each new alert and track outside-gate pure-compute processes.

    Intended to run every minute via `gpu-gate-watch.timer` (`gpu watch`). Returns alert_state().
    """
    send = send or desktop_notification
    settings = load_settings()
    with contextlib.suppress(Broken):
        record_outside()
    current = {alert.key: alert for alert in alerts(snapshot())}
    STATE.mkdir(parents=True, exist_ok=True)
    path = STATE / 'alerts.json'
    with open(STATE / 'alerts.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        known = _read_json(path)
        now = _now()
        state = {}
        for key, alert in current.items():
            entry = known.get(key) or {'since': _iso(now), 'shown': '', 'tried': '', 'error': ''}
            entry.update(severity=alert.severity, title=alert.title, text=alert.text)
            if alert.again:
                entry['least'] = min(entry.get('least', alert.amount), alert.amount)
                if entry['shown'] and alert.amount >= entry['least'] + alert.again:
                    entry.update(shown='', tried='')
            retry = not entry['tried'] or _at(entry['tried']) + timedelta(minutes=NOTIFY_RETRY_MINUTES) <= now
            if not entry['shown'] and retry:
                body = f'{alert.text}\n{settings.status_url}' if settings.status_url else alert.text
                entry['error'] = send(f'GPU: {alert.title}', body)
                entry['tried'] = _iso(now)
                entry['shown'] = '' if entry['error'] else _iso(now)
                if entry['shown'] and alert.again:
                    entry['least'] = alert.amount
            state[key] = entry
        _write_json(path, state)
    return state


def alert_state() -> dict:
    """Last-seen alert delivery state by key from STATE/alerts.json."""
    return _read_json(STATE / 'alerts.json')


def desktop_notification(title: str, text: str) -> str:
    """Show a desktop notification via notify-send; returns '' on success or an error string."""
    try:
        done = subprocess.run(['notify-send', '--app-name=GPU', '--icon=dialog-warning', title, text],
                              capture_output=True, text=True, timeout=NOTIFY_SECONDS)
    except FileNotFoundError:
        return 'notify-send is not installed'
    except subprocess.TimeoutExpired:
        return f'the desktop did not take the notification in {NOTIFY_SECONDS} s'
    if done.returncode:
        return f'notify-send exited with {done.returncode}: {(done.stderr or done.stdout).strip()[:200]}'
    return ''


# The ledger


@contextlib.contextmanager
def _ledger():
    """Read and prune ledger.json under an exclusive lock; write atomically if changed."""
    STATE.mkdir(parents=True, exist_ok=True)
    path = STATE / 'ledger.json'
    with open(STATE / 'ledger.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            text = path.read_text()
        except FileNotFoundError:
            text = ''
        try:
            ledger = json.loads(text) if text else {}
        except ValueError as exc:
            raise Broken(f'{path} is not JSON ({exc}); move it aside and the gate starts a new one') from exc
        if not isinstance(ledger, dict):
            raise Broken(f'{path} holds no ledger; move it aside and the gate starts a new one')
        for section in ('holds', 'requests', 'declared', 'concerns', 'stepped', 'ended', 'outside_active'):
            ledger.setdefault(section, {})
        now = _now()
        ledger.setdefault('history_since', _iso(now))
        _prune(ledger, now)
        yield ledger
        new = json.dumps(ledger, indent=1, sort_keys=True) + '\n'
        if new != text:
            part = path.with_name(path.name + '.part')
            part.write_text(new)
            os.replace(part, path)


def _prune(ledger: dict, now: datetime) -> None:
    for key in [key for key, held_now in ledger['holds'].items() if not _alive(held_now)]:
        held_now = ledger['holds'].pop(key)
        ledger['ended'][held_now['who']] = _iso(now)
        _append_history(_hold_record(held_now, now, 'exited'))
    for key in [key for key, entry in ledger['outside_active'].items() if not _alive(entry)]:
        entry = ledger['outside_active'].pop(key)
        _append_history(_outside_record(entry, now, 'exited'))
    for key, request in list(ledger['requests'].items()):
        if request.get('active') and not _alive(request['active']):
            del ledger['requests'][key]
        elif not request.get('active') and _at(request['until']) <= now:
            del ledger['requests'][key]
    for section in ('declared', 'concerns'):
        for key in [key for key, entry in ledger[section].items() if _at(entry['until']) <= now]:
            del ledger[section][key]
    for who in [who for who, at in ledger['ended'].items() if _at(at) + timedelta(minutes=SETTLE_MINUTES) <= now]:
        del ledger['ended'][who]
    present = set(ledger['ended'])
    present.update(entry['who'] for entry in (*ledger['holds'].values(), *ledger['requests'].values()))
    for who in [who for who, entry in ledger['stepped'].items() if not present.intersection(entry['for'])]:
        del ledger['stepped'][who]


# Usage history (STATE/history.jsonl)


def _note_peaks(ledger: dict, account: _Account) -> None:
    """Update peak observed VRAM on active holds when nvidia-smi was just read."""
    for held_now in ledger['holds'].values():
        used = account.used.get(_group(held_now))
        if used is not None and used > 0:
            prev = held_now.get('peak_gb')
            rounded = round(used, 2)
            if prev is None or rounded > prev:
                held_now['peak_gb'] = rounded


def _append_history(record: dict) -> None:
    """Append one completed GPU span to STATE/history.jsonl (caller holds ledger.lock)."""
    STATE.mkdir(parents=True, exist_ok=True)
    line = (json.dumps(record, separators=(',', ':'), sort_keys=True) + '\n').encode('utf-8')
    fd = os.open(STATE / 'history.jsonl', os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(fd, line)
    finally:
        os.close(fd)


def _hold_record(held_now: dict, ended: datetime, ended_by: str, *, peak_gb: float | None = None) -> dict:
    since_at = _at(held_now['since'])
    asked_at = _at(held_now['asked']) if held_now.get('asked') else since_at
    waited = max(0.0, (since_at - asked_at).total_seconds())
    peaks = [value for value in (held_now.get('peak_gb'), peak_gb) if value is not None and value > 0]
    return {
        'who': held_now['who'],
        'what': held_now['what'],
        'lane': held_now['lane'],
        'since': held_now['since'],
        'ended': _iso(ended),
        'gb': round(float(held_now.get('max_gb', held_now['gb'])), 2),
        'peak_gb': round(max(peaks), 2) if peaks else None,
        'alone': bool(held_now.get('alone', False)),
        'via': held_now.get('via', ''),
        'waited_s': round(waited, 1),
        'ended_by': ended_by,
    }


def _outside_record(entry: dict, now: datetime, ended_by: str) -> dict:
    seen = _at(entry['seen']) if entry.get('seen') else _at(entry['since'])
    ended = now if now - seen <= timedelta(minutes=OUTSIDE_STALE_MINUTES) else seen
    return {
        'who': entry['who'],
        'what': entry['what'],
        'lane': 'outside',
        'since': entry['since'],
        'ended': _iso(ended),
        'gb': round(float(entry.get('gb', 0.0)), 2),
        'peak_gb': round(float(entry.get('peak_gb', entry.get('gb', 0.0))), 2),
        'alone': False,
        'via': entry.get('via', ''),
        'waited_s': 0.0,
        'ended_by': ended_by,
    }


def read_pure_compute() -> dict[int, int]:
    """{pid: sm_util_pct} for pure-compute (type == 'C') GPU processes from nvidia-smi pmon.

    Excludes graphics ('G') and desktop compute+graphics ('C+G': browsers, Electron apps, terminals).
    Raises Unreadable if nvidia-smi pmon fails.
    """
    try:
        done = subprocess.run(['nvidia-smi', 'pmon', '-c', '1'], capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError) as exc:
        raise Unreadable(f'nvidia-smi pmon: {type(exc).__name__}: {exc}') from exc
    if done.returncode:
        raise Unreadable(f'nvidia-smi pmon exited with {done.returncode}: {(done.stderr or done.stdout).strip()[:300]}')
    out: dict[int, int] = {}
    for line in done.stdout.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith('#'):
            continue
        cols = stripped.split()
        if len(cols) < 4 or cols[2] != 'C' or not cols[1].isdigit():
            continue
        pid = int(cols[1])
        sm = int(cols[3]) if cols[3].isdigit() else 0
        out[pid] = max(out.get(pid, 0), sm)
    return out


def _outside_label(pid: int, fallback: str, is_ollama: bool) -> tuple[str, str]:
    """(who, what) for a pure-compute process running outside the gate."""
    if is_ollama:
        return 'Ollama (outside gate)', 'unheld inference'
    try:
        raw = Path(f'/proc/{pid}/cmdline').read_bytes()
    except OSError:
        return f'Outside gate: {fallback}', 'outside the gate'
    parts = [chunk.decode('utf-8', 'replace') for chunk in raw.split(b'\x00') if chunk]
    if not parts:
        return f'Outside gate: {fallback}', 'outside the gate'
    exe = Path(parts[0]).name or fallback
    if exe.startswith('python'):
        for idx, arg in enumerate(parts[1:], start=1):
            if arg == '-m' and idx + 1 < len(parts):
                mod = parts[idx + 1]
                return f'Outside gate: {mod}', f'{exe} -m {mod}'
            if not arg.startswith('-'):
                script = Path(arg).name
                return f'Outside gate: {script}', f'{exe} {script}'
    return f'Outside gate: {exe}', 'outside the gate'


def record_outside() -> None:
    """Track pure-compute ('C') GPU processes outside the gate and log ended spans to history.jsonl.

    Skips desktop/browser C+G processes and idle warm Ollama runners (sm == 0).
    """
    try:
        memory = read_memory()
        pure_compute = read_pure_compute()
    except Unreadable:
        return
    now = _now()
    with _ledger() as ledger:
        account = _account(ledger, memory)
        _note_peaks(ledger, account)
        active_keys: set[str] = set()
        for entry in account.outside:
            pid = entry.get('pid')
            if pid is None or pid not in pure_compute:
                continue
            sm = pure_compute[pid]
            if entry.get('ollama') and sm == 0:
                continue
            stat = _stat(pid)
            if stat is None:
                continue
            key = f'{pid}:{stat[1]}'
            active_keys.add(key)
            current = ledger['outside_active'].get(key)
            gb = round(float(entry['gb']), 2)
            if current:
                current['seen'] = _iso(now)
                current['peak_gb'] = round(max(float(current.get('peak_gb', 0.0)), gb), 2)
            else:
                who, what = _outside_label(pid, entry['name'], bool(entry.get('ollama')))
                ledger['outside_active'][key] = {
                    'who': who, 'what': what, 'since': _iso(now), 'seen': _iso(now),
                    'gb': gb, 'peak_gb': gb, 'pid': pid, 'start': stat[1],
                    'via': 'ollama' if entry.get('ollama') else '',
                }
        for key in [k for k in ledger['outside_active'] if k not in active_keys]:
            ended_entry = ledger['outside_active'].pop(key)
            _append_history(_outside_record(ended_entry, now, 'sample'))


def project_group(who: str, *, groups: tuple[tuple[str, tuple[str, ...]], ...] | None = None) -> str:
    """Map a raw gate caller name (`who`) to its configured project/goal label."""
    if groups is None:
        groups = load_settings().project_groups
    name = (who or '').strip()
    lower = name.lower()
    for label, prefixes in groups:
        if any(lower.startswith(prefix.lower()) for prefix in prefixes):
            return label
    return name or 'Unknown'


def _assign_colors(groups: list[str], fixed_slots: dict[str, int]) -> dict[str, int]:
    """Deterministic color slot (0..COLOR_SLOTS-1) per group: fixed for configured projects, CRC32 for others."""
    mapping: dict[str, int] = {}
    used: set[int] = set()
    for name in groups:
        if name in fixed_slots:
            slot = fixed_slots[name] % COLOR_SLOTS
            mapping[name] = slot
            used.add(slot)
    for name in groups:
        if name in mapping:
            continue
        start = zlib.crc32(name.encode('utf-8')) % COLOR_SLOTS
        slot = next(((start + offset) % COLOR_SLOTS for offset in range(COLOR_SLOTS)
                     if (start + offset) % COLOR_SLOTS not in used), start)
        mapping[name] = slot
        used.add(slot)
    return mapping


def _read_history_records() -> tuple[list[dict], str]:
    """Read STATE/history.jsonl. Returns (records, error_message)."""
    path = STATE / 'history.jsonl'
    try:
        text = path.read_text(encoding='utf-8')
    except FileNotFoundError:
        return [], ''
    except OSError as exc:
        return [], f'Could not read {path}: {exc}'
    records: list[dict] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except ValueError as exc:
            return records, f'{path}:{lineno} is not JSON ({exc})'
        if not isinstance(obj, dict) or 'since' not in obj or 'ended' not in obj:
            return records, f'{path}:{lineno} is missing required span fields'
        records.append(obj)
    return records, ''


def _union_seconds(intervals: list[tuple[float, float]]) -> float:
    """Wall-clock seconds covered by the union of [start, end] intervals."""
    valid = sorted((a, b) for a, b in intervals if b > a)
    if not valid:
        return 0.0
    total = 0.0
    cur_start, cur_end = valid[0]
    for start, end in valid[1:]:
        if start <= cur_end:
            cur_end = max(cur_end, end)
        else:
            total += cur_end - cur_start
            cur_start, cur_end = start, end
    return total + (cur_end - cur_start)


def _pack_rows(spans: list[dict]) -> int:
    """Assign each span a non-overlapping vertical sub-lane `row` (0, 1, ...) and return row_count."""
    if not spans:
        return 1
    spans.sort(key=lambda item: (item['start_s'], -item['end_s']))
    row_ends: list[float] = []
    for span in spans:
        placed = None
        for idx, end_s in enumerate(row_ends):
            if span['start_s'] >= end_s:
                placed = idx
                row_ends[idx] = max(end_s, span['end_s'])
                break
        if placed is None:
            placed = len(row_ends)
            row_ends.append(span['end_s'])
        span['row'] = placed
    return max(1, len(row_ends))


def _day_label(day: date, today: date) -> str:
    if day == today:
        return 'Today'
    if day == today - timedelta(days=1):
        return 'Yesterday'
    return f'{day:%a %b} {day.day}'


def usage_summary(days: int = HISTORY_DAYS_DEFAULT, *, now: datetime | None = None) -> dict:
    """Per-day 24-hour GPU usage timeline, per-project totals, and live status for APIs, dashboards, and CLI."""
    days = max(1, min(HISTORY_DAYS_MAX, int(days)))
    now = now or _now()
    tz = now.tzinfo
    today = now.date()
    settings = load_settings()

    snap = Snapshot(at=now)
    history_since = ''
    live_spans: list[dict] = []
    try:
        with _ledger() as ledger:
            history_since = ledger.get('history_since', '')
            try:
                account = _account(ledger, read_memory())
                _note_peaks(ledger, account)
            except Unreadable as exc:
                account, snap.error = None, str(exc)
            _fill(snap, ledger, account)
            for held_now in ledger['holds'].values():
                rec = _hold_record(held_now, now, 'active')
                rec['active'] = True
                live_spans.append(rec)
            for out_now in ledger['outside_active'].values():
                rec = _outside_record(out_now, now, 'active')
                rec['ended'] = _iso(now)
                rec['active'] = True
                live_spans.append(rec)
    except Broken as exc:
        snap.error = str(exc)

    records, history_error = _read_history_records()
    all_spans: list[dict] = []
    earliest_since: datetime | None = _at(history_since) if history_since else None

    for rec in records:
        try:
            s_at = _at(rec['since']).astimezone(tz)
            e_at = _at(rec['ended']).astimezone(tz)
        except ValueError:
            continue
        if e_at < s_at:
            e_at = s_at
        if earliest_since is None or s_at < earliest_since:
            earliest_since = s_at
        all_spans.append({**rec, '_start': s_at, '_end': e_at, 'active': False})

    for rec in live_spans:
        s_at = _at(rec['since']).astimezone(tz)
        e_at = max(s_at, now)
        if earliest_since is None or s_at < earliest_since:
            earliest_since = s_at
        all_spans.append({**rec, '_start': s_at, '_end': e_at, 'active': True})

    recording_since = _iso(earliest_since) if earliest_since else ''
    recording_date = earliest_since.date() if earliest_since else today

    day_dates = [today - timedelta(days=offset) for offset in range(days)]
    today_start = datetime.combine(today, dt_time.min).astimezone(tz)

    group_totals: dict[str, dict] = {}
    day_buckets: list[dict] = []
    total_active_s = 0.0
    total_runs = 0
    days_with_usage = 0

    for d in day_dates:
        day_start = datetime.combine(d, dt_time.min).astimezone(tz)
        day_end = datetime.combine(d + timedelta(days=1), dt_time.min).astimezone(tz)
        day_length_s = max(1.0, (day_end - day_start).total_seconds())
        clipped: list[dict] = []
        day_by_group: dict[str, float] = {}

        for span in all_spans:
            s_at, e_at = span['_start'], span['_end']
            if e_at < day_start or s_at >= day_end:
                continue
            if e_at == day_start and s_at < day_start:
                continue
            seg_start = max(s_at, day_start)
            seg_end = min(e_at, day_end)
            start_s = max(0.0, (seg_start - day_start).total_seconds())
            end_s = min(day_length_s, (seg_end - day_start).total_seconds())
            dur_s = max(0.0, end_s - start_s)
            total_span_s = max(0.0, (e_at - s_at).total_seconds())
            grp = project_group(span['who'], groups=settings.project_groups)
            outside = span.get('lane') == 'outside'
            clipped.append({
                'who': span['who'],
                'what': span['what'],
                'group': grp,
                'lane': span.get('lane', 'backfill'),
                'outside': outside,
                'alone': bool(span.get('alone', False)),
                'via': span.get('via', ''),
                'since': span['since'],
                'ended': None if span['active'] else span['ended'],
                'active': bool(span['active']),
                'ended_by': span.get('ended_by', ''),
                'start_s': round(start_s, 1),
                'end_s': round(end_s, 1),
                'duration_s': round(dur_s, 1),
                'total_seconds': round(total_span_s, 1),
                'gb': round(float(span.get('gb', 0.0)), 2),
                'peak_gb': None if span.get('peak_gb') is None else round(float(span['peak_gb']), 2),
                'waited_s': round(float(span.get('waited_s', 0.0)), 1),
            })
            day_by_group[grp] = day_by_group.get(grp, 0.0) + dur_s
            ginfo = group_totals.setdefault(grp, {'seconds': 0.0, 'runs': 0, 'outside': outside})
            ginfo['seconds'] += dur_s
            ginfo['runs'] += 1
            ginfo['outside'] = ginfo['outside'] and outside

        row_count = _pack_rows(clipped)
        day_active_s = _union_seconds([(item['start_s'], item['end_s']) for item in clipped])
        if clipped:
            days_with_usage += 1
        total_active_s += day_active_s
        total_runs += len(clipped)

        day_buckets.append({
            'date': d.isoformat(),
            'label': _day_label(d, today),
            'weekday': d.strftime('%a'),
            'recorded': d >= recording_date,
            'day_seconds': round(day_length_s, 1),
            'active_seconds': round(day_active_s, 1),
            'runs': len(clipped),
            'row_count': row_count,
            'by_group_raw': day_by_group,
            'spans': clipped,
        })

    ordered_groups = sorted(group_totals.keys(), key=lambda g: (-group_totals[g]['seconds'], -group_totals[g]['runs'], g.lower()))
    color_map = _assign_colors(ordered_groups, settings.color_slots)

    groups_out = [
        {
            'name': name,
            'color_index': color_map[name],
            'seconds': round(group_totals[name]['seconds'], 1),
            'runs': group_totals[name]['runs'],
            'outside': group_totals[name]['outside'],
        }
        for name in ordered_groups
    ]

    for bucket in day_buckets:
        raw_groups = bucket.pop('by_group_raw')
        bucket['by_group'] = [
            {'name': name, 'color_index': color_map[name], 'seconds': round(secs, 1)}
            for name, secs in sorted(raw_groups.items(), key=lambda kv: (-kv[1], kv[0].lower()))
        ]
        for span in bucket['spans']:
            span['color_index'] = color_map[span['group']]

    return {
        'now': _iso(now),
        'now_seconds': round(max(0.0, (now - today_start).total_seconds()), 1),
        'days_requested': days,
        'recording_since': recording_since,
        'history_error': history_error,
        'status_url': settings.status_url,
        'gpu': {
            'total_gb': round(snap.total, 2),
            'used_gb': round(snap.used, 2),
            'room_gb': round(snap.room, 2),
            'headroom_gb': HEADROOM_GB,
            'booked_minutes': round(snap.booked_minutes, 1),
            'alerts_count': len(alerts(snap)),
            'error': snap.error,
            'holders': [
                {
                    'who': h['who'], 'what': h['what'],
                    'group': project_group(h['who'], groups=settings.project_groups),
                    'lane': h['lane'], 'gb': round(h['gb'], 2),
                    'using_gb': None if h['using'] is None else round(h['using'], 2),
                    'alone': h['alone'], 'since': _iso(h['since']),
                }
                for h in snap.holders
            ],
            'waiting': [
                {
                    'who': w['who'], 'what': w['what'], 'lane': w['lane'],
                    'gb': round(w['gb'], 2), 'waited_minutes': round(w['waited_minutes'], 1),
                }
                for w in snap.waiting
            ],
        },
        'totals': {
            'active_seconds': round(total_active_s, 1),
            'runs': total_runs,
            'days_with_usage': days_with_usage,
        },
        'groups': groups_out,
        'days': day_buckets,
    }


def _withdraw(request_key: str, me: dict) -> None:
    with _ledger() as ledger:
        request = ledger['requests'].get(request_key)
        if request and request.get('active') == me:
            del ledger['requests'][request_key]


@dataclass
class _Account:
    memory: Memory
    used: dict[str, float]
    outside: list[dict]
    room: float
    idle_ollama: float


def _group(held_now: dict) -> str:
    """Whose memory a hold's claim covers: its process + children, or Ollama's runners."""
    return 'ollama' if held_now.get('via') == 'ollama' else str(held_now['pid'])


def _account(ledger: dict, memory: Memory) -> _Account:
    """Attribute VRAM to holders and outside processes, and compute free room for new holds."""
    claims: dict[str, float] = {}
    for held_now in ledger['holds'].values():
        claims[_group(held_now)] = claims.get(_group(held_now), 0.0) + held_now['gb']
    holder_pids = {int(group) for group in claims if group != 'ollama'}
    used: dict[str, float] = {}
    outside = []
    for pid, gb in sorted(memory.apps.items()):
        group, name = _owner(pid, holder_pids)
        if group in claims:
            used[group] = used.get(group, 0.0) + gb
        else:
            outside.append({'pid': pid, 'name': 'Ollama' if group == 'ollama' else name, 'gb': gb,
                            'ollama': group == 'ollama'})
    unused = sum(max(0.0, claim - used.get(group, 0.0)) for group, claim in claims.items())
    idle_ollama = sum(entry['gb'] for entry in outside if entry['ollama'])
    return _Account(memory, used, outside, memory.total - HEADROOM_GB - memory.used - unused, idle_ollama)


def _owner(pid: int, holder_pids: set[int]) -> tuple[str | None, str]:
    """Nearest holder pid among pid and its ancestors, or 'ollama' if started by ollama, else None."""
    name, ollama, current = '', False, pid
    for _ in range(100):
        stat = _stat(current)
        if stat is None:
            break
        parent, _, comm = stat
        name = name or comm
        if current in holder_pids:
            return str(current), name
        ollama = ollama or comm == 'ollama'
        if parent <= 1:
            break
        current = parent
    return ('ollama' if ollama else None), name or str(pid)


def _ahead(ledger: dict, request: dict) -> list[dict]:
    """Requests that go ahead of this one: higher lanes, or earlier active requests in the same lane."""
    out = []
    for other in ledger['requests'].values():
        if other is request:
            continue
        if _rank(other['lane']) < _rank(request['lane']) or (
                other['lane'] == request['lane'] and other.get('active') and _at(other['first']) < _at(request['first'])):
            out.append(other)
    return out


def _room_for(request: dict, account: _Account) -> float:
    """Room available to a request (Ollama requests may evict unheld warm Ollama models)."""
    return account.room + (account.idle_ollama if request.get('via') == 'ollama' else 0.0)


def _refusal(ledger: dict, request: dict, account: _Account) -> str:
    """Reason the request cannot enter now, or '' when it can."""
    others = [held_now for held_now in ledger['holds'].values() if held_now['pid'] != request['pid']]
    alone = next((held_now for held_now in others if held_now.get('alone')), None)
    if alone:
        return f"{alone['who']} has the GPU alone for {alone['what']}"
    stepped = ledger['stepped'].get(request['who']) if request['lane'] == 'backfill' else None
    if stepped:
        why = _unsettled(ledger, stepped)
        if why:
            return why
    ahead = _ahead(ledger, request)
    waits_alone = next((other for other in ahead if other.get('alone')), None)
    if waits_alone:
        return f"{waits_alone['who']} waits ahead of it to have the GPU alone ({waits_alone['lane']} lane)"
    room = _room_for(request, account)
    if request.get('alone'):
        if ahead:
            return f'{_names(ahead)} wait ahead of it'
        if others:
            return f"it needs the GPU alone, and {_names(others)} hold some of it"
        if room < request['gb']:
            return f"{max(room, 0.0):.1f} GB is free beside what is outside the gate; it needs {request['gb']:.1f}"
        return ''
    kept = sum(other['gb'] for other in ahead)
    if kept + request['gb'] > room:
        free = f'{max(room, 0.0):.1f} GB is free'
        if ahead:
            free += f', {min(kept, max(room, 0.0)):.1f} of it kept for {_names(ahead)} ahead'
        return f"{free}; it needs {request['gb']:.1f}"
    return ''


def _unsettled(ledger: dict, stepped: dict) -> str:
    """Reason a backfill that stepped aside must still wait, or '' once settled."""
    since = f"it stepped aside for {', '.join(stepped['for'])} at {_clock(_at(stepped['at']))}"
    holding_now = sorted({held_now['who'] for held_now in ledger['holds'].values()}.intersection(stepped['for']))
    if holding_now:
        return f"{since} and holds again {SETTLE_MINUTES:g} min after {', '.join(holding_now)} lets go"
    ended = {who: _at(at) for who, at in ledger['ended'].items() if who in stepped['for']}
    settled = max(ended.values(), default=None)
    if settled and settled + timedelta(minutes=SETTLE_MINUTES) > _now():
        return (f"{since} and holds again at {_clock(settled + timedelta(minutes=SETTLE_MINUTES))}, "
                f"{SETTLE_MINUTES:g} min after {', '.join(sorted(ended))} let go")
    return ''


def _fill(snap: Snapshot, ledger: dict, account: _Account | None) -> None:
    now = snap.at
    if account:
        snap.total, snap.used, snap.room = account.memory.total, account.memory.used, max(account.room, 0.0)
    groups: dict[str, list[dict]] = {}
    for held_now in sorted(ledger['holds'].values(), key=lambda entry: entry['since']):
        groups.setdefault(_group(held_now), []).append(held_now)
    for group, members in groups.items():
        first = members[0]
        gb = sum(member['gb'] for member in members)
        using = account.used.get(group, 0.0) if account else None
        since, minutes = _at(first['since']), first['minutes']
        late = minutes is not None and (now - since) > max(timedelta(minutes=OVERDUE_TIMES * minutes),
                                                            timedelta(minutes=minutes + OVERDUE_GRACE_MINUTES))
        snap.holders.append({
            'who': first['who'], 'what': ', '.join(member['what'] for member in members),
            'lane': min((member['lane'] for member in members), key=_rank), 'gb': gb, 'using': using,
            'alone': any(member['alone'] for member in members), 'via': first['via'], 'pid': first['pid'],
            'since': since, 'minutes': minutes, 'until': None if minutes is None else since + timedelta(minutes=minutes),
            'waited_minutes': (since - _at(first['asked'])).total_seconds() / 60, 'overdue': late,
            'over': using is not None and not first['alone'] and using > gb + OVER_CLAIM_GB,
        })
    for request in sorted(ledger['requests'].values(), key=lambda entry: (_rank(entry['lane']), _at(entry['first']))):
        first = _at(request['first'])
        snap.waiting.append({
            'who': request['who'], 'what': request['what'], 'lane': request['lane'], 'gb': request['gb'],
            'alone': request['alone'], 'first': first, 'times': request['times'], 'active': bool(request['active']),
            'until': _at(request['until']) if request['until'] else None, 'why': request.get('why', ''),
            'waited_minutes': (now - first).total_seconds() / 60,
        })
    if account:
        snap.outside = sorted(account.outside, key=lambda entry: -entry['gb'])
        graphics = account.memory.used - sum(account.memory.apps.values())
        if graphics >= 0.05:
            snap.outside.append({'pid': None, 'name': 'Desktop and other graphics', 'gb': graphics})
    snap.declared = sorted(({**entry, 'updated': _at(entry['updated'])} for entry in ledger['declared'].values()),
                           key=lambda entry: -entry['minutes'])
    snap.booked_minutes = sum(entry['minutes'] for entry in snap.declared)
    snap.concerns = sorted(({**entry, 'since': _at(entry['since'])} for entry in ledger['concerns'].values()),
                           key=lambda entry: entry['since'])


# Helpers


def _who() -> str:
    return _config['who'] or f'{Path(sys.argv[0]).name or "python"} (pid {os.getpid()})'


def _check_lane(lane: str) -> None:
    if lane not in LANES:
        raise ValueError(f"lane {lane!r}: one of {', '.join(LANES)}")


def _rank(lane: str) -> int:
    return LANES.index(lane)


def _stat(pid: int) -> tuple[int, int, str] | None:
    """(parent pid, start time in clock ticks after boot, name) of a running process; None if absent."""
    try:
        text = Path(f'/proc/{pid}/stat').read_text()
    except OSError:
        return None
    head, _, tail = text.rpartition(')')
    fields = tail.split()
    return int(fields[1]), int(fields[19]), head.partition('(')[2]


def _me() -> dict:
    return {'pid': os.getpid(), 'start': _stat(os.getpid())[1]}


def _alive(owner: dict) -> bool:
    """True only if the pid is still alive with the same kernel start time."""
    stat = _stat(owner['pid'])
    return stat is not None and stat[1] == owner['start']


def _smi(query: str) -> list[list[str]]:
    try:
        done = subprocess.run(['nvidia-smi', query, '--format=csv,noheader,nounits'], capture_output=True, text=True,
                              timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        raise Unreadable(f'nvidia-smi: {type(exc).__name__}: {exc}') from exc
    if done.returncode:
        raise Unreadable(f'nvidia-smi exited with {done.returncode}: {(done.stderr or done.stdout).strip()[:300]}')
    return [[value.strip() for value in line.split(',')] for line in done.stdout.splitlines() if line.strip()]


def _now() -> datetime:
    return datetime.now().astimezone()


def _iso(at: datetime) -> str:
    return at.isoformat(timespec='seconds')


def _at(text: str) -> datetime:
    return datetime.fromisoformat(text)


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return {}


def _write_json(path: Path, data: dict) -> None:
    part = path.with_name(path.name + '.part')
    part.write_text(json.dumps(data, indent=1, sort_keys=True) + '\n')
    os.replace(part, path)


def _names(entries: list[dict]) -> str:
    names = sorted({entry['who'] for entry in entries})
    return ', '.join(names[:3]) + (f' and {len(names) - 3} more' if len(names) > 3 else '')


def _needs(entry: dict) -> str:
    return f"all the GPU, at least {entry['gb']:.1f} GB" if entry['alone'] else f"{entry['gb']:.1f} GB"


def _clock(at: datetime) -> str:
    local = at.astimezone()
    return f'{local:%H:%M}' if local.date() == _now().date() else f'{local:%b %-d %H:%M}'


def duration(minutes: float | None) -> str:
    """'45 min', '2 h', '2 h 5 min'; 'until done' for an unbounded hold."""
    if minutes is None:
        return 'until done'
    minutes = round(minutes)
    if minutes < 60:
        return f'{minutes} min'
    hours, rest = divmod(minutes, 60)
    return f'{hours} h {rest} min' if rest else f'{hours} h'


# CLI (`gpu`)


def _using(pid: int) -> float:
    """GB currently used on the GPU by pid and its child processes."""
    return sum(gb for app, gb in read_memory().apps.items() if _owner(app, {pid})[0] == str(pid))


def _run(args) -> int:
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command:
        print('gpu run: give the command after --', file=sys.stderr)
        return 2
    configure(args.name, args.lane, minutes=args.minutes)
    what = args.what or Path(command[0]).name
    try:
        hold(what, args.gb, alone=args.alone, wait=None if args.wait is None else args.wait * 60,
             report=lambda why: print(f'gpu: {what} waits for the GPU: {why}', file=sys.stderr, flush=True))
    except Busy as exc:
        print(f'gpu: {exc}', file=sys.stderr)
        return 75  # EX_TEMPFAIL: try again later
    peak = 0.0
    try:
        child = subprocess.Popen(command)
    except OSError as exc:
        let_go(what)
        print(f'gpu run: {exc}', file=sys.stderr)
        return 127
    passed_on = {number: signal.signal(number, lambda received, _frame: child.send_signal(received))
                 for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    try:
        while True:
            try:
                code = child.wait(timeout=5)
                break
            except subprocess.TimeoutExpired:
                with contextlib.suppress(Unreadable):
                    peak = max(peak, _using(os.getpid()))
    finally:
        for number, handler in passed_on.items():
            signal.signal(number, handler)
        let_go(what, peak_gb=peak if peak > 0 else None)
    over = f', more than the {args.gb:g} GB it claimed' if peak > args.gb else ''
    print(f'gpu: {what} had at most {peak:.1f} GB on the GPU, read every 5 s{over}', file=sys.stderr)
    return code if code >= 0 else 128 - code


def _print_status(snap: Snapshot) -> None:
    if snap.error:
        print(f'GPU: {snap.error}')
    else:
        print(f'GPU: {snap.used:.1f} of {snap.total:.1f} GB in use; {snap.room:.1f} GB free for a new hold '
              f'({HEADROOM_GB:g} kept for the desktop)')
    print('\nHolding:' if snap.holders else '\nHolding: nobody')
    for holder in snap.holders:
        using = '' if holder['using'] is None else f", {holder['using']:.1f} on the GPU"
        print(f"  {holder['who']}: {holder['what']} \u00b7 {holder['lane']} \u00b7 {holder['gb']:.1f} GB claimed{using}"
              f" \u00b7 since {_clock(holder['since'])}, {duration(holder['minutes'])}"
              f"{' \u00b7 OVERDUE' if holder['overdue'] else ''}{' \u00b7 OVER ITS CLAIM' if holder['over'] else ''}"
              f" \u00b7 pid {holder['pid']}")
    print('\nWaiting:' if snap.waiting else '\nWaiting: nobody')
    for waiting in snap.waiting:
        state = 'in line' if waiting['active'] else f"turned away {waiting['times']}\u00d7, asks again by {_clock(waiting['until'])}"
        print(f"  {waiting['who']}: {waiting['what']} \u00b7 {waiting['lane']} \u00b7 {_needs(waiting)} \u00b7 since "
              f"{_clock(waiting['first'])}, {state}: {waiting['why']}")
    if snap.outside:
        print('\nOutside the gate:')
        for entry in snap.outside:
            print(f"  {entry['name']}{'' if entry['pid'] is None else ' (pid %d)' % entry['pid']}: {entry['gb']:.1f} GB")
    print(f'\nBooked: {duration(snap.booked_minutes)}' if snap.declared else '\nBooked: nothing')
    for entry in snap.declared:
        items = '' if entry['items'] is None else f", {entry['items']:,} items"
        print(f"  {entry['who']}: {entry['what']} \u00b7 {entry['lane']} \u00b7 {duration(entry['minutes'])}{items}"
              f" \u00b7 said {_clock(entry['updated'])}")
    for entry in snap.concerns:
        print(f"\nConcern from {entry['who']} ({_clock(entry['since'])}): {entry['text']}")
    found = alerts(snap)
    print('\nAlerts:' if found else '\nAlerts: none')
    for alert in found:
        print(f'  {alert.title}: {alert.text}')


def _fmt_seconds(seconds: float) -> str:
    secs = round(max(0.0, seconds))
    if secs < 60:
        return f'{secs}s'
    mins, rem = divmod(secs, 60)
    if mins < 60:
        return f'{mins}m {rem:02d}s' if rem else f'{mins}m'
    hours, rem_m = divmod(mins, 60)
    return f'{hours}h {rem_m:02d}m' if rem_m else f'{hours}h'


def _print_history(summary: dict) -> None:
    if summary['history_error']:
        print(f"History error: {summary['history_error']}")
    since = summary['recording_since']
    print(f"GPU usage (last {summary['days_requested']} days, {_fmt_seconds(summary['totals']['active_seconds'])} active, "
          f"{summary['totals']['runs']} runs" + (f', recording since {since[:16].replace("T", " ")}' if since else '') + ')')
    if summary['groups']:
        print('\nBy project:')
        for grp in summary['groups']:
            print(f"  {grp['name']}: {_fmt_seconds(grp['seconds'])} ({grp['runs']} runs)")
    print('\nBy day:')
    for day in summary['days']:
        if not day['recorded']:
            print(f"  {day['date']} ({day['label']}): not recorded")
            continue
        if not day['spans']:
            print(f"  {day['date']} ({day['label']}): idle")
            continue
        parts = ', '.join(f"{g['name']} {_fmt_seconds(g['seconds'])}" for g in day['by_group'])
        print(f"  {day['date']} ({day['label']}): {_fmt_seconds(day['active_seconds'])} ({day['runs']} runs) \u00b7 {parts}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog='gpu', description='The GPU gate: hold the GPU before using it. Guide: GPU.md')
    commands = parser.add_subparsers(dest='action', required=True)
    status = commands.add_parser('status', help='what the GPU holds, who waits, what is booked, the alerts')
    status.add_argument('--json', action='store_true')
    hist = commands.add_parser('history', help='who used the GPU, by project and time of day')
    hist.add_argument('--days', type=int, default=HISTORY_DAYS_DEFAULT, help='how many days back (1..90, default 7)')
    hist.add_argument('--json', action='store_true')
    run = commands.add_parser('run', help='run a command under a hold; let go when it ends',
                              description='gpu run --name WHO --gb N --minutes M [--lane L] -- COMMAND ...')
    run.add_argument('--name', required=True, help='who is asking, as shown in status and history')
    run.add_argument('--what', help='what it loads (default: the command)')
    run.add_argument('--gb', type=float, required=True, help='the most GPU memory it will use, measured')
    run.add_argument('--alone', action='store_true', help='reserve all free room, at least --gb, alone')
    run.add_argument('--lane', choices=LANES, default='backfill')
    run.add_argument('--minutes', type=float, required=True, help='how long it will hold the GPU')
    run.add_argument('--wait', type=float, help='minutes to wait in line (default: as long as it takes)')
    run.add_argument('command', nargs=argparse.REMAINDER)
    declared = commands.add_parser('declare', help='declare remaining GPU work for the booked total')
    declared.add_argument('--name', required=True)
    declared.add_argument('--what', required=True)
    declared.add_argument('--minutes', type=float)
    declared.add_argument('--items', type=int)
    declared.add_argument('--lane', choices=LANES, default='backfill')
    declared.add_argument('--done', action='store_true', help='none left: take the declaration back')
    concerned = commands.add_parser('concern', help='surface a concern about GPU work')
    concerned.add_argument('--name', required=True)
    concerned.add_argument('text', nargs='?')
    concerned.add_argument('--clear', action='store_true')
    yields = commands.add_parser('should-yield', help='exit 0 when a more urgent lane waits for room: stop between '
                                                      'items, then hold again')
    yields.add_argument('--lane', choices=LANES, default='backfill')
    yields.add_argument('--name', help='caller name matching `gpu run --name` (backfill settles before re-entering)')
    watch = commands.add_parser('watch', help='run one alert notification + outside-gate compute tracking tick')
    watch.add_argument('--json', action='store_true')
    args = parser.parse_args(argv)
    if args.action == 'status':
        snap = snapshot()
        if args.json:
            print(json.dumps({**asdict(snap), 'alerts': [asdict(alert) for alert in alerts(snap)]}, default=str,
                             indent=1))
        else:
            _print_status(snap)
        return 0
    if args.action == 'history':
        summary = usage_summary(days=args.days)
        if args.json:
            print(json.dumps(summary, indent=1))
        else:
            _print_history(summary)
        return 0
    if args.action == 'run':
        return _run(args)
    if args.action == 'declare':
        if not args.done and not args.minutes:
            parser.error('declare: give --minutes, or --done')
        declare(args.what, None if args.done else args.minutes, items=args.items, lane=args.lane, who=args.name)
        return 0
    if args.action == 'concern':
        if not args.clear and not args.text:
            parser.error('concern: give the text, or --clear')
        concern(None if args.clear else args.text, who=args.name)
        return 0
    if args.action == 'watch':
        state = notify_alerts()
        if args.json:
            print(json.dumps(state, indent=1))
        return 0
    return 0 if should_yield(args.lane, who=args.name) else 1


if __name__ == '__main__':
    sys.exit(main())
