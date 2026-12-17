"""Who spoke to an Echo, from Alexa voice ID in the voice history (opt-in).

Amazon attaches the recognised voice profile to voice history records
(``personsInfo``), often 25-50 seconds after the record itself appears. This
module turns the records of one utterance into a speaker and keeps the
utterances whose speaker is not known yet until a later read names them.

The speaker is a label for automations, not authentication. "Nobody
recognised" is reported as ``unknown`` and never as the account owner.
Amazon's raw person id never leaves this module: ``person_id`` is a hash.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass
import hashlib
from typing import Any

from .const import (
    VOICE_SPEAKER_CLUSTER_MS,
    VOICE_SPEAKER_COALESCE_MS,
    VOICE_SPEAKER_FOLLOWUP_S,
    VOICE_SPEAKER_MAX_PENDING,
    VOICE_SPEAKER_PENDING_MAX_MS,
)

NAMED = "named"
AMBIGUOUS = "ambiguous"
UNKNOWN = "unknown"
PENDING = "pending"
FINAL_STATUSES = (NAMED, AMBIGUOUS, UNKNOWN)

SOURCE_RECORD = "record"
SOURCE_CLUSTER = "cluster"

# Fields describing the speaker, in event and attribute order.
SPEAKER_FIELDS = (
    "speaker_status",
    "person_first_name",
    "person_type",
    "person_id",
    "speaker_source",
    "speaker_disputed",
    "candidates",
)

_REMEMBER_FINISHED = 200


def _short_hash(value: str) -> str:
    """Return the first 16 hex characters of the SHA-256 of a string."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def hashed_person_id(raw_person_id: Any) -> str | None:
    """Return the id exposed for an Amazon person id, or None."""
    if not isinstance(raw_person_id, str) or not raw_person_id:
        return None
    return f"alexa_{_short_hash(raw_person_id)}"


def record_ts(record: Any) -> int:
    """Return a record's creation timestamp in ms, or 0."""
    if not isinstance(record, dict):
        return 0
    try:
        return int(record.get("creationTimestamp") or 0)
    except (TypeError, ValueError):
        return 0


def utterance_key(serial: str, timestamp: int) -> str:
    """Return the id exposed for the utterance of a device at a timestamp.

    A hash of the device serial and timestamp, so it is the same for every
    read and every copy of the record, and does not expose the serial.
    """
    return _short_hash(f"{serial}#{int(timestamp)}")


def utterance_id(record: Any) -> str | None:
    """Return the id exposed for a voice record's utterance, or None."""
    if not isinstance(record, dict):
        return None
    serial, ts = record.get("deviceSerialNumber"), record_ts(record)
    if not isinstance(serial, str) or not serial or not ts:
        return None
    return utterance_key(serial, ts)


def _clean_person(info: Any) -> dict[str, str | None] | None:
    """Return a person entry with Amazon's three keys, or None if unusable."""
    if not isinstance(info, dict):
        return None
    person = {
        key: value if isinstance(value, str) and value else None
        for key, value in (
            ("personId", info.get("personId")),
            ("personFirstName", info.get("personFirstName")),
            ("personType", info.get("personType")),
        )
    }
    if not person["personId"] and not person["personFirstName"]:
        return None
    return person


def _person_key(person: dict[str, Any]) -> tuple[str, str]:
    """Return what makes a person distinct: the id, else the first name."""
    if person.get("personId"):
        return ("id", person["personId"])
    return ("name", person.get("personFirstName") or "")


def _merge_persons(sources: Iterable[Any]) -> list[dict[str, str | None]]:
    """Merge person lists into distinct persons, keeping the first order."""
    persons: list[dict[str, str | None]] = []
    seen: set[tuple[str, str]] = set()
    for source in sources:
        if not isinstance(source, list):
            continue
        for info in source:
            person = _clean_person(info)
            if person is None or _person_key(person) in seen:
                continue
            seen.add(_person_key(person))
            persons.append(person)
    return persons


def record_persons(record: Any) -> list[dict[str, str | None]]:
    """Return the distinct persons Amazon attached to a normalized record.

    Only the utterance's own items count: the customer transcript first, then
    the other items (an Echo that lost arbitration names the voice on its
    ASR item). The ``PROFILE`` item is left out: in the voice history seen so
    far it only repeated those items, and a profile is not proof of who
    spoke. A record without items (another normalization) uses its own
    ``personsInfo`` list.
    """
    if not isinstance(record, dict):
        return []
    details = record.get("conversionDetails")
    if not isinstance(details, dict):
        return _merge_persons([record.get("personsInfo")])
    items = [
        item
        for group in details.values()
        if isinstance(group, list)
        for item in group
        if isinstance(item, dict) and item.get("recordItemType") != "PROFILE"
    ]
    items.sort(key=lambda item: item.get("recordItemType") != "CUSTOMER_TRANSCRIPT")
    return _merge_persons(item.get("personsInfo") for item in items)


def _public_person(person: dict[str, Any]) -> dict[str, str | None]:
    """Return a person as exposed in Home Assistant (hashed id)."""
    return {
        "person_id": hashed_person_id(person.get("personId")),
        "person_first_name": person.get("personFirstName"),
        "person_type": person.get("personType"),
    }


def _has_transcript(record: dict[str, Any]) -> bool:
    description = record.get("description")
    summary = description.get("summary") if isinstance(description, dict) else None
    return isinstance(summary, str) and bool(summary.strip())


def _utterance_groups(records: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Group copies of one utterance (other customer ids mirror some records).

    Records are the same utterance when they share an ``utteranceId`` or a
    device serial and timestamp.
    """
    groups: list[list[dict[str, Any]]] = []
    by_utterance: dict[str, int] = {}
    by_device_ts: dict[tuple[str, int], int] = {}
    for record in records:
        raw_id = record.get("utteranceId")
        raw_id = raw_id if isinstance(raw_id, str) and raw_id else None
        serial, ts = record.get("deviceSerialNumber"), record_ts(record)
        device_ts = (serial, ts) if isinstance(serial, str) and serial and ts else None
        index = by_utterance.get(raw_id) if raw_id else None
        if index is None and device_ts:
            index = by_device_ts.get(device_ts)
        if index is None:
            index = len(groups)
            groups.append([])
        groups[index].append(record)
        if raw_id:
            by_utterance.setdefault(raw_id, index)
        if device_ts:
            by_device_ts.setdefault(device_ts, index)
    return groups


def _ordered_copies(
    group: list[dict[str, Any]], customer_id: str | None
) -> list[dict[str, Any]]:
    """Order copies: the account's own first, then with transcript, then persons."""

    def score(record: dict[str, Any]) -> tuple[bool, bool, bool]:
        return (
            bool(customer_id) and record.get("customerId") == customer_id,
            _has_transcript(record),
            bool(record_persons(record)),
        )

    return sorted(group, key=score, reverse=True)


def _group_persons(
    group: list[dict[str, Any]], customer_id: str | None
) -> list[dict[str, str | None]]:
    return _merge_persons(
        record_persons(record) for record in _ordered_copies(group, customer_id)
    )


def _speaker(
    status: str,
    person: dict[str, Any] | None = None,
    source: str | None = None,
    candidates: list[dict[str, Any]] | None = None,
    disputed: bool = False,
) -> dict[str, Any]:
    public = _public_person(person) if person and status == NAMED else {}
    return {
        "speaker_status": status,
        "person_first_name": public.get("person_first_name"),
        "person_type": public.get("person_type"),
        "person_id": public.get("person_id"),
        "speaker_source": source,
        "speaker_disputed": disputed,
        "candidates": [_public_person(item) for item in candidates or []],
    }


def resolve_voice_speaker(
    winner: dict[str, Any],
    records: list[Any] | None,
    customer_id: str | None,
    now_ms: int,
) -> dict[str, Any]:
    """Return who spoke for the utterance of ``winner``.

    ``records`` is the history page the winner came from. The winner's own
    record decides first; when it names nobody, the records of other Echos
    within the cluster window decide. A winner that names one person while
    another record names someone else is reported as ``speaker_disputed``.
    With nobody named, the utterance is ``pending`` while Amazon may still add
    the name, then ``unknown``; it is never filled in with the account owner.
    """
    if not isinstance(winner, dict):
        return _speaker(UNKNOWN)
    others = [r for r in records or [] if isinstance(r, dict) and r is not winner]
    groups = _utterance_groups([winner, *others])
    winner_ts = record_ts(winner)
    own = _group_persons(groups[0], customer_id)
    cluster = _merge_persons(
        _group_persons(group, customer_id)
        for group in groups[1:]
        if abs(record_ts(_ordered_copies(group, customer_id)[0]) - winner_ts)
        <= VOICE_SPEAKER_CLUSTER_MS
    )

    if len(own) > 1:
        return _speaker(AMBIGUOUS, source=SOURCE_RECORD, candidates=own)
    if len(own) == 1:
        named = own[0]
        rivals = [p for p in cluster if _person_key(p) != _person_key(named)]
        return _speaker(
            NAMED,
            named,
            SOURCE_RECORD,
            candidates=[named, *rivals] if rivals else [],
            disputed=bool(rivals),
        )
    if len(cluster) == 1:
        return _speaker(NAMED, cluster[0], SOURCE_CLUSTER)
    if len(cluster) > 1:
        return _speaker(AMBIGUOUS, source=SOURCE_CLUSTER, candidates=cluster)
    if (
        winner.get("utteranceType") != "DEVICE_ARBITRATION"
        and now_ms - winner_ts < VOICE_SPEAKER_PENDING_MAX_MS
    ):
        return _speaker(PENDING)
    return _speaker(UNKNOWN)


def find_record(
    records: list[Any] | None, serial: str, timestamp: int
) -> dict[str, Any] | None:
    """Return the record of a device at a timestamp from a history page."""
    for record in records or []:
        if (
            isinstance(record, dict)
            and record.get("deviceSerialNumber") == serial
            and record_ts(record) == timestamp
        ):
            return record
    return None


def attribute_fields(speaker: dict[str, Any] | None) -> dict[str, Any]:
    """Return the speaker fields kept with last_called for entity attributes."""
    speaker = speaker or {}
    return {
        "speaker_status": speaker.get("speaker_status"),
        "person_first_name": speaker.get("person_first_name"),
        "person_type": speaker.get("person_type"),
        "person_id": speaker.get("person_id"),
    }


def describe_speaker(speaker: dict[str, Any] | None) -> str:
    """Describe a speaker for debug logs without the name."""
    speaker = speaker or {}
    person_id = speaker.get("person_id") or ""
    return (
        f"{speaker.get('speaker_status')}:{speaker.get('person_type') or '-'}"
        f":****{person_id[-4:]}"
    )


@dataclass
class _Utterance:
    """An utterance whose speaker is not final yet."""

    utterance_id: str
    serial: str
    timestamp: int
    summary: str | None
    entity_id: str | None
    next_check: int = 0  # index into VOICE_SPEAKER_FOLLOWUP_S


class VoiceSpeakerTracker:
    """Track utterances until their speaker is final, per account.

    Every history read is offered to :meth:`refresh`, so a read made for a
    later utterance names earlier ones for free. :meth:`next_due_ms` tells the
    follow-up worker when the next read is due, and :meth:`advance` gives up
    on utterances whose last scheduled read has passed. Each utterance yields
    exactly one final speaker event.
    """

    def __init__(self, max_pending: int = VOICE_SPEAKER_MAX_PENDING) -> None:
        """Initialize an empty tracker."""
        self._max_pending = max_pending
        self._pending: OrderedDict[str, _Utterance] = OrderedDict()
        # Final speaker of finished utterances, by utterance id.
        self._finished: OrderedDict[str, dict[str, Any]] = OrderedDict()

    @property
    def pending_count(self) -> int:
        """Return the number of utterances waiting for a name."""
        return len(self._pending)

    def oldest_pending_ms(self) -> int | None:
        """Return the timestamp of the oldest waiting utterance."""
        return min((u.timestamp for u in self._pending.values()), default=None)

    def newest_pending_ms(self) -> int | None:
        """Return the timestamp of the newest waiting utterance."""
        return max((u.timestamp for u in self._pending.values()), default=None)

    def pending_keys(self) -> set[tuple[str, int]]:
        """Return the device serial and timestamp of each waiting utterance."""
        return {(u.serial, u.timestamp) for u in self._pending.values()}

    def next_due_ms(self) -> int | None:
        """Return when the next follow-up read is due (epoch ms).

        Checks due within VOICE_SPEAKER_COALESCE_MS of the first one share its
        read, which waits for the last of them.
        """
        dues = [
            int(u.timestamp + VOICE_SPEAKER_FOLLOWUP_S[u.next_check] * 1000)
            for u in self._pending.values()
        ]
        if not dues:
            return None
        first = min(dues)
        return max(due for due in dues if due <= first + VOICE_SPEAKER_COALESCE_MS)

    def final_speaker(self, serial: str, timestamp: int) -> dict[str, Any] | None:
        """Return the final speaker of a finished utterance, or None."""
        return self._finished.get(utterance_key(serial, timestamp))

    def track(
        self,
        voice_record: dict[str, Any],
        entity_id: str | None,
        records: list[Any] | None,
        customer_id: str | None,
        now_ms: int,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Resolve a new utterance.

        Return the fields for ``alexa_media_voice_command`` and the final
        speaker events this produced.
        """
        serial, timestamp = voice_record["serial"], int(voice_record["timestamp"])
        winner = find_record(records, serial, timestamp)
        uid = utterance_key(serial, timestamp)
        speaker = (
            resolve_voice_speaker(winner, records, customer_id, now_ms)
            if winner is not None
            else _speaker(UNKNOWN)
        )
        if uid in self._finished:
            # Seen and final already: repeat its final speaker, fire nothing.
            return {"utterance_id": uid, **self._finished[uid]}, []
        fields = {"utterance_id": uid, **speaker}
        if uid in self._pending:
            return fields, []
        utterance = _Utterance(
            uid, serial, timestamp, voice_record.get("summary"), entity_id
        )
        if speaker["speaker_status"] != PENDING:
            return fields, [self._finish(utterance, speaker, now_ms)]
        self._pending[uid] = utterance
        events = []
        while len(self._pending) > self._max_pending:
            _, oldest = self._pending.popitem(last=False)
            events.append(self._finish(oldest, _speaker(UNKNOWN), now_ms))
        return fields, events

    def refresh(
        self, records: list[Any] | None, customer_id: str | None, now_ms: int
    ) -> list[dict[str, Any]]:
        """Resolve waiting utterances again from a new history page."""
        events = []
        for uid, utterance in list(self._pending.items()):
            winner = find_record(records, utterance.serial, utterance.timestamp)
            if winner is None:
                continue
            speaker = resolve_voice_speaker(winner, records, customer_id, now_ms)
            if speaker["speaker_status"] == PENDING:
                continue
            del self._pending[uid]
            events.append(self._finish(utterance, speaker, now_ms))
        return events

    def advance(self, now_ms: int) -> list[dict[str, Any]]:
        """Mark due reads as done; give up on utterances with none left."""
        events = []
        for uid, utterance in list(self._pending.items()):
            while (
                utterance.next_check < len(VOICE_SPEAKER_FOLLOWUP_S)
                and utterance.timestamp
                + VOICE_SPEAKER_FOLLOWUP_S[utterance.next_check] * 1000
                <= now_ms
            ):
                utterance.next_check += 1
            if utterance.next_check >= len(VOICE_SPEAKER_FOLLOWUP_S):
                del self._pending[uid]
                events.append(self._finish(utterance, _speaker(UNKNOWN), now_ms))
        return events

    def _finish(
        self, utterance: _Utterance, speaker: dict[str, Any], now_ms: int
    ) -> dict[str, Any]:
        """Remember a final utterance and return its speaker event data."""
        self._finished[utterance.utterance_id] = {
            key: speaker[key] for key in SPEAKER_FIELDS
        }
        while len(self._finished) > _REMEMBER_FINISHED:
            self._finished.popitem(last=False)
        named = speaker["speaker_status"] == NAMED
        return {
            "utterance_id": utterance.utterance_id,
            "entity_id": utterance.entity_id,
            "serial": utterance.serial,
            "timestamp": utterance.timestamp,
            **{key: speaker[key] for key in SPEAKER_FIELDS},
            "named_after_s": (
                round(max(0, now_ms - utterance.timestamp) / 1000, 1) if named else None
            ),
            "summary": utterance.summary,
        }
