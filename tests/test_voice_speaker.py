"""Tests for who spoke (Alexa voice ID), the opt-in voice_speaker option."""

import asyncio
import json
import logging
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from homeassistant.components.diagnostics import async_redact_data
import pytest
from runtime_test_helpers import install_account, remove_account

import custom_components.alexa_media as alexa_media
from custom_components.alexa_media import voice_speaker as vs
from custom_components.alexa_media.const import (
    CONF_VOICE_SPEAKER,
    EVENT_VOICE_SPEAKER,
    LAST_CALLED_STALE_FUDGE_MS,
    TO_REDACT,
    VOICE_SPEAKER_MAX_PENDING,
)
from custom_components.alexa_media.media_player import AlexaClient

CUSTOMER = "CUSTOMER"
EMAIL = "user@example.com"
NOW = 1_780_000_000_000
ALEX = {
    "personId": "amzn1.actor.person.oid.EXAMPLE1",
    "personFirstName": "Alex",
    "personType": "ADULT",
}
SAM = {
    "personId": "amzn1.actor.person.oid.EXAMPLE2",
    "personFirstName": "Sam",
    "personType": "CHILD",
}
ROBIN = {
    "personId": "amzn1.actor.person.oid.EXAMPLE3",
    "personFirstName": "Robin",
    "personType": "CHILD",
}


def rec(
    serial="KITCHEN",
    ts=NOW,
    persons=None,
    *,
    summary="what time is it",
    kind="GENERAL",
    customer=CUSTOMER,
    utterance=None,
):
    """Return a normalized history record as AlexaPy with personsInfo returns."""
    record = {
        "recordKey": f"{customer}#{ts}#DOT#{serial}",
        "customerId": customer,
        "deviceSerialNumber": serial,
        "creationTimestamp": ts,
        "description": {"summary": summary},
        "alexaResponse": "It is noon",
        "utteranceType": kind,
        "personsInfo": list(persons or []),
    }
    if utterance:
        record["utteranceId"] = utterance
    return record


def stock(record, item="CUSTOMER_TRANSCRIPT", profile=None):
    """Return the record as AlexaPy 1.40.2 normalizes it (persons in items).

    Amazon adds a PROFILE item, with the same persons, to recognised records.
    """
    record = dict(record)
    persons = record.pop("personsInfo")
    profile = persons if profile is None else profile
    record["conversionDetails"] = {
        item: [{"recordItemType": item, "personsInfo": persons}],
    }
    if profile:
        record["conversionDetails"]["PROFILE"] = [
            {"recordItemType": "PROFILE", "personsInfo": profile}
        ]
    return record


def public(person):
    return {
        "person_id": vs.hashed_person_id(person["personId"]),
        "person_first_name": person["personFirstName"],
        "person_type": person["personType"],
    }


def resolve(winner, *others, now=NOW + 5_000, customer=CUSTOMER):
    return vs.resolve_voice_speaker(winner, [winner, *others], customer, now)


# ---------------------------------------------------------------- resolution


def test_winner_names_the_speaker():
    speaker = resolve(rec(persons=[SAM]))
    assert speaker == {
        "speaker_status": "named",
        **public(SAM),
        "speaker_source": "record",
        "speaker_disputed": False,
        "candidates": [],
    }


def test_name_only_on_another_echo_in_the_cluster():
    """The winner is empty; an arbitration record of another Echo names Alex."""
    speaker = resolve(
        rec(),
        rec("DEN", NOW + 30, [ALEX], kind="DEVICE_ARBITRATION"),
        rec("HALL", NOW + 40, [ALEX], kind="DEVICE_ARBITRATION"),
        rec("STUDIO", NOW - 20, kind="DEVICE_ARBITRATION"),
    )
    assert speaker["speaker_status"] == "named"
    assert speaker["person_first_name"] == "Alex"
    assert speaker["speaker_source"] == "cluster"
    assert speaker["speaker_disputed"] is False


def test_winner_wins_a_conflict_but_it_is_disputed():
    speaker = resolve(
        rec(persons=[SAM]), rec("BEDROOM", NOW + 10, [ROBIN], kind="DEVICE_ARBITRATION")
    )
    assert speaker["speaker_status"] == "named"
    assert speaker["person_first_name"] == "Sam"
    assert speaker["speaker_disputed"] is True
    assert speaker["candidates"] == [public(SAM), public(ROBIN)]


def test_two_persons_only_on_other_echos_are_ambiguous():
    speaker = resolve(
        rec(),
        rec("DEN", NOW + 10, [SAM], kind="DEVICE_ARBITRATION"),
        rec("HALL", NOW + 20, [ROBIN], kind="DEVICE_ARBITRATION"),
    )
    assert speaker["speaker_status"] == "ambiguous"
    assert speaker["person_first_name"] is None
    assert speaker["person_id"] is None
    assert speaker["candidates"] == [public(SAM), public(ROBIN)]


def test_two_persons_on_the_winner_are_ambiguous():
    speaker = resolve(rec(persons=[SAM, ROBIN]))
    assert speaker["speaker_status"] == "ambiguous"
    assert speaker["speaker_source"] == "record"
    assert speaker["candidates"] == [public(SAM), public(ROBIN)]


def test_nobody_yet_is_pending_then_unknown():
    assert resolve(rec(), now=NOW + 10_000)["speaker_status"] == "pending"
    unknown = resolve(rec(), now=NOW + 120_000)
    assert unknown["speaker_status"] == "unknown"
    assert unknown["person_first_name"] is None
    assert unknown["person_type"] is None
    assert unknown["speaker_source"] is None


def test_arbitration_winner_is_never_pending():
    speaker = resolve(rec(kind="DEVICE_ARBITRATION"))
    assert speaker["speaker_status"] == "unknown"


@pytest.mark.parametrize(("offset", "named"), [(2000, True), (2001, False)])
def test_cluster_window_is_two_seconds(offset, named):
    speaker = resolve(rec(), rec("DEN", NOW + offset, [ALEX]))
    assert (speaker["speaker_status"] == "named") is named


def test_mirror_copies_count_once():
    """Copies under other customer ids with the same utterance are one record."""
    speaker = resolve(
        rec(persons=[SAM], utterance="U1"),
        rec(customer="KIDS_A", summary="", utterance="U1"),
        rec(customer="KIDS_B", summary="", utterance="U1"),
    )
    assert speaker["speaker_status"] == "named"
    assert speaker["speaker_disputed"] is False


def test_copies_with_one_utterance_id_are_one_record():
    """A copy under another serial and time is the winner's when ids match."""
    speaker = resolve(
        rec(utterance="U1"),
        rec("MIRROR", NOW + 5, [SAM], customer="KIDS_A", summary="", utterance="U1"),
    )
    assert speaker["speaker_status"] == "named"
    assert speaker["speaker_source"] == "record"


def test_stock_copies_without_utterance_id_group_by_serial_and_time():
    """AlexaPy 1.40.2 records carry no utteranceId: serial and time decide."""
    speaker = resolve(
        stock(rec()),
        stock(rec(customer="KIDS_A", summary="", persons=[SAM])),
    )
    assert speaker["speaker_status"] == "named"
    assert speaker["speaker_source"] == "record"


def test_the_account_copy_comes_first():
    speaker = resolve(
        rec(summary="", persons=[ROBIN], utterance="U1"),
        rec(customer="KIDS_A", persons=[SAM], utterance="U1"),
    )
    assert speaker["speaker_status"] == "ambiguous"
    assert speaker["candidates"] == [public(ROBIN), public(SAM)]


def test_mirror_without_account_copy_prefers_the_transcript_copy():
    speaker = resolve(
        rec(customer="KIDS_A", summary="", persons=[ROBIN], utterance="U1"),
        rec(customer="KIDS_B", persons=[SAM], utterance="U1"),
        customer=None,
    )
    # Both copies are the same utterance: the transcript copy comes first.
    assert speaker["speaker_status"] == "ambiguous"
    assert speaker["candidates"][0] == public(SAM)


def test_unknown_never_names_the_account_owner():
    """No fallback to the Amazon account, whatever the records hold."""
    winner = rec()
    winner["customerName"] = "Alex"
    speaker = resolve(winner, now=NOW + 200_000)
    assert speaker["speaker_status"] == "unknown"
    assert "Alex" not in json.dumps(speaker)


def test_malformed_input_does_not_raise():
    assert vs.resolve_voice_speaker(None, None, None, NOW)["speaker_status"] == (
        "unknown"
    )
    odd = rec()
    odd["personsInfo"] = "Alex"
    odd["creationTimestamp"] = "soon"
    assert vs.resolve_voice_speaker(odd, ["x", None, 3], CUSTOMER, NOW)[
        "speaker_status"
    ] in ("pending", "unknown")


# -------------------------------------------------------- ids and AlexaPy


def test_person_id_is_a_stable_hash_and_the_raw_id_never_leaves():
    first = resolve(rec(persons=[ALEX]))
    second = resolve(rec("DEN", NOW + 60_000, [ALEX]), now=NOW + 61_000)
    assert first["person_id"] == second["person_id"]
    assert first["person_id"].startswith("alexa_")
    assert len(first["person_id"]) == len("alexa_") + 16
    assert ALEX["personId"] not in json.dumps(first)
    assert vs.hashed_person_id(None) is None


def test_utterance_id_is_stable_and_hides_the_serial():
    record = rec()
    uid = vs.utterance_id(record)
    assert len(uid) == 16
    assert CUSTOMER not in uid and "KITCHEN" not in uid
    # The same utterance read again, or a copy under another customer id.
    assert uid == vs.utterance_id(rec(customer="KIDS_A", summary=""))
    assert uid == vs.utterance_key("KITCHEN", NOW)
    assert uid != vs.utterance_id(rec(ts=NOW + 1))
    assert vs.utterance_id({"creationTimestamp": NOW}) is None


def test_stock_alexapy_records_resolve_from_conversion_details():
    """AlexaPy 1.40.2 keeps persons only in conversionDetails."""
    speaker = resolve(stock(rec(persons=[SAM])))
    assert speaker["speaker_status"] == "named"
    assert speaker["person_first_name"] == "Sam"


def test_stock_arbitration_record_names_the_voice_on_its_asr_item():
    """An Echo that lost arbitration has no transcript item, only an ASR one."""
    speaker = resolve(
        stock(rec()),
        stock(
            rec("DEN", NOW + 30, [ALEX], summary="", kind="DEVICE_ARBITRATION"),
            item="ASR_REPLACEMENT_TEXT",
        ),
    )
    assert speaker["speaker_status"] == "named"
    assert speaker["person_first_name"] == "Alex"
    assert speaker["speaker_source"] == "cluster"


@pytest.mark.parametrize("merged", [False, True])
def test_a_person_only_on_the_profile_item_names_nobody(merged):
    """The PROFILE item alone is no proof of who spoke: unknown, not Alex.

    ``merged`` is a record from an AlexaPy that also merges every item,
    PROFILE included, into the record's own personsInfo.
    """
    winner = stock(rec(), profile=[ALEX])
    if merged:
        winner["personsInfo"] = [ALEX]
    assert resolve(winner)["speaker_status"] == "pending"
    speaker = resolve(winner, now=NOW + 200_000)
    assert speaker["speaker_status"] == "unknown"
    assert "Alex" not in json.dumps(speaker)


def test_describe_speaker_has_no_name():
    text = vs.describe_speaker(resolve(rec(persons=[SAM])))
    assert "Sam" not in text and text.startswith("named:CHILD:****")


# ---------------------------------------------------------------- tracker


def voice(serial="KITCHEN", ts=NOW, summary="what time is it"):
    return {"serial": serial, "timestamp": ts, "summary": summary, "response": None}


def test_named_at_first_sight_finishes_at_once():
    tracker = vs.VoiceSpeakerTracker()
    page = [rec(persons=[SAM])]
    fields, events = tracker.track(voice(), "media_player.kitchen", page, CUSTOMER, NOW)
    assert fields["speaker_status"] == "named"
    assert fields["utterance_id"] == vs.utterance_id(page[0])
    assert len(events) == 1
    assert events[0]["entity_id"] == "media_player.kitchen"
    assert events[0]["named_after_s"] == 0.0
    assert events[0]["summary"] == "what time is it"
    assert tracker.pending_count == 0


def test_pending_utterance_named_by_a_later_read_fires_once():
    tracker = vs.VoiceSpeakerTracker()
    fields, events = tracker.track(voice(), None, [rec()], CUSTOMER, NOW + 5_000)
    assert fields["speaker_status"] == "pending"
    assert events == []
    assert tracker.next_due_ms() == NOW + 30_000

    assert tracker.refresh([rec()], CUSTOMER, NOW + 20_000) == []
    events = tracker.refresh([rec(persons=[SAM])], CUSTOMER, NOW + 31_000)
    assert [e["person_first_name"] for e in events] == ["Sam"]
    assert events[0]["named_after_s"] == 31.0
    assert events[0]["speaker_status"] == "named"
    # Finished: a later page or a repeat of the same record adds nothing.
    assert tracker.refresh([rec(persons=[ROBIN])], CUSTOMER, NOW + 50_000) == []
    assert tracker.track(voice(), None, [rec()], CUSTOMER, NOW + 50_000)[1] == []
    assert tracker.advance(NOW + 200_000) == []


def test_reads_that_never_happen_still_give_up_as_unknown():
    """A rate-limited follow-up skips reads but still ends at +110 s."""
    tracker = vs.VoiceSpeakerTracker()
    tracker.track(voice(), None, [rec()], CUSTOMER, NOW + 5_000)
    due = []
    for now in (NOW + 30_000, NOW + 50_000, NOW + 75_000):
        assert tracker.advance(now) == []
        due.append(tracker.next_due_ms())
    assert due == [NOW + 50_000, NOW + 75_000, NOW + 110_000]
    events = tracker.advance(NOW + 110_000)
    assert [e["speaker_status"] for e in events] == ["unknown"]
    assert events[0]["person_first_name"] is None
    assert events[0]["named_after_s"] is None
    assert tracker.pending_count == 0
    # A name Amazon adds afterwards is ignored.
    assert tracker.refresh([rec(persons=[SAM])], CUSTOMER, NOW + 130_000) == []


def test_two_pending_utterances_share_one_read():
    tracker = vs.VoiceSpeakerTracker()
    tracker.track(voice(), None, [rec()], CUSTOMER, NOW + 1_000)
    tracker.track(
        voice("DEN", NOW + 8_000),
        None,
        [rec("DEN", NOW + 8_000)],
        CUSTOMER,
        NOW + 9_000,
    )
    assert tracker.oldest_pending_ms() == NOW
    page = [rec(persons=[SAM]), rec("DEN", NOW + 8_000, [ROBIN])]
    events = tracker.refresh(page, CUSTOMER, NOW + 40_000)
    assert sorted(e["person_first_name"] for e in events) == ["Robin", "Sam"]


def test_pending_set_is_bounded():
    tracker = vs.VoiceSpeakerTracker()
    events = []
    for index in range(VOICE_SPEAKER_MAX_PENDING + 1):
        ts = NOW + index * 3_000
        events += tracker.track(voice(ts=ts), None, [rec(ts=ts)], CUSTOMER, ts + 1_000)[
            1
        ]
    assert tracker.pending_count == VOICE_SPEAKER_MAX_PENDING
    assert [(e["timestamp"], e["speaker_status"]) for e in events] == [(NOW, "unknown")]


# ----------------------------------------------------- integration helpers


def test_option_off_has_no_tracker():
    account = {"options": {}}
    assert alexa_media._voice_speaker_tracker(account) is None
    assert "voice_speaker_tracker" not in account
    account["options"][CONF_VOICE_SPEAKER] = True
    tracker = alexa_media._voice_speaker_tracker(account)
    assert isinstance(tracker, vs.VoiceSpeakerTracker)
    assert alexa_media._voice_speaker_tracker(account) is tracker


def test_speaker_event_updates_last_called_in_place():
    hass = MagicMock()
    account = {
        "last_called": {"serialNumber": "KITCHEN", "timestamp": NOW, "summary": "x"}
    }
    tracker = vs.VoiceSpeakerTracker()
    tracker.track(voice(), None, [rec()], CUSTOMER, NOW + 5_000)
    events = tracker.refresh([rec(persons=[SAM])], CUSTOMER, NOW + 31_000)
    other = {**events[0], "serial": "DEN"}
    with patch.object(alexa_media, "async_dispatcher_send") as dispatch:
        alexa_media._fire_voice_speaker_events(hass, EMAIL, account, [*events, other])
    assert [c.args[0] for c in hass.bus.async_fire.call_args_list] == [
        EVENT_VOICE_SPEAKER,
        EVENT_VOICE_SPEAKER,
    ]
    assert account["last_called"]["timestamp"] == NOW
    assert account["last_called"]["speaker"]["person_first_name"] == "Sam"
    # Every Echo is told; each takes only its own utterance.
    assert [
        c.args[2]["voice_speaker_change"]["serialNumber"]
        for c in dispatch.call_args_list
    ] == ["KITCHEN", "DEN"]
    change = dispatch.call_args_list[0].args[2]["voice_speaker_change"]
    assert change["serialNumber"] == "KITCHEN"
    assert change["timestamp"] == NOW
    assert change["speaker"]["speaker_status"] == "named"


def test_raw_persons_are_not_stored_with_last_called():
    hass = MagicMock()
    account = install_account(hass, EMAIL, {})
    with patch.object(alexa_media, "async_dispatcher_send"):
        alexa_media._store_and_dispatch_last_called(
            hass,
            EMAIL,
            {
                "serialNumber": "KITCHEN",
                "timestamp": NOW,
                "summary": "what time is it",
                "personsInfo": [SAM],
            },
            account=account,
        )
    assert "personsInfo" not in account["last_called"]


# ---------------------------------------------------------------- entity


def _client(options):
    hass = MagicMock()
    install_account(hass, EMAIL, {"options": options})
    login = MagicMock()
    login.email = EMAIL
    login.url = "amazon.com"
    client = AlexaClient(None, login)
    client.hass = hass
    client._device_serial_number = "KITCHEN"
    client._last_called_timestamp = NOW
    client.schedule_update_ha_state = MagicMock()
    return client


SPEAKER = {
    "speaker_status": "named",
    "person_first_name": "Sam",
    "person_type": "CHILD",
    "person_id": "alexa_0123456789abcdef",
}


def test_attributes_absent_while_option_off():
    attributes = _client({}).extra_state_attributes
    assert not [key for key in attributes if key.startswith("last_called_person")]
    assert "last_called_speaker_status" not in attributes


async def test_late_speaker_updates_attributes_of_the_same_utterance():
    client = _client({CONF_VOICE_SPEAKER: True})
    assert client.extra_state_attributes["last_called_person"] is None
    change = {"serialNumber": "KITCHEN", "timestamp": NOW, "speaker": SPEAKER}
    await client._handle_event({"voice_speaker_change": {**change, "timestamp": 1}})
    assert client.extra_state_attributes["last_called_person"] is None
    await client._handle_event({"voice_speaker_change": change})
    attributes = client.extra_state_attributes
    assert attributes["last_called_person"] == "Sam"
    assert attributes["last_called_person_type"] == "CHILD"
    assert attributes["last_called_person_id"] == "alexa_0123456789abcdef"
    assert attributes["last_called_speaker_status"] == "named"
    assert attributes["last_called_timestamp"] == NOW


# ---------------------------------------------------------------- worker


@pytest.fixture
async def speaker_probe(hass):
    """Run the real probe and follow-up workers with a fast schedule."""
    from homeassistant.const import CONF_EMAIL

    login = MagicMock()
    login.email = EMAIL
    login.close_requested = False
    login.session.closed = False
    login.status = {"login_successful": True}
    login.customer_id = CUSTOMER
    account = install_account(
        hass,
        EMAIL,
        {
            "entities": {"media_player": {"KITCHEN": MagicMock(entity_id="m.k")}},
            "devices": {"media_player": {}},
            "http2": None,
        },
    )
    entry = MagicMock()
    entry.data = {CONF_EMAIL: EMAIL}
    entry.options = {}
    history = MagicMock()

    class _Stop(BaseException):
        pass

    async def fake_history(*args, **kwargs):
        return history(*args, **kwargs)

    with (
        patch.object(alexa_media, "_register_account_device"),
        patch.object(alexa_media, "get_metrics", return_value=None),
        patch.object(alexa_media, "publish_authentication"),
        patch.object(alexa_media, "HTTP2EchoClient", side_effect=RuntimeError),
        patch.object(alexa_media, "AlexaMediaCoordinator", side_effect=_Stop),
        patch.object(alexa_media, "LAST_CALLED_DEBOUNCE_S", 0.0),
        patch.object(alexa_media, "LAST_CALLED_RETRY_DELAY_S", 0.0),
        patch.object(alexa_media, "LAST_CALLED_SUCCESS_PACE_S", 0.0),
        patch.object(vs, "VOICE_SPEAKER_FOLLOWUP_S", (0.3, 0.6)),
        patch.object(
            alexa_media.AlexaAPI, "get_customer_history_records", fake_history
        ),
        patch.object(alexa_media, "_store_and_dispatch_last_called") as stored,
    ):
        with pytest.raises(_Stop):
            await alexa_media.setup_alexa(hass, entry, login)
        account["options"] = {CONF_VOICE_SPEAKER: True}
        events = {"alexa_media_voice_command": [], EVENT_VOICE_SPEAKER: []}
        for name, seen in events.items():
            hass.bus.async_listen(
                name, lambda event, seen=seen: seen.append(event.data)
            )
        try:
            yield account, history, stored, events
        finally:
            for key in ("last_called_probe_task", "voice_speaker_task"):
                task = account.get(key)
                if task and not task.done():
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task


async def _until(condition, timeout=5.0):
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0.02)


def _push(account, ts):
    alexa_media._queue_last_called_activity(
        account,
        device_serial="KITCHEN",
        customer_id=CUSTOMER,
        activity_ts=ts,
        command="PUSH_VOLUME_CHANGE",
    )
    account["last_called_probe_trigger"]("PUSH_VOLUME_CHANGE", ts)


async def test_worker_reports_the_speaker_once_amazon_names_it(speaker_probe):
    account, history, stored, events = speaker_probe
    ts = int(time.time() * 1000)
    history.side_effect = [[rec(ts=ts)], [rec(ts=ts, persons=[SAM])]]
    _push(account, ts)

    await _until(lambda: events[EVENT_VOICE_SPEAKER])
    command = events["alexa_media_voice_command"]
    assert len(command) == 1
    assert command[0]["speaker_status"] == "pending"
    assert command[0]["entity_id"] == "m.k"
    payload = stored.call_args.args[2]
    assert payload["speaker"]["speaker_status"] == "pending"

    speaker = events[EVENT_VOICE_SPEAKER]
    assert len(speaker) == 1
    assert speaker[0]["person_first_name"] == "Sam"
    assert speaker[0]["utterance_id"] == command[0]["utterance_id"]
    assert history.call_count == 2
    await asyncio.sleep(0.8)
    assert history.call_count == 2
    assert len(events[EVENT_VOICE_SPEAKER]) == 1


async def test_worker_gives_up_when_follow_up_reads_fail(speaker_probe):
    account, history, _stored, events = speaker_probe
    ts = int(time.time() * 1000)
    history.side_effect = [
        [rec(ts=ts)],
        alexa_media.AlexapyTooManyRequestsError("slow down"),
    ]
    _push(account, ts)

    await _until(lambda: events[EVENT_VOICE_SPEAKER])
    assert events[EVENT_VOICE_SPEAKER][0]["speaker_status"] == "unknown"
    assert events[EVENT_VOICE_SPEAKER][0]["person_first_name"] is None
    # The 429 starts the shared cooldown, so the second check makes no read.
    assert history.call_count == 2


async def test_option_off_adds_nothing(speaker_probe):
    account, history, stored, events = speaker_probe
    account["options"] = {}
    ts = int(time.time() * 1000)
    history.side_effect = [[rec(ts=ts, persons=[SAM])]]
    _push(account, ts)

    await _until(lambda: events["alexa_media_voice_command"])
    await asyncio.sleep(0.8)
    assert set(events["alexa_media_voice_command"][0]) == {
        "serial",
        "timestamp",
        "summary",
        "response",
        "entity_id",
    }
    assert "speaker" not in stored.call_args.args[2]
    assert events[EVENT_VOICE_SPEAKER] == []
    assert history.call_count == 1
    assert account.get("voice_speaker_task") is None


# ------------------------------------------------- review: same utterance again


def _poll(**extra):
    """Return last_called as get_last_device_serial reports it (no speaker)."""
    return {
        "serialNumber": "KITCHEN",
        "timestamp": NOW,
        "summary": "what time is it",
        "response": "",
        **extra,
    }


def _store_all(account, payloads):
    hass = MagicMock()
    sent = []
    with patch.object(
        alexa_media,
        "async_dispatcher_send",
        side_effect=lambda _hass, _signal, data: sent.append(data),
    ):
        for payload in payloads:
            alexa_media._store_and_dispatch_last_called(
                hass, EMAIL, payload, account=account
            )
    return sent


def test_poll_refresh_of_the_same_utterance_keeps_the_speaker():
    """A poll read has no speaker; it is no new utterance and keeps the name."""
    account = install_account(
        MagicMock(), EMAIL, {"options": {CONF_VOICE_SPEAKER: True}}
    )
    sent = _store_all(account, [_poll(speaker=SPEAKER), _poll(), _poll()])
    assert len(sent) == 1
    assert account["last_called"]["speaker"] == SPEAKER


def test_a_new_utterance_from_a_poll_has_no_old_speaker():
    account = install_account(
        MagicMock(), EMAIL, {"options": {CONF_VOICE_SPEAKER: True}}
    )
    sent = _store_all(account, [_poll(speaker=SPEAKER), _poll(timestamp=NOW + 1)])
    assert len(sent) == 2
    assert "speaker" not in sent[1]["last_called_change"]
    assert "speaker" not in account["last_called"]


def test_a_final_speaker_is_not_turned_back_into_pending():
    """The probe re-reading an emitted utterance cannot undo its final status."""
    account = install_account(
        MagicMock(), EMAIL, {"options": {CONF_VOICE_SPEAKER: True}}
    )
    unknown = {**SPEAKER, "speaker_status": "unknown", "person_first_name": None}
    pending = {**unknown, "speaker_status": "pending"}
    sent = _store_all(account, [_poll(speaker=unknown), _poll(speaker=pending)])
    assert len(sent) == 1
    assert account["last_called"]["speaker"]["speaker_status"] == "unknown"


def test_a_pending_speaker_may_become_final_without_a_new_dispatch():
    account = install_account(
        MagicMock(), EMAIL, {"options": {CONF_VOICE_SPEAKER: True}}
    )
    pending = {"speaker_status": "pending"}
    sent = _store_all(account, [_poll(speaker=pending), _poll(speaker=SPEAKER)])
    assert len(sent) == 1
    assert account["last_called"]["speaker"] == SPEAKER


def test_option_off_last_called_is_unchanged():
    account = install_account(MagicMock(), EMAIL, {})
    sent = _store_all(
        account, [_poll(), _poll(), _poll(summary="stop"), _poll(timestamp=NOW + 1)]
    )
    assert [item["last_called_change"] for item in sent] == [
        _poll(),
        _poll(summary="stop"),
        _poll(timestamp=NOW + 1),
    ]
    assert "speaker" not in account["last_called"]


def test_tracker_remembers_the_final_speaker():
    tracker = vs.VoiceSpeakerTracker()
    tracker.track(voice(), None, [rec()], CUSTOMER, NOW + 5_000)
    assert tracker.final_speaker("KITCHEN", NOW) is None
    assert tracker.advance(NOW + 110_000)[0]["speaker_status"] == "unknown"
    assert tracker.final_speaker("KITCHEN", NOW)["speaker_status"] == "unknown"
    # Seen again while Amazon could still name it: the final status stays.
    fields, events = tracker.track(voice(), None, [rec()], CUSTOMER, NOW + 115_000)
    assert fields["speaker_status"] == "unknown"
    assert fields["utterance_id"] == vs.utterance_key("KITCHEN", NOW)
    assert events == []


def test_speaker_event_is_only_for_the_same_utterance():
    """A speaker for an older utterance of the same Echo leaves last_called."""
    hass = MagicMock()
    last_called = {"serialNumber": "KITCHEN", "timestamp": NOW + 9_000}
    account = {"last_called": dict(last_called)}
    tracker = vs.VoiceSpeakerTracker()
    tracker.track(voice(), None, [rec()], CUSTOMER, NOW + 5_000)
    events = tracker.refresh([rec(persons=[SAM])], CUSTOMER, NOW + 31_000)
    with patch.object(alexa_media, "async_dispatcher_send") as dispatch:
        alexa_media._fire_voice_speaker_events(hass, EMAIL, account, events)
    hass.bus.async_fire.assert_called_once()
    # The Echo is told and checks the timestamp itself; last_called is left alone.
    dispatch.assert_called_once()
    assert account["last_called"] == last_called


def test_diagnostics_redact_the_speaker_keys():
    keys = (
        "personId",
        "personFirstName",
        "personsInfo",
        "person_first_name",
        "person_id",
        "candidates",
        "last_called_person",
        "last_called_person_id",
        "voice_speaker_tracker",
    )
    data = {"account": {key: "Sam" for key in keys}}
    redacted = async_redact_data(data, TO_REDACT)
    assert "Sam" not in json.dumps(redacted)


# ------------------------------------------------ review: coalesced follow-ups


def test_checks_due_close_together_share_one_read():
    tracker = vs.VoiceSpeakerTracker()
    tracker.track(voice(), None, [rec()], CUSTOMER, NOW + 1_000)
    tracker.track(
        voice("DEN", NOW + 6_000),
        None,
        [rec("DEN", NOW + 6_000)],
        CUSTOMER,
        NOW + 7_000,
    )
    # +30 s of the first and +30 s of the second are one read, at the later.
    assert tracker.next_due_ms() == NOW + 36_000
    assert tracker.advance(NOW + 36_000) == []
    assert tracker.next_due_ms() == NOW + 56_000
    tracker.track(
        voice("HALL", NOW + 40_000),
        None,
        [rec("HALL", NOW + 40_000)],
        CUSTOMER,
        NOW + 41_000,
    )
    # A check due more than 10 s later is not waited for.
    assert tracker.next_due_ms() == NOW + 56_000
    assert tracker.newest_pending_ms() == NOW + 40_000


# ---------------------------------------------------------- review: entity


async def test_entity_keeps_the_speaker_when_a_read_omits_it():
    client = _client({CONF_VOICE_SPEAKER: True})
    client._last_called_speaker = SPEAKER
    client._last_called = True
    client.async_schedule_update_ha_state = MagicMock()
    client._update_notify_targets = AsyncMock()
    await client._handle_event({"last_called_change": _poll()})
    assert client.extra_state_attributes["last_called_person"] == "Sam"
    # A new utterance of this Echo without a speaker clears it.
    await client._handle_event({"last_called_change": _poll(timestamp=NOW + 1)})
    assert client.extra_state_attributes["last_called_person"] is None


async def test_entity_keeps_its_speaker_when_another_echo_is_last_called():
    client = _client({CONF_VOICE_SPEAKER: True})
    client._last_called_speaker = SPEAKER
    client._last_called = True
    client.async_schedule_update_ha_state = MagicMock()
    client._update_notify_targets = AsyncMock()
    client._app_device_list = []
    await client._handle_event(
        {"last_called_change": _poll(serialNumber="DEN", timestamp=NOW + 1)}
    )
    assert client._last_called is False
    assert client.extra_state_attributes["last_called_person"] == "Sam"
    assert client.extra_state_attributes["last_called_speaker_status"] == "named"


async def test_entity_gets_its_late_speaker_after_another_echo_is_last_called():
    """Amazon names the voice 25-110 s later; another Echo may be last called by then."""
    client = _client({CONF_VOICE_SPEAKER: True})
    client.async_schedule_update_ha_state = MagicMock()
    client._update_notify_targets = AsyncMock()
    client._app_device_list = []
    client._last_called = True
    client._last_called_timestamp = NOW
    client._last_called_speaker = {
        **SPEAKER,
        "speaker_status": "pending",
        "person_first_name": None,
    }
    await client._handle_event(
        {"last_called_change": _poll(serialNumber="DEN", timestamp=NOW + 1)}
    )
    assert client.extra_state_attributes["last_called_speaker_status"] == "pending"
    await client._handle_event(
        {
            "voice_speaker_change": {
                "serialNumber": "KITCHEN",
                "timestamp": NOW,
                "speaker": SPEAKER,
            }
        }
    )
    assert client.extra_state_attributes["last_called_person"] == "Sam"
    assert client.extra_state_attributes["last_called_speaker_status"] == "named"
    # Another Echo's speaker is not taken.
    await client._handle_event(
        {
            "voice_speaker_change": {
                "serialNumber": "DEN",
                "timestamp": NOW + 1,
                "speaker": None,
            }
        }
    )
    assert client.extra_state_attributes["last_called_person"] == "Sam"


# ----------------------------------------------------------- review: unload


async def test_unload_cancels_the_speaker_follow_up():
    hass = MagicMock()
    hass.config_entries.async_forward_entry_unload = AsyncMock(return_value=True)
    worker = asyncio.create_task(asyncio.sleep(3600))
    install_account(hass, EMAIL, {"voice_speaker_task": worker})
    with (
        patch.object(alexa_media, "close_connections", AsyncMock()),
        patch.object(alexa_media, "notify_async_unload_entry", AsyncMock()),
    ):
        await alexa_media.async_unload_entry(
            hass, SimpleNamespace(data={"email": EMAIL, "url": "amazon.com"})
        )
    await asyncio.sleep(0)
    assert worker.cancelled()


# ---------------------------------------------------------- review: worker


async def test_debug_logs_have_no_name_and_no_raw_id(speaker_probe, caplog):
    """A full probe and follow-up cycle at DEBUG logs neither."""
    caplog.set_level(logging.DEBUG, logger="custom_components.alexa_media")
    account, history, _stored, events = speaker_probe
    ts = int(time.time() * 1000)
    history.side_effect = [[rec(ts=ts)], [rec(ts=ts, persons=[SAM])]]
    _push(account, ts)
    await _until(lambda: events[EVENT_VOICE_SPEAKER])
    assert events[EVENT_VOICE_SPEAKER][0]["person_first_name"] == "Sam"
    assert "voice speaker for" in caplog.text
    assert "Updated last_called" in caplog.text
    assert "Sam" not in caplog.text
    assert SAM["personId"] not in caplog.text
    assert "amzn1.actor" not in caplog.text


async def test_follow_up_window_ends_after_the_newest_pending(speaker_probe):
    account, history, _stored, events = speaker_probe
    ts = int(time.time() * 1000)
    # Other Echos' records just after it fill the first page.
    newer = [rec("DEN", ts + 100 + i) for i in range(10)]
    history.side_effect = [[rec(ts=ts)], newer, [rec(ts=ts, persons=[SAM])]]
    _push(account, ts)
    await _until(lambda: events[EVENT_VOICE_SPEAKER])
    assert events[EVENT_VOICE_SPEAKER][0]["person_first_name"] == "Sam"
    first, second = history.call_args_list[1:3]
    assert first.kwargs["start_time"] == ts - LAST_CALLED_STALE_FUDGE_MS
    assert first.kwargs["end_time"] == ts + vs.VOICE_SPEAKER_CLUSTER_MS + 1000
    # The first page was full and missed the utterance: the next one is older.
    assert second.kwargs["end_time"] == ts + 100
    assert history.call_count == 3


async def test_follow_up_reads_at_most_three_pages_per_check(speaker_probe):
    account, history, _stored, events = speaker_probe
    ts = int(time.time() * 1000)
    probe = [rec(ts=ts)]

    def page(*_args, end_time, **_kwargs):
        if history.call_count == 1:
            return probe
        return [rec("DEN", end_time - 1 - i) for i in range(10)]

    history.side_effect = page
    _push(account, ts)
    await _until(lambda: events[EVENT_VOICE_SPEAKER])
    assert events[EVENT_VOICE_SPEAKER][0]["speaker_status"] == "unknown"
    assert history.call_count == 1 + 2 * alexa_media.VOICE_SPEAKER_READ_PAGES


async def test_follow_up_read_sets_the_success_pace(speaker_probe):
    account, history, _stored, events = speaker_probe
    ts = int(time.time() * 1000)
    history.side_effect = [[rec(ts=ts)], [rec(ts=ts, persons=[SAM])]]
    _push(account, ts)
    await _until(lambda: account.get("voice_speaker_task"))
    with patch.object(alexa_media, "LAST_CALLED_SUCCESS_PACE_S", 30.0):
        await _until(lambda: events[EVENT_VOICE_SPEAKER])
    assert account["last_called_probe_next_allowed"] > time.monotonic() + 25


async def test_follow_up_login_error_backs_off(speaker_probe):
    account, history, _stored, events = speaker_probe
    ts = int(time.time() * 1000)
    history.side_effect = [[rec(ts=ts)], alexa_media.AlexapyLoginError("expired")]
    _push(account, ts)
    await _until(lambda: events[EVENT_VOICE_SPEAKER])
    assert events[EVENT_VOICE_SPEAKER][0]["speaker_status"] == "unknown"
    assert history.call_count == 2
    assert account["last_called_probe_next_allowed"] > (
        time.monotonic() + alexa_media.LAST_CALLED_LOGIN_BACKOFF_S - 5
    )


async def test_follow_up_stops_when_the_account_goes_away(speaker_probe, hass):
    account, history, _stored, events = speaker_probe
    ts = int(time.time() * 1000)
    history.side_effect = [[rec(ts=ts)], [rec(ts=ts, persons=[SAM])]]
    _push(account, ts)
    await _until(lambda: account.get("voice_speaker_task"))
    task = account["voice_speaker_task"]
    remove_account(hass, EMAIL)
    await _until(task.done)
    assert history.call_count == 1
    assert events[EVENT_VOICE_SPEAKER] == []


async def test_an_earlier_check_wakes_the_sleeping_worker(speaker_probe):
    account, history, _stored, events = speaker_probe
    ts = int(time.time() * 1000)
    history.side_effect = [[rec(ts=ts)]]
    with (
        patch.object(vs, "VOICE_SPEAKER_FOLLOWUP_S", (5.0, 6.0)),
        patch.object(vs, "VOICE_SPEAKER_COALESCE_MS", 0),
    ):
        _push(account, ts)
        await _until(lambda: account.get("voice_speaker_task"))
        # Past the cluster window, so the two utterances stay apart.
        await asyncio.sleep(2.1)
        later = int(time.time() * 1000)
        with patch.object(vs, "VOICE_SPEAKER_FOLLOWUP_S", (0.3, 6.0)):
            history.side_effect = [
                [rec(ts=later), rec(ts=ts)],
                [rec(ts=later, persons=[SAM]), rec(ts=ts)],
            ]
            _push(account, later)
            await _until(lambda: events[EVENT_VOICE_SPEAKER], timeout=2.0)
    assert events[EVENT_VOICE_SPEAKER][0]["timestamp"] == later
    assert events[EVENT_VOICE_SPEAKER][0]["person_first_name"] == "Sam"


async def test_follow_up_ends_quietly_when_the_option_goes_off(speaker_probe, caplog):
    account, history, _stored, events = speaker_probe
    ts = int(time.time() * 1000)
    history.side_effect = [[rec(ts=ts)], [rec(ts=ts, persons=[SAM])]]
    _push(account, ts)
    await _until(lambda: account.get("voice_speaker_task"))
    task = account["voice_speaker_task"]
    account["options"] = {}
    await _until(task.done)
    assert history.call_count == 1
    assert events[EVENT_VOICE_SPEAKER] == []
    assert "crashed" not in caplog.text


async def test_debug_logs_have_no_name_when_named_at_first_sight(speaker_probe, caplog):
    caplog.set_level(logging.DEBUG, logger="custom_components.alexa_media")
    account, history, stored, events = speaker_probe
    ts = int(time.time() * 1000)
    history.side_effect = [[rec(ts=ts, persons=[SAM])]]
    _push(account, ts)
    await _until(lambda: events[EVENT_VOICE_SPEAKER])
    assert stored.call_args.args[2]["speaker"]["person_first_name"] == "Sam"
    assert "Updated last_called" in caplog.text
    assert "Sam" not in caplog.text
    assert "amzn1.actor" not in caplog.text
