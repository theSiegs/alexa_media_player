"""Now playing for sessions that /api/np/player does not report.

``/api/np/player`` answers for one device and has no adapter for some
sessions: Audible books ("No music adapter defined for MUSIC_SKILL#BOOKS")
and, on some accounts, Amazon Music. The Echo then reads idle while it plays.
The Alexa app reads the account's media session list instead, which names the
devices of every session. This module reads that list once for all media
players of an account that refresh together, and converts each session to the
``playerInfo`` shape the media player already uses.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from aiohttp import ClientError
from alexapy import AlexaAPI, AlexapyLoginCloseRequested, AlexapyLoginError, hide_email
from alexapy.errors import AlexapyError

_LOGGER = logging.getLogger(__name__)

# Marks a playerInfo built from the session list, like "_bluetooth_fallback".
MEDIA_SESSION_FALLBACK = "_media_session_fallback"

# Players of one account refresh within a few seconds of each other, from a
# poll or a push event; they share one read of the list.
MEDIA_SESSIONS_MAX_AGE = 5
# After a failed read, keep the old behaviour for a while before trying again.
# The wait doubles with each failure in a row, up to an hour.
MEDIA_SESSIONS_RETRY_DELAY = 300
MEDIA_SESSIONS_MAX_RETRY_DELAY = 3600
# Amazon keeps a paused session in the list for about an hour and sends no
# push event when it drops it; a paused player reads the list this often.
MEDIA_SESSION_PAUSED_SCAN_INTERVAL = 300

_ACTIVE_STATES = ("PLAYING", "PAUSED")


def _seconds(value: Any) -> int | None:
    """Return milliseconds as whole seconds."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(value / 1000)


def session_player_info(session: dict[str, Any]) -> dict[str, Any] | None:
    """Return a playerInfo for a playing or paused session, else None."""
    now_playing = session.get("nowPlayingData")
    if not isinstance(now_playing, dict):
        return None
    state = now_playing.get("playerState")
    state = state.upper() if isinstance(state, str) else None
    if state not in _ACTIVE_STATES:
        return None
    info_text = now_playing.get("infoText")
    main_art = now_playing.get("mainArt")
    main_art = main_art if isinstance(main_art, dict) else {}
    progress = now_playing.get("progress")
    progress = progress if isinstance(progress, dict) else {}
    # As for push updates: without a length the position means nothing.
    media_length = _seconds(progress.get("mediaLength")) or None
    player_info: dict[str, Any] = {
        "state": state,
        "mediaId": now_playing.get("mediaId"),
        "infoText": info_text if isinstance(info_text, dict) else {},
        "mainArt": {
            "url": main_art.get("largeUrl")
            or main_art.get("fullUrl")
            or main_art.get("mediumUrl")
            or main_art.get("url")
        },
        "progress": {
            "mediaProgress": (
                _seconds(progress.get("mediaProgress")) if media_length else None
            ),
            "mediaLength": media_length,
        },
        MEDIA_SESSION_FALLBACK: True,
    }
    if isinstance(provider := now_playing.get("provider"), dict):
        player_info["provider"] = provider
    if isinstance(transport := now_playing.get("transport"), dict):
        player_info["transport"] = transport
    return player_info


def sessions_by_serial(sessions: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Map each device serial to the session it plays, preferring playing ones."""
    by_serial: dict[str, dict[str, Any]] = {}
    for session in sessions:
        if not isinstance(session, dict):
            continue
        if (player_info := session_player_info(session)) is None:
            continue
        endpoints = session.get("endpointList")
        for endpoint in endpoints if isinstance(endpoints, list) else []:
            endpoint_id = endpoint.get("id") if isinstance(endpoint, dict) else None
            serial = (
                endpoint_id.get("deviceSerialNumber")
                if isinstance(endpoint_id, dict)
                else None
            )
            if not isinstance(serial, str) or not serial:
                continue
            current = by_serial.get(serial)
            if current is None or (
                current["state"] != "PLAYING" and player_info["state"] == "PLAYING"
            ):
                by_serial[serial] = player_info
    return by_serial


class AccountMediaSessions:
    """The media session list of one account, read at most once per refresh."""

    def __init__(self) -> None:
        """Initialize an empty, unread list."""
        self._lock = asyncio.Lock()
        self._read_at: float | None = None
        self._retry_at = 0.0
        self._retry_delay = MEDIA_SESSIONS_RETRY_DELAY
        self._by_serial: dict[str, dict[str, Any]] = {}

    async def async_get(
        self, login, serial: str, device_type: str
    ) -> dict[str, dict[str, Any]] | None:
        """Return playerInfo by device serial, or None if the list is unavailable.

        ``serial`` and ``device_type`` only address the request; any Echo of
        the account returns the same list. Errors other than a refused login
        are logged at debug level and return None, so the caller keeps its
        current behaviour.
        """
        get_media_sessions = getattr(AlexaAPI, "get_media_sessions", None)
        if get_media_sessions is None:
            # AlexaPy releases before get_media_sessions: nothing to add.
            return None
        async with self._lock:
            now = time.monotonic()
            if self._read_at is not None and now - self._read_at < (
                MEDIA_SESSIONS_MAX_AGE
            ):
                return self._by_serial
            if now < self._retry_at:
                return None
            try:
                sessions = await get_media_sessions(login, serial, device_type)
            except (AlexapyLoginCloseRequested, AlexapyLoginError):
                raise
            except (AlexapyError, ClientError, TimeoutError) as err:
                sessions = None
                _LOGGER.debug(
                    "%s: Media session list unavailable: %s",
                    hide_email(login.email),
                    type(err).__name__,
                )
            if not isinstance(sessions, list):
                _LOGGER.debug(
                    "%s: No media session list; retrying in %s seconds",
                    hide_email(login.email),
                    self._retry_delay,
                )
                self._read_at = None
                self._retry_at = time.monotonic() + self._retry_delay
                self._retry_delay = min(
                    self._retry_delay * 2, MEDIA_SESSIONS_MAX_RETRY_DELAY
                )
                return None
            self._by_serial = sessions_by_serial(sessions)
            self._read_at = time.monotonic()
            self._retry_at = 0.0
            self._retry_delay = MEDIA_SESSIONS_RETRY_DELAY
            return self._by_serial
