"""Tests for now playing from the account's media session list.

/api/np/player does not report some sessions (Audible books always, Amazon
Music on some accounts), so the Echo reads idle while it plays. The media
player then takes its state from the media session list, which AlexaPy reads
with ``AlexaAPI.get_media_sessions``.
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

from aiohttp import ClientError
from alexapy import AlexapyLoginError
from alexapy.errors import AlexapyConnectionError, AlexapyTooManyRequestsError
from homeassistant.components.media_player import MediaPlayerState
import pytest
from runtime_test_helpers import install_account

from custom_components.alexa_media import media_sessions as module
from custom_components.alexa_media.const import PLAY_SCAN_INTERVAL
from custom_components.alexa_media.helpers import get_account
from custom_components.alexa_media.media_player import AlexaClient
from custom_components.alexa_media.media_sessions import (
    MEDIA_SESSION_FALLBACK,
    MEDIA_SESSIONS_MAX_AGE,
    MEDIA_SESSIONS_RETRY_DELAY,
    AccountMediaSessions,
    session_player_info,
    sessions_by_serial,
)

EMAIL = "test@example.com"
ECHO = "ECHO_SERIAL"
OTHER = "OTHER_SERIAL"
GROUP = "GROUP_SERIAL"
MEMBER = "MEMBER_SERIAL"

# /api/np/player for an Audible book: no state
NO_PLAYER = {"playerInfo": {"state": None, "volume": {"muted": False, "volume": 30}}}


def _session(*serials, state="PLAYING", **now_playing):
    """Return a media session as the Alexa app's list reports it."""
    data = {
        "playerState": state,
        "mediaId": "book:1",
        "infoText": {
            "title": "Chapter 3",
            "subText1": "By A. Writer",
            "subText2": "A Long Book",
        },
        "mainArt": {
            "mediumUrl": "https://example.com/cover-medium.jpg",
            "largeUrl": "https://example.com/cover-large.jpg",
            "fullUrl": "https://example.com/cover-full.jpg",
        },
        "provider": {"providerName": "Audible"},
        "progress": {"mediaProgress": 61500, "mediaLength": 3600000},
    }
    data.update(now_playing)
    return {
        "endpointList": [
            {"id": {"deviceSerialNumber": serial, "deviceType": "ECHO_TYPE"}}
            for serial in serials
        ],
        "nowPlayingData": data,
    }


def _music(state="PLAYING"):
    """Return an /api/np/player response for music."""
    return {
        "playerInfo": {
            "state": state,
            "mediaId": "queue:1",
            "infoText": {"title": "Song", "subText1": "Artist", "subText2": "Album"},
            "mainArt": {"url": "https://example.com/song.jpg"},
            "progress": {"mediaProgress": 10, "mediaLength": 200},
            "volume": {"muted": False, "volume": 20},
        }
    }


@pytest.fixture
def get_media_sessions():
    """Patch AlexaPy's get_media_sessions with an empty list."""
    mock = AsyncMock(return_value=[])
    with patch.object(module.AlexaAPI, "get_media_sessions", mock, create=True):
        yield mock


@pytest.fixture
def hass():
    """Return a mock hass holding one Alexa account."""
    mock_hass = MagicMock()
    install_account(mock_hass, EMAIL, {"entities": {"media_player": {}}})
    mock_hass.async_create_task = MagicMock(side_effect=lambda coro: coro.close())
    return mock_hass


def _make_client(hass, serial, parent_clusters=None, api_state=None):
    """Create an AlexaClient registered under the account, with no network."""
    login = MagicMock()
    login.email = EMAIL
    login.url = "amazon.com"
    client = AlexaClient(None, login)
    client.hass = hass
    client._device_serial_number = serial
    client._device_type = "ECHO_TYPE"
    client._device_name = serial
    client._available = True
    client._capabilities = ["MUSIC_SKILL"]
    client._parent_clusters = parent_clusters or []
    client._cluster_members = []
    client.schedule_update_ha_state = MagicMock()
    client._api_get_state = AsyncMock(return_value=api_state or NO_PLAYER)
    get_account(hass, EMAIL)["entities"]["media_player"][serial] = client
    return client


@pytest.fixture
def echo(hass):
    """Return an Echo whose /api/np/player reports nothing."""
    return _make_client(hass, ECHO)


def _assert_book(client):
    """Assert the player shows the Audible session of _session()."""
    assert client.state == MediaPlayerState.PLAYING
    assert client.media_title == "Chapter 3"
    assert client.media_artist == "By A. Writer"
    assert client.media_album_name == "A Long Book"
    assert client.media_image_url == "https://example.com/cover-full.jpg"
    assert client.media_position == 61
    assert client.media_duration == 3600
    assert client.app_name == "Audible"


# Converting the list


def test_session_becomes_player_info():
    """Milliseconds become seconds and the largest art is used."""
    assert session_player_info(_session(ECHO)) == {
        "state": "PLAYING",
        "mediaId": "book:1",
        "infoText": {
            "title": "Chapter 3",
            "subText1": "By A. Writer",
            "subText2": "A Long Book",
        },
        "mainArt": {"url": "https://example.com/cover-full.jpg"},
        "progress": {"mediaProgress": 61, "mediaLength": 3600},
        "provider": {"providerName": "Audible"},
        MEDIA_SESSION_FALLBACK: True,
    }


@pytest.mark.parametrize(
    "progress",
    [
        {"mediaProgress": 5000, "mediaLength": 0},
        {"mediaProgress": 5000, "mediaLength": "3600000"},
        {"mediaProgress": 5000, "mediaLength": True},
        {"mediaProgress": 5000},
        None,
    ],
)
def test_session_without_length_has_no_position(progress):
    """A live stream has no length; its position is not reported."""
    info = session_player_info(_session(ECHO, progress=progress))
    assert info["progress"] == {"mediaProgress": None, "mediaLength": None}


def test_session_keeps_transport():
    """Transport controls, when the list has them, limit the features."""
    transport = {"playPause": "ENABLED", "seekForward": "DISABLED"}
    info = session_player_info(_session(ECHO, transport=transport))
    assert info["transport"] == transport


@pytest.mark.parametrize(
    "session",
    [
        _session(ECHO, state="IDLE"),
        _session(ECHO, state=None),
        _session(ECHO, state=7),
        {"endpointList": [], "nowPlayingData": None},
        {"endpointList": []},
    ],
)
def test_inactive_or_malformed_sessions_are_skipped(session):
    """Only playing and paused sessions are used."""
    assert session_player_info(session) is None


def test_sessions_map_every_endpoint_and_prefer_playing():
    """A session names all its devices; a playing one beats a paused one."""
    paused = _session(ECHO, state="PAUSED")
    playing = _session(ECHO, OTHER)
    playing["nowPlayingData"]["infoText"]["title"] = "Now"
    by_serial = sessions_by_serial(
        [paused, "junk", playing, {"endpointList": "junk"}, _session("")]
    )
    assert set(by_serial) == {ECHO, OTHER}
    assert by_serial[ECHO]["infoText"]["title"] == "Now"
    assert by_serial[OTHER]["state"] == "PLAYING"

    # A later paused session does not replace a playing one
    assert sessions_by_serial([playing, paused])[ECHO]["state"] == "PLAYING"


def test_endpoints_without_serials_are_skipped():
    """Malformed endpoints do not break the other devices of the list."""
    session = _session(ECHO)
    session["endpointList"] += [None, {"id": None}, {"id": {"deviceSerialNumber": 1}}]
    assert set(sessions_by_serial([session])) == {ECHO}


# Reading the list once per account


@pytest.mark.asyncio
async def test_players_refreshing_together_share_one_read(get_media_sessions):
    """Concurrent callers wait for one request instead of sending their own."""
    get_media_sessions.return_value = [_session(ECHO)]
    sessions = AccountMediaSessions()
    login = MagicMock(email=EMAIL)

    results = await asyncio.gather(
        *(sessions.async_get(login, serial, "ECHO_TYPE") for serial in "ABC")
    )

    get_media_sessions.assert_awaited_once_with(login, "A", "ECHO_TYPE")
    assert all(result[ECHO]["state"] == "PLAYING" for result in results)


@pytest.mark.asyncio
async def test_list_is_read_again_once_old(get_media_sessions):
    """A refresh after the shared window reads the list again."""
    sessions = AccountMediaSessions()
    login = MagicMock(email=EMAIL)
    with patch.object(module.time, "monotonic", return_value=1000.0):
        await sessions.async_get(login, ECHO, "ECHO_TYPE")
        await sessions.async_get(login, ECHO, "ECHO_TYPE")
    assert get_media_sessions.await_count == 1
    get_media_sessions.return_value = [_session(ECHO)]
    with patch.object(
        module.time, "monotonic", return_value=1000.0 + MEDIA_SESSIONS_MAX_AGE
    ):
        assert ECHO in await sessions.async_get(login, ECHO, "ECHO_TYPE")
    assert get_media_sessions.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        AlexapyConnectionError(),
        AlexapyTooManyRequestsError("Too Many Requests"),
        ClientError(),
        TimeoutError(),
    ],
)
async def test_failed_read_backs_off_then_recovers(get_media_sessions, failure):
    """A failed read returns None, waits before retrying, then recovers."""
    sessions = AccountMediaSessions()
    login = MagicMock(email=EMAIL)
    get_media_sessions.side_effect = failure
    with patch.object(module.time, "monotonic", return_value=1000.0):
        assert await sessions.async_get(login, ECHO, "ECHO_TYPE") is None
        assert await sessions.async_get(login, ECHO, "ECHO_TYPE") is None
    assert get_media_sessions.await_count == 1

    get_media_sessions.side_effect = None
    get_media_sessions.return_value = [_session(ECHO)]
    with patch.object(
        module.time, "monotonic", return_value=1000.0 + MEDIA_SESSIONS_RETRY_DELAY
    ):
        assert ECHO in await sessions.async_get(login, ECHO, "ECHO_TYPE")


@pytest.mark.asyncio
@pytest.mark.parametrize("response", [None, {"mediaSessionList": []}, "junk"])
async def test_unavailable_or_malformed_list_is_a_failure(get_media_sessions, response):
    """AlexaPy returns None for errors and malformed bodies; so does the cache."""
    get_media_sessions.return_value = response
    sessions = AccountMediaSessions()
    assert await sessions.async_get(MagicMock(email=EMAIL), ECHO, "T") is None


@pytest.mark.asyncio
async def test_refused_login_is_raised(get_media_sessions):
    """A refused login reaches the media player's relogin handling."""
    get_media_sessions.side_effect = AlexapyLoginError()
    with pytest.raises(AlexapyLoginError):
        await AccountMediaSessions().async_get(MagicMock(email=EMAIL), ECHO, "T")


@pytest.mark.asyncio
async def test_alexapy_without_media_sessions_is_skipped():
    """With an AlexaPy that has no get_media_sessions nothing is requested."""
    with patch.object(module, "AlexaAPI", object()):
        assert (
            await AccountMediaSessions().async_get(MagicMock(email=EMAIL), ECHO, "T")
            is None
        )


# The media player


@pytest.mark.asyncio
@pytest.mark.parametrize("api_state", [NO_PLAYER, None, {"playerInfo": None}])
async def test_book_missing_from_np_player_is_shown(
    hass, get_media_sessions, api_state
):
    """Regression test for #2694: an Audible book shows as playing."""
    client = _make_client(hass, ECHO)
    client._api_get_state = AsyncMock(return_value=api_state)
    get_media_sessions.return_value = [_session(ECHO)]

    await client.refresh(no_throttle=True)

    _assert_book(client)
    assert client.session[MEDIA_SESSION_FALLBACK] is True


@pytest.mark.asyncio
async def test_music_reported_idle_by_np_player_is_shown(hass, get_media_sessions):
    """Amazon Music that /api/np/player reports as idle is taken from the list."""
    client = _make_client(hass, ECHO, api_state=_music("IDLE"))
    get_media_sessions.return_value = [
        _session(
            ECHO,
            infoText={"title": "Song", "subText1": "Artist"},
            provider={"providerName": "Amazon Music"},
        )
    ]

    await client.refresh(no_throttle=True)

    assert client.state == MediaPlayerState.PLAYING
    assert client.media_title == "Song"
    assert client.app_name == "Amazon Music"


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["PLAYING", "PAUSED"])
async def test_np_player_session_is_not_replaced(hass, get_media_sessions, state):
    """When /api/np/player reports a session, the list is not read."""
    client = _make_client(hass, ECHO, api_state=_music(state))
    get_media_sessions.return_value = [_session(ECHO)]

    await client.refresh(no_throttle=True)

    get_media_sessions.assert_not_awaited()
    assert client.media_title == "Song"
    assert MEDIA_SESSION_FALLBACK not in client.session


@pytest.mark.asyncio
async def test_idle_echo_stays_idle(hass, get_media_sessions):
    """An Echo the list does not name keeps /api/np/player's idle state."""
    client = _make_client(hass, ECHO, api_state=_music("IDLE"))
    get_media_sessions.return_value = [_session(OTHER)]

    await client.refresh(no_throttle=True)

    assert client.state == MediaPlayerState.IDLE
    assert client.media_title == "Song"  # unchanged handling of IDLE


@pytest.mark.asyncio
async def test_paused_book(hass, echo, get_media_sessions):
    """A paused session shows as paused, so play can resume it."""
    get_media_sessions.return_value = [_session(ECHO, state="PAUSED")]

    await echo.refresh(no_throttle=True)

    assert echo.state == MediaPlayerState.PAUSED
    assert echo.media_title == "Chapter 3"


@pytest.mark.asyncio
async def test_volume_is_kept(hass, echo, get_media_sessions):
    """The list has no volume; /api/np/player's volume is used."""
    get_media_sessions.return_value = [_session(ECHO)]

    await echo.refresh(no_throttle=True)

    assert echo.volume_level == 0.3
    assert echo.session["volume"] == {"muted": False, "volume": 30}


@pytest.mark.asyncio
async def test_ended_book_returns_to_idle(hass, echo, get_media_sessions):
    """When the list no longer has the session, the player goes idle."""
    get_media_sessions.return_value = [_session(ECHO)]
    await echo.refresh(no_throttle=True)
    _assert_book(echo)

    get_media_sessions.return_value = []
    with patch.object(
        module.time,
        "monotonic",
        return_value=module.time.monotonic() + MEDIA_SESSIONS_MAX_AGE,
    ):
        await echo.refresh(no_throttle=True)

    assert echo.state == MediaPlayerState.IDLE
    assert echo.media_title is None
    assert echo.app_name is None
    assert echo.volume_level == 0.3


@pytest.mark.asyncio
async def test_failed_read_keeps_the_book(hass, echo, get_media_sessions):
    """A failed read does not overwrite the last good state."""
    get_media_sessions.return_value = [_session(ECHO)]
    await echo.refresh(no_throttle=True)

    get_media_sessions.side_effect = AlexapyConnectionError()
    with patch.object(
        module.time,
        "monotonic",
        return_value=module.time.monotonic() + MEDIA_SESSIONS_MAX_AGE,
    ):
        await echo.refresh(no_throttle=True)

    get_media_sessions.assert_awaited()
    assert get_media_sessions.await_count == 2
    _assert_book(echo)
    assert echo.available


@pytest.mark.asyncio
async def test_failed_read_without_session_keeps_old_behaviour(
    hass, echo, get_media_sessions
):
    """Without the list the Echo behaves as before this change."""
    get_media_sessions.return_value = None

    await echo.refresh(no_throttle=True)

    assert echo.state == MediaPlayerState.IDLE
    assert echo.session is None
    echo.schedule_update_ha_state.assert_not_called()


@pytest.mark.asyncio
async def test_two_echos_share_one_read(hass, get_media_sessions):
    """One read of the list serves every Echo of the account."""
    first = _make_client(hass, ECHO)
    second = _make_client(hass, OTHER)
    get_media_sessions.return_value = [_session(ECHO), _session(OTHER, state="PAUSED")]

    await asyncio.gather(
        first.refresh(no_throttle=True), second.refresh(no_throttle=True)
    )

    get_media_sessions.assert_awaited_once()
    assert first.state == MediaPlayerState.PLAYING
    assert second.state == MediaPlayerState.PAUSED


@pytest.mark.asyncio
async def test_bluetooth_source_is_left_alone(hass, echo, get_media_sessions):
    """Bluetooth keeps its own synthesized session; the list is not read."""
    echo._bluetooth_state = {
        "pairedDeviceList": [{"connected": True, "profiles": ["A2DP-SOURCE"]}]
    }
    get_media_sessions.return_value = [_session(ECHO)]

    await echo.refresh(no_throttle=True)

    get_media_sessions.assert_not_awaited()
    assert echo.media_title is None


@pytest.mark.asyncio
async def test_member_of_playing_group_follows_the_group(hass, get_media_sessions):
    """A member copies its playing group's session; the list is not read."""
    group = _make_client(hass, GROUP, api_state=_music("PLAYING"))
    await group.refresh(no_throttle=True)
    member = _make_client(hass, MEMBER, parent_clusters=[GROUP])
    get_media_sessions.return_value = [_session(MEMBER)]

    await member.refresh(no_throttle=True)

    get_media_sessions.assert_not_awaited()
    member._api_get_state.assert_not_awaited()
    assert member.media_title == "Song"


@pytest.mark.asyncio
async def test_group_playing_a_book_reaches_its_members(hass, get_media_sessions):
    """A group shown from the list passes its session to its members."""
    group = _make_client(hass, GROUP)
    get_media_sessions.return_value = [_session(GROUP)]
    await group.refresh(no_throttle=True)
    member = _make_client(hass, MEMBER, parent_clusters=[GROUP])

    await member.refresh(no_throttle=True)

    member._api_get_state.assert_not_awaited()
    _assert_book(member)


@pytest.mark.asyncio
async def test_unavailable_echo_does_not_read_the_list(hass, echo, get_media_sessions):
    """An offline Echo is not refreshed, as before."""
    echo._available = False

    await echo.refresh(no_throttle=True)

    get_media_sessions.assert_not_awaited()


@pytest.mark.asyncio
async def test_echo_without_type_does_not_read_the_list(hass, echo, get_media_sessions):
    """The request needs the device type; without it nothing is sent."""
    echo._device_type = None

    await echo.refresh(no_throttle=True)

    get_media_sessions.assert_not_awaited()


@pytest.mark.asyncio
async def test_removed_account_does_not_read_the_list(hass, echo, get_media_sessions):
    """A player whose account is gone keeps its old behaviour."""
    with patch.object(echo, "_account_record", return_value=None):
        await echo.refresh(no_throttle=True)

    get_media_sessions.assert_not_awaited()
    assert echo.session is None


@pytest.mark.asyncio
async def test_refused_login_reaches_relogin(hass, echo, get_media_sessions):
    """A refused login from the list is handled like one from np/player."""
    get_media_sessions.side_effect = AlexapyLoginError()
    echo._login.test_loggedin = AsyncMock(return_value=False)
    with patch(
        "custom_components.alexa_media.helpers.report_relogin_required"
    ) as relogin:
        await echo.refresh(no_throttle=True)
    relogin.assert_called_once()


# Polling while a session from the list plays


def _update_client(hass, client):
    """Prepare a client for async_update with push enabled."""
    client.entity_id = "media_player.echo"
    client._login.session.closed = False
    get_account(hass, EMAIL)["devices"]["media_player"][client.device_serial_number] = {
        "serialNumber": client.device_serial_number
    }
    client.refresh = AsyncMock()


@pytest.mark.asyncio
async def test_playing_book_is_polled_with_push(hass, echo):
    """Push may not cover the session, so it is read again while it plays."""
    _update_client(hass, echo)
    echo._session = {"state": "PLAYING", MEDIA_SESSION_FALLBACK: True}
    echo._media_player_state = "PLAYING"
    cancel = MagicMock()
    with (
        patch(
            "custom_components.alexa_media.media_player.is_http2_enabled",
            return_value=True,
        ),
        patch(
            "custom_components.alexa_media.media_player.async_call_later",
            return_value=cancel,
        ) as call_later,
    ):
        await echo.async_update()
        await echo.async_update()

    call_later.assert_called_once()
    assert call_later.call_args.args[1] == PLAY_SCAN_INTERVAL
    echo.async_schedule_update_ha_state = MagicMock()
    call_later.call_args.args[2](None)
    echo.async_schedule_update_ha_state.assert_called_once_with(force_refresh=True)
    assert echo._media_session_poll_cancel is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("session", "state"),
    [
        ({"state": "PAUSED", MEDIA_SESSION_FALLBACK: True}, "PAUSED"),
        ({"state": "PLAYING"}, "PLAYING"),
    ],
)
async def test_other_sessions_are_not_polled_with_push(hass, echo, session, state):
    """Paused books and sessions from np/player keep push-only updates."""
    _update_client(hass, echo)
    echo._session = session
    echo._media_player_state = state
    with (
        patch(
            "custom_components.alexa_media.media_player.is_http2_enabled",
            return_value=True,
        ),
        patch(
            "custom_components.alexa_media.media_player.async_call_later"
        ) as call_later,
    ):
        await echo.async_update()

    call_later.assert_not_called()


@pytest.mark.asyncio
async def test_pending_poll_is_cancelled_on_removal(hass, echo):
    """Removing the entity cancels its pending read."""
    cancel = MagicMock()
    echo._media_session_poll_cancel = cancel
    echo._listener = MagicMock()

    await echo.async_will_remove_from_hass()

    cancel.assert_called_once()
    assert echo._media_session_poll_cancel is None
