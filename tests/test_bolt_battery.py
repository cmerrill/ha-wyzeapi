"""Tests for reading the Wyze Lock Bolt battery during the BLE poll."""

import asyncio

from bleak.exc import BleakError
import pytest

from custom_components.wyzeapi.const import YDBLE_BATTERY_UUID, YDBLE_CON_TYPE_UUID
from custom_components.wyzeapi.ydble_utils import encrypt_ecb

from test_bolt_command_reliability import (
    LOCK_UUID,
    FakeBoltLink,
    make_coordinator,
)

KEY = LOCK_UUID[-16:].lower()


def battery_block(level: int, marker: bytes = b"loock") -> bytes:
    """A battery characteristic value: level, 10 filler bytes, 5-byte marker."""
    return encrypt_ecb(KEY, bytes([level]) + bytes(10) + marker)


def state_block(state: int = 1) -> bytes:
    return encrypt_ecb(
        KEY, bytes([state]) + (1_700_000_000).to_bytes(4) + bytes(6) + b"loock"
    )


class PollLink(FakeBoltLink):
    """A Bolt link that answers the state and battery reads."""

    def __init__(self, battery: bytes | Exception | None = None):
        super().__init__()
        self.battery = battery if battery is not None else battery_block(31)
        self.reads: list[str] = []

    async def read_gatt_char(self, uuid):
        self._require_link()
        self.reads.append(uuid)
        if uuid == YDBLE_BATTERY_UUID:
            if isinstance(self.battery, Exception):
                raise self.battery
            return bytearray(self.battery)
        return bytearray(state_block())


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (battery_block(31), 31),
        (battery_block(100), 100),
        (battery_block(1), 1),
        (battery_block(0), None),  # out of range
        (battery_block(101), None),  # out of range
        (battery_block(50, marker=b"xxxxx"), None),  # wrong marker, e.g. wrong key
        (bytes(8), None),  # too short
    ],
)
def test_parse_battery(value, expected):
    assert make_coordinator(PollLink())._parse_battery(value) == expected


@pytest.mark.asyncio
async def test_poll_reads_state_and_battery_and_disconnects():
    client = PollLink()
    coordinator = make_coordinator(client)

    data = await coordinator._async_update_data()

    assert data["battery"] == 31
    assert data["state"] == 1
    assert not client.is_connected


@pytest.mark.asyncio
async def test_poll_declares_connection_type_before_reading():
    """Without the declaration the lock hangs up ~6s in, which two reads can hit."""
    client = PollLink()
    coordinator = make_coordinator(client)

    await coordinator._async_update_data()

    assert client.declared
    assert client.writes[0][0] == YDBLE_CON_TYPE_UUID


@pytest.mark.asyncio
async def test_poll_survives_the_six_second_drop_window():
    """Slow reads on a proxy must not lose the link now that it is declared."""
    client = PollLink()
    coordinator = make_coordinator(client)
    real_read = client.read_gatt_char

    async def slow_read(uuid):
        client.advance(4.0)  # two reads = 8s, past the 5.92s undeclared limit
        return await real_read(uuid)

    client.read_gatt_char = slow_read

    data = await coordinator._async_update_data()

    assert client.dropped_at is None
    assert data["battery"] == 31


@pytest.mark.asyncio
async def test_battery_failure_keeps_state_and_previous_value():
    client = PollLink(battery=BleakError("read failed"))
    coordinator = make_coordinator(client)
    coordinator.data = {"state": None, "timestamp": None, "battery": 47}

    data = await coordinator._async_update_data()

    assert data["state"] == 1
    assert data["battery"] == 47


@pytest.mark.asyncio
async def test_invalid_battery_data_keeps_previous_value():
    client = PollLink(battery=battery_block(50, marker=b"xxxxx"))
    coordinator = make_coordinator(client)
    coordinator.data = {"state": None, "timestamp": None, "battery": 47}

    data = await coordinator._async_update_data()

    assert data["battery"] == 47


@pytest.mark.asyncio
async def test_state_notification_keeps_battery():
    """A lock/unlock notification replaces state but must not blank the battery."""
    client = PollLink()
    coordinator = make_coordinator(client)
    coordinator.data = {"state": 1, "timestamp": None, "battery": 31}

    await coordinator._handle_state(None, bytearray(state_block(0)))
    coordinator._disconnect_task.cancel()

    assert coordinator.data["battery"] == 31
    assert coordinator.data["state"] == 0


@pytest.mark.asyncio
async def test_poll_cancels_leftover_command_timer():
    """A timer from a command that just finished must not cut the poll short."""
    client = PollLink()
    coordinator = make_coordinator(client)
    await coordinator._handle_state(None, bytearray(state_block(0)))
    stale = coordinator._disconnect_task
    assert stale is not None and not stale.done()

    await coordinator._async_update_data()
    await asyncio.sleep(0)

    assert stale.cancelled() or stale.done()
    assert YDBLE_BATTERY_UUID in client.reads
