"""Pytest fixtures generating valid minimal MP3 and Ogg Opus files."""

from __future__ import annotations

import struct
from pathlib import Path

import pytest


def _ogg_crc32(data: bytes) -> int:
    """Compute Ogg CRC32 (non-reflected polynomial 0x04C11DB7)."""
    crc = 0
    for byte in data:
        crc ^= byte << 24
        for _ in range(8):
            if crc & 0x80000000:
                crc = ((crc << 1) ^ 0x04C11DB7) & 0xFFFFFFFF
            else:
                crc = (crc << 1) & 0xFFFFFFFF
    return crc


def _build_ogg_page(
    packet: bytes,
    header_type: int,
    granule_pos: int,
    serial: int,
    page_seq: int,
) -> bytes:
    assert len(packet) < 255
    header_wo_crc = struct.pack(
        "<4sBBQIIIBB",
        b"OggS",
        0,
        header_type,
        granule_pos,
        serial,
        page_seq,
        0,
        1,
        len(packet),
    )
    page = bytearray(header_wo_crc + packet)
    crc = _ogg_crc32(bytes(page))
    struct.pack_into("<I", page, 22, crc)
    return bytes(page)


def make_minimal_mp3_bytes(frames: int = 12) -> bytes:
    """Create valid MPEG-1 Layer III frames (128 kbps, 44.1 kHz, 417 bytes/frame)."""
    frame = b"\xff\xfb\x90\x00" + (b"\x00" * 413)
    return frame * frames


def make_minimal_opus_bytes() -> bytes:
    """Create a valid minimal Ogg Opus stream with OpusHead, OpusTags, and one audio frame."""
    opus_head = struct.pack("<8sBBHIhB", b"OpusHead", 1, 2, 312, 48000, 0, 0)
    vendor = b"test"
    opus_tags = struct.pack("<8sI", b"OpusTags", len(vendor)) + vendor + struct.pack("<I", 0)
    audio_packet = b"\xf8\xff\xfe"

    return (
        _build_ogg_page(opus_head, header_type=0x02, granule_pos=0, serial=1, page_seq=0)
        + _build_ogg_page(opus_tags, header_type=0x00, granule_pos=0, serial=1, page_seq=1)
        + _build_ogg_page(audio_packet, header_type=0x04, granule_pos=960, serial=1, page_seq=2)
    )


@pytest.fixture
def sample_mp3(tmp_path: Path) -> Path:
    path = tmp_path / "Daft Punk - Get Lucky.mp3"
    path.write_bytes(make_minimal_mp3_bytes())
    return path


@pytest.fixture
def sample_opus(tmp_path: Path) -> Path:
    path = tmp_path / "Daft Punk - Instant Crush.opus"
    path.write_bytes(make_minimal_opus_bytes())
    return path
