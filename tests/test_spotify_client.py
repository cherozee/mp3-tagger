"""Tests for SpotifyClient auth, retries, search parsing, and caching."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from unittest.mock import patch

from spotify_tagger.spotify_client import API_BASE_URL, TOKEN_URL, SpotifyClient


@dataclass
class FakeResponse:
    status_code: int
    payload: dict[str, Any] | None = None
    content: bytes = b""
    headers: dict[str, str] | None = None
    text: str = ""

    def __post_init__(self) -> None:
        if self.headers is None:
            self.headers = {}

    def json(self) -> dict[str, Any]:
        return self.payload or {}

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class FakeSession:
    def __init__(self, responses: list[FakeResponse]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[str, str]] = []

    def post(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append(("POST", url))
        return self.responses.pop(0)

    def request(self, method: str, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append((method, url))
        return self.responses.pop(0)

    def get(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append(("GET", url))
        return self.responses.pop(0)


def test_search_tracks_authenticates_and_parses_results() -> None:
    session = FakeSession(
        [
            FakeResponse(200, payload={"access_token": "tok-123", "expires_in": 3600}),
            FakeResponse(
                200,
                payload={
                    "tracks": {
                        "items": [
                            {
                                "id": "track-1",
                                "name": "Get Lucky",
                                "artists": [{"id": "art-1", "name": "Daft Punk"}],
                                "album": {
                                    "name": "Random Access Memories",
                                    "artists": [{"name": "Daft Punk"}],
                                    "release_date": "2013-05-17",
                                    "total_tracks": 13,
                                    "images": [
                                        {"url": "https://img/small.jpg", "width": 64, "height": 64},
                                        {"url": "https://img/large.jpg", "width": 640, "height": 640},
                                    ],
                                },
                                "track_number": 8,
                                "disc_number": 1,
                                "duration_ms": 248000,
                                "external_ids": {"isrc": "USQX91300108"},
                                "external_urls": {"spotify": "https://open.spotify.com/track/1"},
                            }
                        ]
                    }
                },
            ),
        ]
    )
    client = SpotifyClient("cid", "sec", session=session)  # type: ignore[arg-type]
    tracks = client.search_tracks("Daft Punk Get Lucky")

    assert len(tracks) == 1
    tr = tracks[0]
    assert tr.title == "Get Lucky"
    assert tr.artists == ["Daft Punk"]
    assert tr.cover_url == "https://img/large.jpg"
    assert tr.isrc == "USQX91300108"
    assert session.calls == [
        ("POST", TOKEN_URL),
        ("GET", f"{API_BASE_URL}/search"),
    ]


def test_request_handles_429_retry_after() -> None:
    session = FakeSession(
        [
            FakeResponse(200, payload={"access_token": "tok-123", "expires_in": 3600}),
            FakeResponse(429, headers={"Retry-After": "1"}),
            FakeResponse(200, payload={"tracks": {"items": []}}),
        ]
    )
    client = SpotifyClient("cid", "sec", session=session)  # type: ignore[arg-type]

    with patch("spotify_tagger.spotify_client.time.sleep") as mock_sleep:
        tracks = client.search_tracks("anything")

    assert tracks == []
    mock_sleep.assert_called_once_with(1.0)


def test_cover_art_and_artist_genres_are_cached() -> None:
    session = FakeSession(
        [
            FakeResponse(200, payload={"access_token": "tok-123", "expires_in": 3600}),
            FakeResponse(200, payload={"genres": ["electronic"]}),
            FakeResponse(200, content=b"jpeg-bytes", headers={"Content-Type": "image/jpeg"}),
        ]
    )
    client = SpotifyClient("cid", "sec", session=session)  # type: ignore[arg-type]

    assert client.get_artist_genres("art-1") == ["electronic"]
    assert client.get_artist_genres("art-1") == ["electronic"]

    cover1 = client.download_cover_art("https://img/cover.jpg")
    cover2 = client.download_cover_art("https://img/cover.jpg")
    assert cover1 == (b"jpeg-bytes", "image/jpeg")
    assert cover2 == cover1
    assert len(session.calls) == 3
