"""Tests for Deezer, iTunes, and AutoProvider metadata providers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from spotify_tagger.matcher import LocalTrackHints, search_and_rank
from spotify_tagger.providers import (
    AutoProvider,
    DeezerProvider,
    ITunesProvider,
    MusicBrainzProvider,
    YouTubeMusicProvider,
    YouTubeVideoProvider,
)
from spotify_tagger.spotify_client import SpotifyTrack


@dataclass
class FakeHTTPResponse:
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
    def __init__(self, responses: list[FakeHTTPResponse]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[str, dict[str, Any] | None]] = []

    def get(self, url: str, params: dict[str, Any] | None = None, **kwargs: Any) -> FakeHTTPResponse:
        self.calls.append((url, params))
        return self.responses.pop(0)


def test_deezer_search_and_enrich() -> None:
    session = FakeSession(
        [
            FakeHTTPResponse(
                200,
                payload={
                    "data": [
                        {
                            "id": 3135556,
                            "title": "Harder, Better, Faster, Stronger",
                            "duration": 224,
                            "link": "https://www.deezer.com/track/3135556",
                            "artist": {"id": 27, "name": "Daft Punk"},
                            "album": {
                                "id": 302127,
                                "title": "Discovery",
                                "cover_xl": "https://cdn-images.dzcdn.net/images/cover/xl.jpg",
                            },
                        }
                    ]
                },
            ),
            FakeHTTPResponse(
                200,
                payload={
                    "id": 3135556,
                    "title": "Harder, Better, Faster, Stronger",
                    "isrc": "GBDUW0000059",
                    "track_position": 4,
                    "disk_number": 1,
                    "release_date": "2001-03-07",
                    "contributors": [{"name": "Daft Punk"}],
                },
            ),
            FakeHTTPResponse(
                200,
                payload={
                    "id": 302127,
                    "title": "Discovery",
                    "nb_tracks": 14,
                    "release_date": "2001-03-07",
                    "artist": {"name": "Daft Punk"},
                    "genres": {"data": [{"name": "Electronic"}, {"name": "Dance"}]},
                },
            ),
        ]
    )

    provider = DeezerProvider(session=session)  # type: ignore[arg-type]
    tracks = provider.search_tracks("Daft Punk Harder Better Faster Stronger")
    assert len(tracks) == 1
    assert tracks[0].source == "deezer"
    assert tracks[0].duration_ms == 224000

    enriched, genres = provider.enrich_track(tracks[0])
    assert enriched.isrc == "GBDUW0000059"
    assert enriched.track_number == 4
    assert enriched.total_tracks == 14
    assert enriched.disc_number == 1
    assert enriched.release_date == "2001-03-07"
    assert genres == ["Electronic", "Dance"]


def test_itunes_search_strips_fielded_syntax_and_upgrades_artwork() -> None:
    session = FakeSession(
        [
            FakeHTTPResponse(
                200,
                payload={
                    "results": [
                        {
                            "trackId": 999,
                            "trackName": "Get Lucky",
                            "artistName": "Daft Punk",
                            "artistId": 5468295,
                            "collectionName": "Random Access Memories",
                            "releaseDate": "2013-05-17T07:00:00Z",
                            "trackNumber": 8,
                            "trackCount": 13,
                            "discNumber": 1,
                            "discCount": 1,
                            "trackTimeMillis": 248000,
                            "primaryGenreName": "Electronic",
                            "artworkUrl100": "https://is1-ssl.mzstatic.com/image/thumb/100x100bb.jpg",
                            "trackViewUrl": "https://music.apple.com/track/999",
                        }
                    ]
                },
            )
        ]
    )

    provider = ITunesProvider(session=session)  # type: ignore[arg-type]
    tracks = provider.search_tracks('track:"Get Lucky" artist:"Daft Punk"')
    assert session.calls[0][1]["term"] == "Get Lucky Daft Punk"
    assert len(tracks) == 1
    assert tracks[0].cover_url == "https://is1-ssl.mzstatic.com/image/thumb/600x600bb.jpg"
    assert tracks[0].release_date == "2013-05-17"
    enriched, genres = provider.enrich_track(tracks[0])
    assert enriched.track_number == 8
    assert genres == ["Electronic"]


def test_auto_provider_falls_back_to_itunes_when_deezer_empty() -> None:
    deezer_session = FakeSession([FakeHTTPResponse(200, payload={"data": []})])
    itunes_session = FakeSession(
        [
            FakeHTTPResponse(
                200,
                payload={
                    "results": [
                        {
                            "trackId": 42,
                            "trackName": "Fallback Song",
                            "artistName": "Fallback Artist",
                            "collectionName": "Fallback Album",
                            "releaseDate": "2020-01-01T00:00:00Z",
                            "trackNumber": 1,
                            "trackCount": 10,
                            "discNumber": 1,
                            "trackTimeMillis": 200000,
                            "primaryGenreName": "Pop",
                            "artworkUrl100": "https://img/100x100bb.jpg",
                        }
                    ]
                },
            )
        ]
    )

    auto = AutoProvider(
        primary=DeezerProvider(session=deezer_session),  # type: ignore[arg-type]
        secondary=ITunesProvider(session=itunes_session),  # type: ignore[arg-type]
    )
    results = auto.search_tracks("Fallback Artist Fallback Song")
    assert len(results) == 1
    assert results[0].source == "itunes"
    _, genres = auto.enrich_track(results[0])
    assert genres == ["Pop"]


def test_ytmusic_search_and_album_enrichment() -> None:
    class FakeYTMusic:
        def search(self, query: str, filter: str = "songs", limit: int = 5) -> list[dict[str, Any]]:
            assert filter == "songs"
            return [
                {
                    "videoId": "ytm-123",
                    "title": " 밤편지 ",
                    "artists": [{"name": "IU", "id": "UC_iu"}],
                    "album": {"name": "Palette", "id": "MPREb_palette"},
                    "duration_seconds": 253,
                    "thumbnails": [
                        {"url": "https://lh3.googleusercontent.com/abc=w60-h60-l90-rj", "width": 60, "height": 60},
                        {"url": "https://lh3.googleusercontent.com/abc=w226-h226-l90-rj", "width": 226, "height": 226},
                    ],
                }
            ]

        def get_album(self, album_id: str) -> dict[str, Any]:
            assert album_id == "MPREb_palette"
            return {
                "title": "Palette",
                "year": "2017",
                "trackCount": 10,
                "artists": [{"name": "IU"}],
                "tracks": [
                    {"videoId": "other"},
                    {"videoId": "ytm-123"},
                ],
            }

    provider = YouTubeMusicProvider(ytmusic=FakeYTMusic())
    tracks = provider.search_tracks("IU 밤편지")
    assert len(tracks) == 1
    assert tracks[0].source == "ytmusic"
    assert tracks[0].duration_ms == 253000
    assert tracks[0].cover_url == "https://lh3.googleusercontent.com/abc=w600-h600-l90-rj"

    enriched, _ = provider.enrich_track(tracks[0])
    assert enriched.release_date == "2017"
    assert enriched.track_number == 2
    assert enriched.total_tracks == 10
    assert enriched.album_artists == ["IU"]


def test_youtube_video_provider_direct_id_and_search() -> None:
    class FakeYTMusic:
        def get_song(self, video_id: str) -> dict[str, Any]:
            return {
                "videoDetails": {
                    "videoId": video_id,
                    "title": "찬양 뮤직비디오 Cover",
                    "author": "Worship Channel",
                    "channelId": "UC_worship",
                    "lengthSeconds": "215",
                    "thumbnail": {
                        "thumbnails": [
                            {"url": "https://i.ytimg.com/vi/qO2JdlAzVKM/hqdefault.jpg", "width": 480, "height": 360},
                            {"url": "https://i.ytimg.com/vi/qO2JdlAzVKM/maxresdefault.jpg", "width": 1280, "height": 720},
                        ]
                    },
                }
            }

        def search(self, query: str, filter: str = "videos", limit: int = 5) -> list[dict[str, Any]]:
            assert filter == "videos"
            return [
                {
                    "videoId": "vid-999",
                    "title": "Acoustic Cover",
                    "artists": [{"name": "Indie Channel", "id": "UC_indie"}],
                    "duration": "3:10",
                    "thumbnails": [{"url": "https://i.ytimg.com/vi/vid-999/hqdefault.jpg", "width": 480, "height": 360}],
                }
            ]

    provider = YouTubeVideoProvider(ytmusic=FakeYTMusic())
    direct = provider.lookup_by_youtube_id("qO2JdlAzVKM")
    assert direct is not None
    assert direct.source == "youtube"
    assert direct.artists == ["Worship Channel"]
    assert direct.duration_ms == 215000
    assert direct.cover_url == "https://i.ytimg.com/vi/qO2JdlAzVKM/maxresdefault.jpg"

    searched = provider.search_tracks("Acoustic Cover")
    assert len(searched) == 1
    assert searched[0].duration_ms == 190000


def test_musicbrainz_provider_search_and_caa_cover_url() -> None:
    session = FakeSession(
        [
            FakeHTTPResponse(
                200,
                payload={
                    "recordings": [
                        {
                            "id": "mb-rec-1",
                            "title": "Oxygene, Pt. 4",
                            "length": 252000,
                            "isrcs": ["FRZ017600040"],
                            "artist-credit": [{"name": "Jean-Michel Jarre"}],
                            "tags": [{"name": "electronic", "count": 10}, {"name": "ambient", "count": 5}],
                            "releases": [
                                {
                                    "id": "mb-rel-no-art",
                                    "title": "Oxygene",
                                    "date": "1976",
                                    "status": "Official",
                                    "cover-art-archive": {"front": False},
                                },
                                {
                                    "id": "mb-rel-art",
                                    "title": "Oxygene",
                                    "date": "1976-12-01",
                                    "status": "Official",
                                    "cover-art-archive": {"front": True, "artwork": True},
                                    "media": [{"position": 1, "track-count": 6, "track": [{"number": "4"}]}],
                                },
                            ],
                        }
                    ]
                },
            )
        ]
    )

    provider = MusicBrainzProvider(session=session, min_interval=0.0)  # type: ignore[arg-type]
    tracks = provider.search_tracks('track:"Oxygene, Pt. 4" artist:"Jean-Michel Jarre"')
    assert len(tracks) == 1
    tr = tracks[0]
    assert tr.source == "musicbrainz"
    assert tr.album_id == "mb-rel-art"
    assert tr.cover_url == "https://coverartarchive.org/release/mb-rel-art/front-500"
    assert tr.track_number == 4
    assert tr.total_tracks == 6
    assert tr.isrc == "FRZ017600040"
    assert tr.genres == ("electronic", "ambient")


def test_auto_provider_cascades_past_low_confidence_matches_to_youtube_id() -> None:
    class WeakDeezer:
        name = "deezer"
        supports_fielded_search = False

        def search_tracks(self, query: str, limit: int = 5) -> list[SpotifyTrack]:
            return [
                SpotifyTrack(
                    track_id="wrong-1",
                    title="Completely Unrelated Track",
                    artists=["Random Artist"],
                    album="Other",
                    album_artists=["Random Artist"],
                    release_date="2020",
                    track_number=1,
                    total_tracks=1,
                    disc_number=1,
                    total_discs=None,
                    duration_ms=215000,
                    isrc=None,
                    cover_url=None,
                    primary_artist_id=None,
                    spotify_url=None,
                    source="deezer",
                )
            ]

        def enrich_track(self, track: SpotifyTrack) -> tuple[SpotifyTrack, list[str]]:
            return track, []

        def download_cover_art(self, cover_url: str | None) -> tuple[bytes, str] | None:
            return None

    class FakeYTVideo(YouTubeVideoProvider):
        def lookup_by_youtube_id(self, video_id: str) -> SpotifyTrack | None:
            return SpotifyTrack(
                track_id=video_id,
                title="찬양 뮤직비디오 Cover",
                artists=["Worship Channel"],
                album="",
                album_artists=["Worship Channel"],
                release_date="",
                track_number=None,
                total_tracks=None,
                disc_number=None,
                total_discs=None,
                duration_ms=215000,
                isrc=None,
                cover_url="https://i.ytimg.com/vi/qO2JdlAzVKM/maxresdefault.jpg",
                primary_artist_id=None,
                spotify_url="https://www.youtube.com/watch?v=qO2JdlAzVKM",
                source="youtube",
            )

    auto = AutoProvider(providers=[WeakDeezer(), FakeYTVideo()])
    hints = LocalTrackHints(
        title="찬양 Cover",
        artist=None,
        album=None,
        duration_ms=215000,
        source_stem="찬양 Cover",
        youtube_video_id="qO2JdlAzVKM",
    )
    ranked = search_and_rank(auto, hints, limit=5, fallback_threshold=0.65)
    assert ranked
    assert ranked[0].track.source == "youtube"
    assert ranked[0].track.track_id == "qO2JdlAzVKM"
    assert ranked[0].score >= 0.65
