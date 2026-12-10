"""Tests for filename cleaning, query building, and candidate scoring."""

from pathlib import Path

from spotify_tagger.matcher import (
    LocalTrackHints,
    build_hints,
    build_search_queries,
    clean_filename_stem,
    extract_youtube_id,
    parse_filename_hints,
    score_candidate,
    search_and_rank,
)
from spotify_tagger.spotify_client import SpotifyTrack


def _make_track(
    track_id: str = "t1",
    title: str = "Get Lucky",
    artists: list[str] | None = None,
    duration_ms: int = 248000,
) -> SpotifyTrack:
    return SpotifyTrack(
        track_id=track_id,
        title=title,
        artists=artists or ["Daft Punk", "Pharrell Williams"],
        album="Random Access Memories",
        album_artists=["Daft Punk"],
        release_date="2013-05-17",
        track_number=8,
        total_tracks=13,
        disc_number=1,
        total_discs=None,
        duration_ms=duration_ms,
        isrc="USQX91300108",
        cover_url="https://i.scdn.co/image/cover",
        primary_artist_id="a1",
        spotify_url="https://open.spotify.com/track/t1",
    )


def test_clean_filename_stem_strips_noise_and_track_numbers() -> None:
    assert clean_filename_stem("01 - Daft_Punk - Get_Lucky (Official Video) [HD]") == (
        "Daft Punk - Get Lucky"
    )
    assert clean_filename_stem("1979 - Smashing Pumpkins (Lyrics)") == "1979 - Smashing Pumpkins"
    assert clean_filename_stem("03. Midnight City [Official Audio]") == "Midnight City"
    assert clean_filename_stem("찬양 뮤직비디오 Cover-qO2JdlAzVKM") == "찬양 Cover"
    assert clean_filename_stem("Song_Name-a1b2_c3d4e5") == "Song Name"
    assert clean_filename_stem("Daft Punk - Get Lucky [dQw4w9WgXcQ]") == "Daft Punk - Get Lucky"
    assert clean_filename_stem("Daft Punk - Topic") == "Daft Punk"
    assert clean_filename_stem("Jean-Michel Jarre - Oxygene") == "Jean-Michel Jarre - Oxygene"


def test_build_search_queries_unfielded_mode() -> None:
    hints = LocalTrackHints(
        title="Get Lucky",
        artist="Daft Punk",
        album=None,
        duration_ms=248000,
        source_stem="Daft Punk - Get Lucky",
    )
    queries = build_search_queries(hints, fielded=False)
    assert queries[0] == "Daft Punk Get Lucky"
    assert all("track:" not in q for q in queries)


def test_parse_filename_hints_extracts_artist_and_title() -> None:
    artist, title = parse_filename_hints(Path("M83 - Midnight City [Official Video].opus"))
    assert artist == "M83"
    assert title == "Midnight City"

    artist2, title2 = parse_filename_hints(Path("Bohemian Rhapsody.mp3"))
    assert artist2 is None
    assert title2 == "Bohemian Rhapsody"


def test_build_hints_prefers_embedded_tags_over_filename() -> None:
    hints = build_hints(
        path=Path("Wrong Artist - Wrong Title.mp3"),
        tagged_title="Get Lucky",
        tagged_artist="Daft Punk",
        tagged_album="Random Access Memories",
        duration_ms=248000,
    )
    assert hints.title == "Get Lucky"
    assert hints.artist == "Daft Punk"
    assert hints.album == "Random Access Memories"


def test_build_search_queries_includes_fielded_and_fallback() -> None:
    hints = LocalTrackHints(
        title="Get Lucky",
        artist="Daft Punk",
        album=None,
        duration_ms=248000,
        source_stem="Daft Punk - Get Lucky",
    )
    queries = build_search_queries(hints)
    assert queries[0] == 'track:"Get Lucky" artist:"Daft Punk"'
    assert "Daft Punk Get Lucky" in queries


def test_score_candidate_high_for_exact_match_and_penalizes_duration_mismatch() -> None:
    hints = LocalTrackHints(
        title="Get Lucky",
        artist="Daft Punk",
        album=None,
        duration_ms=248500,
        source_stem="Daft Punk - Get Lucky",
    )
    exact = _make_track(title="Get Lucky (feat. Pharrell Williams)", duration_ms=248000)
    extended_remix = _make_track(title="Get Lucky (Extended Mix)", duration_ms=420000)

    exact_score = score_candidate(hints, exact)
    remix_score = score_candidate(hints, extended_remix)

    assert exact_score >= 0.85
    assert remix_score < exact_score


def test_score_candidate_caps_title_only_below_auto_threshold() -> None:
    hints = LocalTrackHints(
        title="Get Lucky",
        artist=None,
        album=None,
        duration_ms=248000,
        source_stem="Get Lucky",
    )
    score = score_candidate(hints, _make_track())
    assert score < 0.80


def test_search_and_rank_falls_back_when_fielded_query_empty() -> None:
    class FakeClient:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def search_tracks(self, query: str, limit: int = 5) -> list[SpotifyTrack]:
            self.calls.append(query)
            if query.startswith("track:"):
                return []
            return [_make_track()]

    hints = LocalTrackHints(
        title="Get Lucky",
        artist="Daft Punk",
        album=None,
        duration_ms=248000,
        source_stem="Daft Punk - Get Lucky",
    )
    client = FakeClient()
    ranked = search_and_rank(client, hints)  # type: ignore[arg-type]

    assert len(client.calls) == 2
    assert len(ranked) == 1
    assert ranked[0].score >= 0.85


def test_extract_youtube_id_handles_dash_bracket_and_regular_names() -> None:
    assert extract_youtube_id("찬양 뮤직비디오 Cover-qO2JdlAzVKM") == "qO2JdlAzVKM"
    assert extract_youtube_id("Song_Name-a1b2_c3d4e5") == "a1b2_c3d4e5"
    assert extract_youtube_id("Daft Punk - Get Lucky [dQw4w9WgXcQ]") == "dQw4w9WgXcQ"
    assert extract_youtube_id("Jean-Michel Jarre - Oxygene") is None

    hints = build_hints(
        path=Path("찬양 뮤직비디오 Cover-qO2JdlAzVKM.mp3"),
        tagged_title=None,
        tagged_artist=None,
        tagged_album=None,
        duration_ms=210000,
    )
    assert hints.youtube_video_id == "qO2JdlAzVKM"
    assert hints.title == "찬양 Cover"
