# Audio Tagger (`spotify-tagger`)

A Python CLI tool that scans a folder of `.mp3` and `.opus` files, matches tracks using **Deezer**, **iTunes**, **YouTube Music**, **MusicBrainz**, and **YouTube** (no account or API key required) or **Spotify**, and fills in missing metadata tags and cover art without altering filenames or overwriting existing tags.

## Features

- **No account required by default**: `--source auto` (default) cascades **Deezer → iTunes → YouTube Music → MusicBrainz → YouTube** until a confident match is found (including direct YouTube Video ID lookup when present in filenames)
- **Optional Spotify mode**: pass `--source spotify` if your Spotify Developer App owner account has an active Spotify Premium subscription
- Supports **MP3** (ID3v2.3) and **Opus** (`OggOpus` Vorbis Comments + `METADATA_BLOCK_PICTURE`)
- **Fill-missing-only** by default: existing tags and cover art are preserved (use `--overwrite` to replace)
- **Smart filename cleaner**: strips YouTube video IDs (e.g., `-qO2JdlAzVKM`), `[Official Video]`, `뮤직비디오`, `- Topic`, and leading track numbers
- **Interactive disambiguation**: auto-picks confident matches (`>= 0.65` by default), auto-skips tracks with no results, and lets you choose, skip, or enter a custom query for low-confidence matches
- **Dry-run preview** (`--dry-run`) and summary table

## Setup

1. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -e ".[dev]"
   ```
2. *(Optional, only for `--source spotify`)* Configure `.env` with Spotify Developer credentials (see `.env.example`).

## Usage

```powershell
# Preview changes without modifying files (uses Deezer + iTunes fallback, no account needed)
.\.venv\Scripts\spotify-tagger.exe "D:\Music\Inbox" --dry-run

# Tag missing metadata and cover art interactively for uncertain matches
.\.venv\Scripts\spotify-tagger.exe "D:\Music\Inbox"

# Scan subfolders recursively and skip uncertain matches automatically
.\.venv\Scripts\spotify-tagger.exe "D:\Music\Inbox" --recursive --auto

# Choose a specific metadata source: auto, deezer, itunes, ytmusic, youtube, musicbrainz, or spotify
.\.venv\Scripts\spotify-tagger.exe "D:\Music\Inbox" --source ytmusic

# Rename files while tagging too
.\.venv\Scripts\spotify-tagger.exe "D:\Music\Inbox" --rename
```

## Standalone Filename Cleaner (No Tagging)

To clean and rename your `.mp3` and `.opus` filenames on disk **without** running the tagger or making any API calls:

```powershell
# Preview filename changes first
.\.venv\Scripts\clean-filenames.exe "D:\Music\Inbox" --dry-run

# Rename files (add -r to include subfolders)
.\.venv\Scripts\clean-filenames.exe "D:\Music\Inbox" -r
```

Or invoke directly from Python:

```python
from spotify_tagger import rename_audio_files

outcomes = rename_audio_files(r"D:\Music\Inbox", recursive=True, dry_run=False)
```
