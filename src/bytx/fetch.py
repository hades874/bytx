"""Video interaction via yt-dlp (YouTube and Facebook): expanding
URLs/playlists/channels/text files into individual video URLs, fetching
metadata, downloading audio, and fetching uploader-made (human) subtitles in a
supported language when available.

Only uploader subtitles (yt-dlp's `subtitles`, never `automatic_captions`)
are treated as "human subs" — YouTube's auto-generated captions are lower
quality than our ASR and are intentionally ignored as a source. They are only
fetched on request, as an independent second opinion for `bytx compare`.
Facebook videos have no uploader subtitles in yt-dlp, so they always go
through ASR.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import yt_dlp

from . import langs, platforms, store
from .config import Config

_CHANNEL_ROOT_RE = re.compile(
    r"^https?://(www\.)?youtube\.com/(@[^/]+|channel/[^/]+|c/[^/]+|user/[^/]+)/?$"
)
_COUNT = r"\d[\d.,]*[KMB]?\s(?:view|reaction|comment|share)s?"
_FACEBOOK_COUNTS_RE = re.compile(rf"{_COUNT}(?:\s*·\s*{_COUNT})*", re.IGNORECASE)
_KNOWN_TABS = ("videos", "shorts", "streams", "playlists")


@dataclass
class VideoInfo:
    id: str
    url: str
    title: str | None
    channel: str | None
    channel_id: str | None
    upload_date: str | None
    duration: float | None
    description: str | None
    # Uploader-made subtitle URLs by supported language code ("bn", "en").
    human_subtitles: dict[str, str] = field(default_factory=dict)
    platform: str = platforms.YOUTUBE
    # YouTube's machine-made caption track in the spoken language, by language code
    # (json3 URL). Never used as a transcript; see `bytx compare`.
    auto_subtitles: dict[str, str] = field(default_factory=dict)
    # Language YouTube itself hears in the video (the "<lang>-orig" caption track), even
    # when it is one bytx does not support, e.g. "hi". None when it has no such track.
    auto_spoken_language: str | None = None


def normalize_channel_url(url: str) -> str:
    """A bare channel URL (no tab) pulls in every tab (Videos, Shorts,
    Live...), which usually duplicates content. If we're given a bare
    channel root, point it at the Videos tab explicitly.
    """
    if _CHANNEL_ROOT_RE.match(url):
        return url.rstrip("/") + "/videos"
    return url


def _base_ydl_opts(cfg: Config) -> dict:
    opts: dict = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "color": "no_color",  # its error messages are stored and shown by bytx
    }
    if cfg.fetch.cookies_from_browser:
        opts["cookiesfrombrowser"] = (cfg.fetch.cookies_from_browser,)
    if cfg.fetch.sleep_interval_s:
        opts["sleep_interval"] = cfg.fetch.sleep_interval_s
        opts["max_sleep_interval"] = cfg.fetch.max_sleep_interval_s
    return opts


def _flatten_entries(info: dict) -> list[str]:
    urls: list[str] = []
    entries = info.get("entries")
    if entries is None:
        webpage_url = info.get("webpage_url") or info.get("url")
        return [webpage_url] if webpage_url else []
    for entry in entries:
        if entry is None:
            continue
        if entry.get("entries") is not None:
            urls.extend(_flatten_entries(entry))
            continue
        vid = entry.get("id")
        url = entry.get("url") or entry.get("webpage_url")
        if url and not url.startswith("http"):
            url = None
        # YouTube's flat entries carry just the id; other extractors give full URLs.
        ie_key = entry.get("ie_key")
        if not url and vid and (not ie_key or platforms.platform_of_extractor(ie_key) == platforms.YOUTUBE):
            url = f"https://www.youtube.com/watch?v={vid}"
        if url:
            urls.append(url)
    return urls


def expand_to_video_urls(target: str, cfg: Config) -> list[str]:
    """Expands a single video URL, playlist URL, channel URL, or a local
    text file (one target per line, '#' comments and blank lines skipped)
    into a flat list of individual video URLs. Uses flat extraction so it
    does not fetch full metadata per video at this stage.
    """
    path = Path(target)
    if path.exists() and path.is_file():
        urls: list[str] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            urls.extend(expand_to_video_urls(line, cfg))
        return urls

    normalized = normalize_channel_url(target)
    opts = _base_ydl_opts(cfg)
    opts["extract_flat"] = "in_playlist"
    opts["ignoreerrors"] = True  # one unavailable video must not lose the rest of a playlist
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(normalized, download=False)
    if info is None:
        return []
    return [u for u in _flatten_entries(info) if u]


def _collect_human_subtitles(info: dict) -> dict[str, str]:
    """URL of the uploader-made subtitle track for each supported language.
    The first track wins when a language has several variants (e.g. en, en-GB).
    """
    found: dict[str, str] = {}
    for lang, formats in (info.get("subtitles") or {}).items():
        code = langs.normalize(lang)
        if code is None or code in found:
            continue
        vtt = next((f for f in formats if f.get("ext") == "vtt"), None)
        chosen = vtt or (formats[0] if formats else None)
        if chosen:
            found[code] = chosen["url"]
    return found


def _collect_auto_captions(info: dict) -> dict[str, str]:
    """URL (json3 format) of YouTube's auto-generated caption track for the
    language actually spoken in the video, per supported language.

    yt-dlp lists auto-captions for dozens of languages, most of them machine
    *translations*. The spoken-language track is the one keyed "<lang>-orig";
    older listings without any "-orig" key have it under the plain code.
    """
    tracks = info.get("automatic_captions") or {}
    keys = [k for k in tracks if k.lower().endswith("-orig")] or list(tracks)
    found: dict[str, str] = {}
    for key in keys:
        code = langs.normalize(key)
        if code is None or code in found:
            continue
        json3 = next((f for f in tracks[key] if f.get("ext") == "json3" and f.get("url")), None)
        if json3:
            found[code] = json3["url"]
    return found


def _auto_spoken_language(info: dict) -> str | None:
    for key in info.get("automatic_captions") or {}:
        if key.lower().endswith("-orig"):
            return key[: -len("-orig")]
    return None


def _facebook_title(title: str, uploader: str | None) -> str:
    """The video's own title out of Facebook's "13K views · 131 reactions | <title> | <uploader>";
    empty if there is none in it."""
    if uploader:
        title = title.removesuffix(f" | {uploader}")
    head, _, rest = title.partition(" | ")
    return rest if _FACEBOOK_COUNTS_RE.fullmatch(head) else title


def get_video_info(url: str, cfg: Config) -> VideoInfo:
    opts = _base_ydl_opts(cfg)
    opts["extract_flat"] = False
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=False)
    if info is None:
        raise RuntimeError(f"yt-dlp returned no info for {url}")

    webpage_url = info.get("webpage_url", url)
    platform = _platform_of_info(info, webpage_url)
    description = info.get("description")
    channel = info.get("channel") or info.get("uploader")
    title = info.get("title")
    if platform == platforms.FACEBOOK:
        # Facebook videos often have no title; their caption (the description) stands in.
        title = _facebook_title(title or "", channel) or store.first_line(description) or title
    return VideoInfo(
        id=platforms.storage_id(platform, str(info["id"])),
        url=webpage_url,
        title=title,
        channel=channel,
        channel_id=info.get("channel_id") or info.get("uploader_id"),
        upload_date=info.get("upload_date"),
        duration=info.get("duration"),
        description=description,
        human_subtitles=_collect_human_subtitles(info),
        platform=platform,
        auto_subtitles=_collect_auto_captions(info),
        auto_spoken_language=_auto_spoken_language(info),
    )


def _platform_of_info(info: dict, url: str) -> str:
    extractor = info.get("extractor_key") or info.get("extractor")
    return (
        platforms.platform_of_extractor(extractor)
        or platforms.platform_of_url(url)
        or platforms.YOUTUBE
    )


def download_audio(url: str, out_dir: Path, cfg: Config) -> Path:
    """Downloads the best available audio-only stream, no transcoding.
    faster-whisper decodes most containers directly via PyAV/ffmpeg, so we
    skip postprocessing to save time and disk.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    opts = _base_ydl_opts(cfg)
    opts.update(
        {
            "skip_download": False,
            "format": "bestaudio/best",
            "outtmpl": str(out_dir / "%(id)s.%(ext)s"),
            "postprocessors": [],
            "fixup": "never",  # PyAV reads the file as is; a failed ffmpeg fix would fail the download
        }
    )
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        if info is None:
            raise RuntimeError(f"yt-dlp failed to download audio for {url}")
        filename = ydl.prepare_filename(info)
    return Path(filename)


_VTT_TIME_RE = re.compile(
    r"(\d+):(\d{2}):(\d{2})[.,](\d{3})\s*-->\s*(\d+):(\d{2}):(\d{2})[.,](\d{3})"
)
_TAG_RE = re.compile(r"<[^>]+>")


def _vtt_ts_to_seconds(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def parse_vtt(text: str) -> list[store.Segment]:
    """Minimal WebVTT parser: extracts (start, end, text) cues. Ignores
    headers, NOTE blocks, and cue settings after the timestamp line, and
    strips inline tags like <b> or karaoke timestamps.
    """
    segments: list[store.Segment] = []
    lines = text.splitlines()
    i = 0
    idx = 0
    while i < len(lines):
        m = _VTT_TIME_RE.search(lines[i])
        if m:
            start = _vtt_ts_to_seconds(*m.groups()[0:4])
            end = _vtt_ts_to_seconds(*m.groups()[4:8])
            i += 1
            text_lines = []
            while i < len(lines) and lines[i].strip() != "" and not _VTT_TIME_RE.search(lines[i]):
                text_lines.append(_TAG_RE.sub("", lines[i]).strip())
                i += 1
            cue_text = " ".join(t for t in text_lines if t)
            if cue_text:
                segments.append(store.Segment(idx=idx, start_s=start, end_s=end, text=cue_text))
                idx += 1
        else:
            i += 1
    return segments


def fetch_human_subtitle_segments(sub_url: str) -> list[store.Segment]:
    resp = httpx.get(sub_url, timeout=30.0, follow_redirects=True)
    resp.raise_for_status()
    return parse_vtt(resp.text)


def parse_json3_captions(text: str) -> list[store.Segment]:
    """Cues from a YouTube json3 caption file (each event has a start, a
    duration and text pieces). Events with no text, such as the bare newlines
    auto-captions use to scroll, are dropped."""
    segments: list[store.Segment] = []
    for event in json.loads(text).get("events", []):
        pieces = event.get("segs")
        if not pieces or "tStartMs" not in event:
            continue
        cue = " ".join("".join(piece.get("utf8", "") for piece in pieces).split())
        if not cue:
            continue
        start = event["tStartMs"] / 1000
        end = start + event.get("dDurationMs", 0) / 1000
        segments.append(store.Segment(idx=len(segments), start_s=start, end_s=end, text=cue))
    return segments


def fetch_auto_caption_segments(caption_url: str) -> list[store.Segment]:
    resp = httpx.get(caption_url, timeout=30.0, follow_redirects=True)
    resp.raise_for_status()
    return parse_json3_captions(resp.text)
