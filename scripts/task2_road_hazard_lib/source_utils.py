from __future__ import annotations

from pathlib import Path
from urllib.parse import urlparse


def sanitize_id(value: str, max_len: int = 80) -> str:
    safe = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in value)
    safe = safe.strip("_")
    return (safe or "source")[:max_len]


def stream_source_id(raw_source: str) -> str:
    if raw_source.isdigit():
        return f"stream_{raw_source}"

    parsed = urlparse(raw_source)
    if parsed.scheme and parsed.hostname:
        path_parts = [part for part in parsed.path.split("/") if part]
        path_tail = path_parts[-1] if path_parts else "stream"
        port = f"_{parsed.port}" if parsed.port else ""
        return f"{parsed.scheme}_{parsed.hostname}{port}_{path_tail}"

    return f"stream_{raw_source}"


def mask_stream_label(raw_source: str) -> str:
    parsed = urlparse(raw_source)
    if not parsed.scheme or not parsed.netloc:
        return raw_source

    host = parsed.hostname or ""
    port = f":{parsed.port}" if parsed.port else ""
    if parsed.username or parsed.password:
        netloc = f"{parsed.username or 'user'}:***@{host}{port}"
    else:
        netloc = f"{host}{port}"
    return parsed._replace(netloc=netloc).geturl()


def derive_source_id(args) -> str:
    if args.camera_id:
        return sanitize_id(args.camera_id)
    if args.image:
        return sanitize_id(Path(args.image).stem)
    if args.image_dir:
        return sanitize_id(Path(args.image_dir).name)
    if args.video:
        return sanitize_id(Path(args.video).stem)
    if args.stream or args.ip:
        return sanitize_id(stream_source_id(args.stream or args.ip))
    if getattr(args, "ip_file", None):
        return sanitize_id(Path(args.ip_file).stem)
    return "source"


def parse_stream_source(value: str):
    if value.isdigit():
        return int(value)
    return value


def load_stream_list(path: str) -> list[str]:
    sources = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        value = line.strip()
        if not value or value.startswith("#"):
            continue
        sources.append(value)
    if not sources:
        raise ValueError(f"No stream sources found in {path}")
    return sources
