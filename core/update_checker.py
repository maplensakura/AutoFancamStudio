"""Lightweight asynchronous GitHub Release update checker (zero Qt dependency)."""

from __future__ import annotations

import json
import os
import re
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from core.model_downloader import open_url_with_ssl
from core.paths import APP_NAME, APP_VERSION

GITHUB_LATEST_RELEASE_API = (
    "https://api.github.com/repos/maplensakura/AutoFancamStudio/releases/latest"
)
GITHUB_RELEASES_PAGE_URL = "https://github.com/maplensakura/AutoFancamStudio/releases"
DEFAULT_UPDATE_TIMEOUT_SEC = 3.5
MAX_RELEASE_NOTES_CHARS = 1800

_VER_NUM_RE = re.compile(r"\d+")


@dataclass(frozen=True)
class UpdateCheckResult:
    """Result of querying GitHub Releases for a newer version."""

    status: str  # "update_available" | "up_to_date" | "error"
    current_version: str
    latest_version: str = ""
    release_name: str = ""
    release_notes: str = ""
    html_url: str = GITHUB_RELEASES_PAGE_URL
    published_at: str = ""
    error_message: str = ""

    @property
    def has_update(self) -> bool:
        return self.status == "update_available"


def parse_version_tuple(version_str: str) -> tuple[int, ...]:
    """Parse a semantic version string such as 'v3.4.0' or '3.3.0-beta.1' into an int tuple."""
    raw = str(version_str or "").strip()
    if raw.lower().startswith("v"):
        raw = raw[1:].strip()
    # Strip pre-release / build metadata suffix before numeric comparison
    core = raw.split("-", 1)[0].split("+", 1)[0].strip()
    nums = [int(tok) for tok in _VER_NUM_RE.findall(core)]
    return tuple(nums) if nums else (0,)


def is_newer_version(latest: str, current: str) -> bool:
    """Return True strictly when `latest` represents a higher version than `current`."""
    lv = list(parse_version_tuple(latest))
    cv = list(parse_version_tuple(current))
    n = max(len(lv), len(cv))
    lv.extend([0] * (n - len(lv)))
    cv.extend([0] * (n - len(cv)))
    return tuple(lv) > tuple(cv)


def should_suppress_auto_update_check(
    argv: Sequence[str] | None = None,
    environ: Mapping[str, str] | None = None,
) -> bool:
    """Suppress automatic background update queries during headless/automated/smoke runs."""
    args = list(sys.argv[1:] if argv is None else argv)
    env = os.environ if environ is None else environ
    if str(env.get("QT_QPA_PLATFORM", "")).strip().lower() == "offscreen":
        return True
    if str(env.get("AUTOFANCAM_SKIP_UPDATE_CHECK", "")).strip().lower() in {"1", "true", "yes"}:
        return True
    for tok in args:
        s = str(tok).strip().lower()
        if s in ("--smoke-test", "--verify-frozen-e2e", "--self-test", "--probe-ort-cuda") or s.startswith("--test-"):
            return True
    return False


def _clean_release_notes(body: str) -> str:
    txt = str(body or "").replace("\r\n", "\n").strip()
    if len(txt) > MAX_RELEASE_NOTES_CHARS:
        txt = txt[:MAX_RELEASE_NOTES_CHARS].rstrip() + "\n..."
    return txt


def check_github_latest_release(
    current_version: str = APP_VERSION,
    api_url: str = GITHUB_LATEST_RELEASE_API,
    timeout_sec: float = DEFAULT_UPDATE_TIMEOUT_SEC,
    urlopen_fn: Callable[..., Any] | None = None,
) -> UpdateCheckResult:
    """Query GitHub latest release API safely with a short timeout; never raises."""
    cur_clean = str(current_version or APP_VERSION).strip().lstrip("vV")
    req = urllib.request.Request(
        api_url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": f"{APP_NAME.replace(' ', '')}/{cur_clean}",
        },
        method="GET",
    )
    try:
        with open_url_with_ssl(
            req,
            timeout=max(0.5, float(timeout_sec)),
            urlopen_fn=urlopen_fn,
        ) as resp:
            raw = resp.read()
        payload = json.loads(raw.decode("utf-8", errors="replace"))
        if not isinstance(payload, dict):
            return UpdateCheckResult(
                status="error",
                current_version=cur_clean,
                error_message="Unexpected GitHub API response format.",
            )
        tag = str(payload.get("tag_name") or "").strip()
        if not tag:
            return UpdateCheckResult(
                status="error",
                current_version=cur_clean,
                error_message="Missing tag_name in GitHub release payload.",
            )
        latest_clean = tag.lstrip("vV").strip()
        html_url = str(payload.get("html_url") or GITHUB_RELEASES_PAGE_URL).strip()
        if not html_url.startswith(("https://", "http://")):
            html_url = GITHUB_RELEASES_PAGE_URL
        rel_name = str(payload.get("name") or f"v{latest_clean}").strip()
        notes = _clean_release_notes(str(payload.get("body") or ""))
        published = str(payload.get("published_at") or "").strip()

        status = (
            "update_available"
            if is_newer_version(latest_clean, cur_clean)
            else "up_to_date"
        )
        return UpdateCheckResult(
            status=status,
            current_version=cur_clean,
            latest_version=latest_clean,
            release_name=rel_name,
            release_notes=notes,
            html_url=html_url,
            published_at=published,
        )
    except urllib.error.HTTPError as exc:
        return UpdateCheckResult(
            status="error",
            current_version=cur_clean,
            error_message=f"HTTP {exc.code}: {exc.reason}",
        )
    except Exception as exc:
        return UpdateCheckResult(
            status="error",
            current_version=cur_clean,
            error_message=f"{type(exc).__name__}: {exc}",
        )
