"""Fetch approved public WPI academic policy and catalog pages to data/raw/."""

from __future__ import annotations

import hashlib
import html
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
from datetime import UTC, datetime
from pathlib import Path

USER_AGENT = "groundtruth-rag/0.1 (+local-academic-eval; non-commercial; respects-robots-txt)"
REQUEST_INTERVAL_SEC = 1.0
ROOT_DIR = Path(__file__).resolve().parent.parent
SOURCES_PATH = ROOT_DIR / "data" / "sources.json"
RAW_DIR = ROOT_DIR / "data" / "raw"


def is_allowed_url_shape(url: str) -> tuple[bool, str]:
    """Enforce corpus safety rules: no query strings, no /download-pdf, no login URLs."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return False, f"unsupported scheme: {parsed.scheme}"
    if parsed.query:
        return False, "query-string URLs are disallowed"
    lower_path = parsed.path.lower()
    if "/download-pdf" in lower_path:
        return False, "/download-pdf paths are disallowed"
    if "/user/login" in lower_path:
        return False, "login URLs are disallowed"
    return True, "ok"


class RateLimitedFetcher:
    """HTTP fetcher enforcing robots.txt and a minimum 1 req/sec rate limit."""

    def __init__(self, user_agent: str = USER_AGENT, interval_sec: float = REQUEST_INTERVAL_SEC) -> None:
        self.user_agent = user_agent
        self.interval_sec = interval_sec
        self._last_request_ts: float = 0.0
        self._robots_cache: dict[str, urllib.robotparser.RobotFileParser] = {}

    def _wait_rate_limit(self) -> None:
        elapsed = time.monotonic() - self._last_request_ts
        if self._last_request_ts > 0 and elapsed < self.interval_sec:
            time.sleep(self.interval_sec - elapsed)

    def _get(self, url: str) -> tuple[int, str, str, bytes]:
        self._wait_rate_limit()
        req = urllib.request.Request(url, headers={"User-Agent": self.user_agent})
        self._last_request_ts = time.monotonic()
        with urllib.request.urlopen(req, timeout=30) as resp:
            status = getattr(resp, "status", 200)
            final_url = resp.geturl()
            content_type = resp.headers.get("Content-Type", "application/octet-stream")
            body = resp.read()
            return status, final_url, content_type, body

    def _get_robots(self, url: str) -> urllib.robotparser.RobotFileParser:
        parsed = urllib.parse.urlparse(url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        if origin not in self._robots_cache:
            rp = urllib.robotparser.RobotFileParser()
            robots_url = f"{origin}/robots.txt"
            try:
                _, _, _, body = self._get(robots_url)
                rp.parse(body.decode("utf-8", errors="replace").splitlines())
            except urllib.error.HTTPError as exc:
                if exc.code in (401, 403):
                    rp.disallow_all = True
                else:
                    rp.allow_all = True
            self._robots_cache[origin] = rp
        return self._robots_cache[origin]

    def can_fetch(self, url: str) -> bool:
        rp = self._get_robots(url)
        return rp.can_fetch(self.user_agent, url)

    def fetch(self, url: str) -> tuple[int, str, str, bytes]:
        return self._get(url)


def extract_html_title_and_copyright(raw_bytes: bytes) -> tuple[str, str]:
    """Extract <title> and footer copyright notice from raw HTML bytes."""
    text = raw_bytes.decode("utf-8", errors="replace")
    title_match = re.search(r"<title[^>]*>(.*?)</title>", text, flags=re.DOTALL | re.IGNORECASE)
    title = ""
    if title_match:
        title = re.sub(r"\s+", " ", html.unescape(title_match.group(1))).strip()
        title = re.split(r"\s*\|\s*Worcester Polytechnic Institute", title, maxsplit=1)[0].strip()

    footer_match = re.search(r"<footer[^>]*>(.*?)</footer>", text, flags=re.DOTALL | re.IGNORECASE)
    copyright_notice = "Copyright Worcester Polytechnic Institute (wpi.edu)"
    if footer_match:
        footer_txt = re.sub(r"<[^>]+>", " ", footer_match.group(1))
        footer_txt = re.sub(r"\s+", " ", html.unescape(footer_txt)).strip()
        cp_match = re.search(r"(©|\(c\)|Copyright)[^.;\n]{0,120}", footer_txt, flags=re.IGNORECASE)
        if cp_match:
            copyright_notice = cp_match.group(0).strip()
    return title, copyright_notice


def main() -> int:
    data = json.loads(SOURCES_PATH.read_text(encoding="utf-8"))
    sources = data["sources"]
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    fetcher = RateLimitedFetcher()
    fetched_count = 0
    skipped: list[dict[str, str]] = []
    failed: list[dict[str, str]] = []

    for idx, src in enumerate(sources, start=1):
        doc_id = src["doc_id"]
        url = src["url"]
        ok_shape, reason = is_allowed_url_shape(url)
        if not ok_shape:
            skipped.append({"doc_id": doc_id, "url": url, "reason": reason})
            print(f"[{idx}/{len(sources)}] SKIP {doc_id}: {reason}")
            continue

        if not fetcher.can_fetch(url):
            skipped.append({"doc_id": doc_id, "url": url, "reason": "disallowed by robots.txt"})
            print(f"[{idx}/{len(sources)}] SKIP {doc_id}: disallowed by robots.txt")
            continue

        try:
            status, final_url, content_type, body = fetcher.fetch(url)
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
            failed.append({"doc_id": doc_id, "url": url, "error": str(exc)})
            print(f"[{idx}/{len(sources)}] FAIL {doc_id}: {exc}")
            continue

        ok_final, final_reason = is_allowed_url_shape(final_url)
        if not ok_final:
            skipped.append({"doc_id": doc_id, "url": final_url, "reason": f"redirected: {final_reason}"})
            print(f"[{idx}/{len(sources)}] SKIP {doc_id}: redirected to {final_url}")
            continue

        is_pdf = "application/pdf" in content_type.lower() or url.lower().endswith(".pdf")
        ext = "pdf" if is_pdf else "html"
        raw_path = RAW_DIR / f"{doc_id}.{ext}"
        raw_path.write_bytes(body)

        if is_pdf:
            title = doc_id
            copyright_notice = "Copyright Worcester Polytechnic Institute (wpi.edu); PDF source"
        else:
            title, copyright_notice = extract_html_title_and_copyright(body)

        meta = {
            "doc_id": doc_id,
            "source_url": url,
            "final_url": final_url,
            "source_group": src["source_group"],
            "academic_year": src["academic_year"],
            "overlap_topic": src.get("overlap_topic"),
            "fetched_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
            "http_status": status,
            "content_type": content_type.split(";")[0].strip().lower(),
            "raw_filename": raw_path.name,
            "sha256_raw": hashlib.sha256(body).hexdigest(),
            "copyright_notice": copyright_notice,
            "license_note": src["license_note"],
        }
        if title:
            meta["extracted_title"] = title
        (RAW_DIR / f"{doc_id}.meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        fetched_count += 1
        print(f"[{idx}/{len(sources)}] OK   {doc_id} ({ext}, {len(body)} bytes)")

    summary = {"total": len(sources), "fetched": fetched_count, "skipped": skipped, "failed": failed}
    (RAW_DIR / "_fetch_report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Done: fetched={fetched_count}, skipped={len(skipped)}, failed={len(failed)}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
