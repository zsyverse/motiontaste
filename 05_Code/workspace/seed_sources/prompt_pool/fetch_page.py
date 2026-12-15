#!/usr/bin/env python3
"""Shared page fetcher for writers, reviewers and fact checkers of the prompt pool.

    python3 -I seed_sources/prompt_pool/fetch_page.py <url> [--raw] [--max-chars N]

Prints the page as plain text (or the raw body with --raw). Every agent uses this instead of curl or its own
requests, because many agents run at once:
- requests to one host START at least 1.2 s apart across ALL processes (file lock per host);
- pages are cached on disk (work/refs/page_cache/), so a page fetched by a writer costs the reviewer nothing;
- robots.txt is read once per host and obeyed, including `*` and `$` wildcards (urllib.robotparser ignores them);
- generic User-Agent, no cookies, no logins; excluded hosts are refused;
- HTTP 403 or 429 blocks the host for 30 minutes for everybody.
Exit codes: 0 ok, 2 refused (robots, excluded host, bad URL), 3 host blocked or fetch failed.
"""
import fcntl
import os
import hashlib
import html
import re
import sys
import time
import urllib.error
import urllib.request
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit, quote, unquote

UA = "Mozilla/5.0 (compatible; dataset-research-crawler)"
CACHE = Path(__file__).resolve().parents[2] / "work" / "refs" / "page_cache"
MIN_GAP = 1.2
BLOCK_SECONDS = 1800
MAX_BYTES = 6_000_000
EXCLUDED = ("youtube.com", "youtu.be", "x.com", "twitter.com", "stackexchange.com", "stackoverflow.com", "superuser.com",
            "serverfault.com", "askubuntu.com", "mathoverflow.net", "upload.wikimedia.org", "export.arxiv.org",
            "openprocessing.org", "pexels.com", "pixabay.com", "unsplash.com", "kenney.nl", "opengameart.org",
            "openverse.org", "freelancer.com", "segmentfault.com")


def die(code, msg):
    print(msg, file=sys.stderr)
    sys.exit(code)


class NoCrossHostRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).hostname != urlsplit(req.full_url).hostname:
            raise urllib.error.HTTPError(req.full_url, code, f"redirect to another host: {newurl}", headers, fp)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


OPENER = urllib.request.build_opener(NoCrossHostRedirect)


def http_get(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "text/html,application/json,text/plain,*/*"})
    with OPENER.open(req, timeout=30) as r:
        return r.status, r.read(MAX_BYTES + 1)


def parse_robots(text):
    """Return the rule list [(allow: bool, pattern)] of the group for `*` (no group names our generic agent)."""
    groups, agents, rules, last_was_agent = [], [], [], False
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if ":" not in line:
            continue
        k, v = (x.strip() for x in line.split(":", 1))
        k = k.lower()
        if k == "user-agent":
            if not last_was_agent and (agents or rules):
                groups.append((agents, rules))
                agents, rules = [], []
            agents.append(v.lower())
            last_was_agent = True
        elif k in ("allow", "disallow"):
            last_was_agent = False
            rules.append((k == "allow", v))
    if agents or rules:
        groups.append((agents, rules))
    for wanted in ("dataset-research-crawler", "*"):
        merged = [r for a, rs in groups if wanted in a for r in rs]
        if merged or any(wanted in a for a, _ in groups):
            return merged
    return []


def rule_matches(pattern, path):
    if pattern == "":
        return False
    anchored = pattern.endswith("$")
    core = pattern[:-1] if anchored else pattern
    rx = "".join(".*" if ch == "*" else re.escape(ch) for ch in core)
    return re.match(rx + ("$" if anchored else ""), path) is not None


def allowed(rules, path):
    best = (-1, True)
    for allow, pattern in rules:
        if rule_matches(pattern, path) or rule_matches(pattern, unquote(path)):
            n = len(pattern)
            if n > best[0] or (n == best[0] and allow):
                best = (n, allow)
    return best[1]


class Text(HTMLParser):
    SKIP = {"script", "style", "noscript", "svg", "nav", "footer", "header", "form"}
    BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "table", "section", "dd", "dt", "caption"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out, self.skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip += 1
        elif tag in self.BLOCK:
            self.out.append("\n")
        elif tag in ("td", "th"):
            self.out.append(" | ")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.skip:
            self.skip -= 1
        elif tag in self.BLOCK:
            self.out.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.out.append(data)


def to_text(body):
    s = body.decode("utf-8", "replace")
    if "<html" not in s[:3000].lower() and "<body" not in s[:6000].lower():
        return s
    p = Text()
    p.feed(s)
    t = html.unescape("".join(p.out))
    t = re.sub(r"[ \t\xa0]+", " ", t)
    return re.sub(r"\n\s*\n+", "\n\n", t).strip()


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    raw = "--raw" in sys.argv
    max_chars = 120_000
    if "--max-chars" in sys.argv:
        max_chars = int(sys.argv[sys.argv.index("--max-chars") + 1])
        args = [a for a in args if a != str(max_chars)]
    if len(args) != 1:
        die(2, __doc__)
    url = args[0].split("#", 1)[0]
    u = urlsplit(url)
    host = (u.hostname or "").lower()
    if u.scheme not in ("http", "https") or not host:
        die(2, "refused: not an http(s) URL")
    if any(host == h or host.endswith("." + h) for h in EXCLUDED):
        die(2, f"refused: {host} is an excluded host; do not look for another way to fetch it")
    path = quote(u.path or "/", safe="/%:@!$&'()*+,;=~-._") + ("?" + u.query if u.query else "")
    hdir = CACHE / host
    hdir.mkdir(parents=True, exist_ok=True)
    page = hdir / (hashlib.sha1(url.encode()).hexdigest() + ".body")

    def emit(body):
        out = body.decode("utf-8", "replace") if raw else to_text(body)
        sys.stdout.write(out[:max_chars] + ("\n[truncated]" if len(out) > max_chars else "") + "\n")

    if page.exists():
        emit(page.read_bytes())
        return
    # v2 (2026-12-01): the lock only spaces the START of requests on a host (>= MIN_GAP apart, across all
    # processes); the download itself runs outside the lock. A slow network no longer serialises every agent
    # behind one download, and the host still sees at most about one new request per second.
    block, stamp, robots = hdir / ".blocked", hdir / ".last", hdir / ".robots"

    def take_slot(lock):
        """Call with the host lock held: wait until MIN_GAP has passed since the last request start, then stamp."""
        if stamp.exists():
            gap = time.time() - stamp.stat().st_mtime
            if gap < MIN_GAP:
                time.sleep(MIN_GAP - gap)
        stamp.write_text(str(time.time()))

    with open(hdir / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if page.exists():                                   # another process fetched it while we waited
            emit(page.read_bytes())
            return
        if block.exists() and time.time() - block.stat().st_mtime < BLOCK_SECONDS:
            die(3, f"host {host} refused us earlier (403/429); blocked for 30 minutes. Do not retry or go around it.")
        if not robots.exists() or time.time() - robots.stat().st_mtime > 86400:
            take_slot(lock)                                 # robots.txt is fetched inside the lock: once per host
            try:
                status, body = http_get(f"{u.scheme}://{u.netloc}/robots.txt")
                robots.write_bytes(body if status == 200 else b"")
            except urllib.error.HTTPError as e:
                if e.code in (401, 403, 429):
                    block.write_text(str(e.code))
                    die(3, f"robots.txt of {host} answered {e.code}; host blocked for 30 minutes")
                robots.write_bytes(b"")                     # 404 and the like: no rules
            except Exception as e:
                die(3, f"could not read robots.txt of {host}: {e}")
        if not allowed(parse_robots(robots.read_text("utf-8", "replace")), path):
            die(2, f"refused: robots.txt of {host} disallows {path}; do not look for another way to fetch it")
        take_slot(lock)
    # lock released: download
    try:
        status, body = http_get(url)
    except urllib.error.HTTPError as e:
        if e.code in (403, 429):
            block.write_text(str(e.code))
        die(3, f"fetch failed: HTTP {e.code} {e.reason}")
    except Exception as e:
        die(3, f"fetch failed: {e}")
    if len(body) > MAX_BYTES:
        die(3, "fetch failed: page larger than 6 MB")
    tmp = page.with_suffix(f".tmp{os.getpid()}")
    tmp.write_bytes(body)
    os.replace(tmp, page)
    emit(body)

if __name__ == "__main__":
    main()
