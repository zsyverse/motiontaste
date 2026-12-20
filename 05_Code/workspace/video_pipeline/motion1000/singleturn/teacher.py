"""Run a finite list of paid single-response DeepSeek requests with a durable spending cap.

A SQLite row is committed before network I/O. An ambiguous or interrupted call
stays reserved at the highest tariff and cannot be sent a second time on resume.
No credentials, HTTP headers or private response text enter process logs.
"""

import argparse
import concurrent.futures as cf
import fcntl
import gzip
import json
import os
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import requests

from posttraining.files import require

from ..view1k.meter import URL, estimate
from ..view1k.pack import rows, sha
from .prompts import SYSTEM, WRITE, question
from .single_response import fingerprint

STARTING_CNY = Decimal("233.42")
CEILING = int(STARTING_CNY * 1_000_000)
CST = timezone(timedelta(hours=8))
MODEL = "deepseek-flash"
SHORT = (
    "\nThink briefly before the action. Aim for 100–300 reasoning tokens on design and timing, "
    "40–160 on implementation. No code drafts or repetitive checking in reasoning. "
    "Put the complete code directly in the write arguments. Keep the files concise. Prefer small "
    "drawing helpers, arrays and maps to repeated elements. Use 50–100 clear lines of TSX. "
    "No inline comments or optional polish at the expense of completing the tool call."
)
COMPACT = (
    "You are an expert Remotion motion designer. Use the write function once. First decide just the "
    "palette, focal position and timing in one short thought (under 120 tokens). Start the tool call "
    "immediately. Do all detailed design inside the files. Do not draft any TSX or JSON in reasoning. "
    "Never rehearse the tool arguments. Make an original, legible animation with economical SVG and "
    "small reusable shape helpers. Use simple timed functions and arrays. Honor the client's copy, "
    "language, numerical scales and exact sequence of events. Fulfill the full brief, then stop."
)


def headers():
    return {"Authorization": "Bearer " + os.environ["DEEPSEEK_API_KEY"]}


def balance():
    r = requests.get(
        "https://api.deepseek.com/user/balance",
        headers=headers(),
        timeout=(10, 25),
        allow_redirects=False,
    )
    require(r.status_code == 200, f"Balance HTTP {r.status_code}")
    entries = [item for item in r.json()["balance_infos"] if item["currency"] == "CNY"]
    require(len(entries) == 1, "Expected one CNY balance")
    return int(Decimal(entries[0]["total_balance"]) * 1_000_000)


def price_factor(stamp):
    now = datetime.fromtimestamp(stamp, CST)
    return 2 if now.weekday() < 5 and (9 <= now.hour < 12 or 14 <= now.hour < 18) else 1


def payload(row):
    mode = row["mode"]
    user = question(row["task"], mode, row.get("plan"))
    data = {
        "model": MODEL,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
        "tools": [{"type": "function", "function": WRITE}],
        "thinking": {"type": "enabled"},
        "reasoning_effort": "low",
        "max_tokens": row.get("limit", 12288),
    }
    if row.get("style") == "short":
        del data["thinking"]  # Flash defaults to thinking, as in the accepted four-tool run.
        data["temperature"] = 0.4
        data["messages"][0]["content"] += SHORT
    elif row.get("style") in {"planner", "outline", "layout", "rowplan", "contrast"}:
        require(mode == "plan", "Planner questions only")
        del data["thinking"]
        data["temperature"] = 0.4
        data["messages"][0]["content"] = (
            "You plan original motion design. Consider the copy, layout, legibility, timing and "
            "the most distinctive visual action in 2–4 short sentences. Then immediately call write. "
            "Use your first draft as the final plan. Keep all JSON in the tool arguments. No code. "
            "Keep exactly the provided schema, with palette keys bg, text_primary and accent, "
            "each a contrasting #RRGGBB. Use one segment and one shot spanning the entire duration. "
            "Choose 2–5 nonoverlapping motion beats that start at zero and run to the final second. "
            "Use the exact client copy in required_texts. A region must name a layout element. "
            "Provide a coherent end state. Keep design_notes between 65 and 90 English words."
        )
        if row["style"] == "contrast":
            data["messages"][1]["content"] += (
                "\n\nPreserve the exact full-screen sunset gradient. Give white titles a near-black "
                "outline and a dark translucent scrim on the magenta sky for legibility. Put small "
                "white labels on the dark tape. In the palette, bg is the actual backing behind "
                "words (#120A10), text_primary is #FFFFFF. List the original gradient stops separately "
                "as additional palette keys and describe where to use them. Preserve exact colors and copy."
            )
        if row.get("style") == "outline":
            data["messages"][1]["content"] += (
                "\n\nDo not rehearse your answer. Write the file immediately after one short thought. "
                "Every canvas, palette and segment key in the example is mandatory. "
                "Avoid optional fields, placeholders or invalid JSON."
            )
        if row["style"] in {"layout", "rowplan"}:
            data["messages"][1]["content"] += (
                "\n\nImportant plan constraints. At most TEN required_texts entries for the shot. "
                "List titles, captions and phrases read as words. Preserve every requested value, "
                "repeated data label, table cell, axis and number array in the layout and visual_blueprint. "
                "Group related entries into a single layout element. Use #FFFFFF on #102438 or "
                "#121212 on #FFFFFF for the primary text, choosing an appropriate accent. "
                "Keep shared_assets, uses_components and uses_media empty as in the schema. "
                "Think briefly about the key visual relationship, then write a complete valid plan."
            )
            if row["style"] == "rowplan":
                data["messages"][0]["content"] = (
                    "Design an original data-driven animation. Use a short thought about the layout "
                    "then call write once. Use the exact template including all mandatory keys. "
                    "All visible data belong in layout descriptions, including exact text and values. "
                    "Reserve required_texts for the main heading and captions, ten entries maximum."
                )
    elif row.get("style") in ("studio", "implementation", "final-write", "readable", "composition"):
        require(mode in ("scene", "direct"), "Implementation only")
        del data["thinking"]
        data["temperature"] = 0.4
        data["messages"][0]["content"] = COMPACT
        rules = (
            "\n\nUse a single compact composition. Reserve separate rows for labels and headings. "
            "Allow at least one text height of separation. Keep all words fully on canvas, "
            "including during transitions. Animate text with opacity and small offsets. "
            "For TypeScript, use inline interpolation options or an object with 'as const'. "
            "Use export {}; for Shared.tsx. Put every drawing helper in Segment_1.tsx."
        )
        if mode == "direct":
            rules += (
                " Keep every field in the plan schema. The palette must include bg, text_primary "
                "and accent, each #RRGGBB. Leave uses_components, uses_media, reusable_components "
                "and media_assets as empty arrays. Use one segment and one shot."
            )
        else:
            rules += " Keep the input plan exactly as it is. Return only the two TSX files."
        if row["style"] == "final-write":
            rules += (
                " Define helpers with explicit prop types. Use only valid TSX. "
                "Keep each required phrase together in one SVG text element, identical to its specified copy. "
                "Plan spacing for the longest label. Reserve room at the top and bottom. Keep titles and "
                "labels visible in high contrast for their full reading time, ideally two seconds or "
                "more, even when the animation ends. Animate graphics prominently while words are read. "
                "Respect the requested timing. Avoid any fade to a blank frame. Use a consistent type "
                "for every array entry. Prefer typed objects to arrays mixing numbers and strings."
            )
        if row["style"] == "readable":
            from .retry_scene import emphasis

            require(mode == "scene", "Expected a scene")
            rules += emphasis(row["focus"])
        if row["style"] == "composition":
            note = row["layout_note"]
            require(isinstance(note, str) and 0 < len(note) < 800, "Missing placement note")
            rules += " " + note
        data["messages"][1]["content"] += rules + (
            " Think in one sentence and immediately call write. No code in reasoning."
        )
    elif row.get("style") in ("precision", "grid"):
        require(mode == "direct", "Direct completion only")
        del data["thinking"]
        data["temperature"] = 0.4
        data["messages"][0]["content"] = COMPACT
        guide = (
            "Draft a single self-contained shot. Make a complete plan matching the template with "
            "all required keys. Assign palette keys bg, text_primary, accent. Keep backgrounds "
            "high contrast. Include every requested word and graphic in the composition. "
            "Use empty arrays for shared components and media. For Shared.tsx write export {};. "
            "Avoid long chains of interpolations. Keep the original TSX under 100 clear lines with "
            "typed data objects. Plan for text widths and min_read_s before timing the graphics."
        )
        if row["style"] == "grid":
            guide = (
                "Use a precise grid with wide safe margins and distinct nonoverlapping label slots. "
                "Place the main action centrally. Keep required phrases as complete, legible words "
                "for the full stated reading time. Make all plan fields match the given example. "
                "Use exactly one segment, one shot with 2 to 4 beats, and the exact canvas dimensions. "
                "Use valid typed arithmetic and concise SVG. Use simple arrays and repeatable functions. "
                "Retain the client's visual details. No external dependencies."
            )
        data["messages"][1]["content"] += (
            "\\n\\n"
            + guide
            + (" First give one tiny design thought. Now call write. Put all files inside the call.")
        )
    elif row.get("style") == "legible":
        require(mode in {"direct", "scene"}, "Scene files needed")
        del data["thinking"]
        data["temperature"] = 0.4
        data["messages"][0]["content"] = COMPACT
        guide = (
            " Build a central composition animated in distinct beats. Use absolute SVG coordinates, "
            "typed helpers, and short reusable shape functions. Never hide graphics behind the "
            "background or other panels. Use opacity or a small translation on complete text elements. "
            "Avoid all masks and clipping paths. Font size must fit the longest label in its space. "
            "Use dedicated header and footer rows clear of moving objects. Check that the full "
            "length of each required phrase is readable for the requested time. Honor the exact "
            "copy and the requested spatial relationships. The final image must retain the main subject. "
            "Use a very short design thought then start the tool call immediately."
        )
        if mode == "direct":
            guide += (
                " Use all keys in the plan template. Choose a single shot with a small number of beats."
            )
        if row.get("art") == "fault":
            guide += " Draw separate left AND right rock polygons with adjacent matching stripes. After the cut animate the right polygon and its stripe together along the fault."
        if row.get("art") == "concert-ink":
            guide += (
                " Draw the mountains only in the lower third of the composition. In front of "
                "the white mountains, draw two musicians as large BLACK foreground "
                "silhouettes. Show their full bodies, a large hot pink "
                "tuba and a recognizable hot pink electric guitar. Put them in the final SVG group. "
                "Reserve the black sky for three complete lines of text on contrasting strips."
            )
        if row.get("art") == "concert":
            guide += " Place two distinct, unobstructed paper musicians above the ridgeline before the title. Leave enough width on each strip for all letters, and draw the words on top of the strips."
        data["messages"][1]["content"] += "\\n" + guide
    elif row.get("style") == "compact":
        del data["thinking"]
        data["temperature"] = 0.4
        data["messages"][0]["content"] = COMPACT
        data["messages"][1]["content"] += (
            "\n\nThink in one sentence, then call write. Keep all code inside the tool arguments. "
            "Use a concise plan and a complete scene. Do not pre-compose the code in your head."
        )
    else:
        require(not row.get("style"), "Unexpected teacher instruction")
    return data


def request_cost(body):
    require(
        body["model"] == MODEL
        and body["reasoning_effort"] == "low"
        and body.get("thinking", {"type": "enabled"}) == {"type": "enabled"}
        and 200 <= body["max_tokens"] <= 12288,
        "Unexpected request",
    )
    # Bytes dominate the text tokenizer count, with room for native function framing.
    room = len(json.dumps(body, ensure_ascii=False).encode("utf-8")) + 4096
    require(room <= 65536, "Prompt too large")
    return 2 * (room + 4 * body["max_tokens"])


def send(body, hold):
    result = {"status": 0, "kind": "transport", "cost": hold, "uncertain": True}
    try:
        r = requests.post(URL, headers=headers(), json=body, timeout=(18, 450), allow_redirects=False)
        result["status"] = r.status_code
        if r.status_code != 200:
            if 400 <= r.status_code < 500:
                result.update(cost=0, uncertain=False)
            result["kind"] = "http"
            return result, None
        data = r.json()
        charge = estimate(data)
        multiplier = max(price_factor(time.time()), price_factor(data.get("created", time.time())))
        value = charge["micro_cny"] * multiplier
        require(value <= hold, "Usage exceeded reservation")
        result.update(
            kind="complete",
            cost=value,
            uncertain=False,
            usage=charge,
            tariff=multiplier,
            finish=data["choices"][0].get("finish_reason"),
        )
        return result, gzip.compress(r.content, compresslevel=3, mtime=0)
    except requests.RequestException as e:
        result.update(kind=type(e).__name__)
        return result, None
    except (KeyError, TypeError, IndexError, ValueError, OverflowError):
        result.update(kind="invalid_receipt")
        return result, None


def connect(folder):
    db = sqlite3.connect(folder / "receipts.sqlite3", timeout=40)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=FULL")
    db.executescript("""
      CREATE TABLE IF NOT EXISTS calls (
       uid TEXT PRIMARY KEY, queue TEXT NOT NULL, identity TEXT NOT NULL, prompt TEXT NOT NULL,
       started REAL NOT NULL, ended REAL, cost INTEGER NOT NULL, receipt TEXT, response BLOB);
      CREATE INDEX IF NOT EXISTS requests ON calls(prompt);
      CREATE TABLE IF NOT EXISTS balances (time REAL PRIMARY KEY, available INTEGER NOT NULL,
                                              paid_or_reserved INTEGER NOT NULL);
    """)
    return db


def report(db):
    n, c, ok, pending = db.execute(
        "select count(*),coalesce(sum(cost),0),count(response),count(*)-count(ended) from calls"
    ).fetchone()
    return {"calls": n, "paid_or_reserved_cny": round(c / 1e6, 6), "received": ok, "pending": pending}


def run(folder, name, workers, limit, cap):
    require(1 <= workers <= 48 and 0 < cap <= CEILING, "Budget or worker count")
    lock = (folder / "paid.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    path = folder / "queues" / (name + ".jsonl")
    db = connect(folder)
    todo = list(rows(path))
    require(len(todo) == len({r["uid"] for r in todo}), "Duplicate work")
    if limit:
        todo = todo[:limit]
    print(
        json.dumps(
            {"queue": name, "size": len(todo), "sha256": sha(path), "workers": workers, **report(db)}
        ),
        flush=True,
    )
    spent = db.execute("select coalesce(sum(cost),0) from calls").fetchone()[0]
    pending = {}
    stop = ""
    count = 0
    cursor = 0
    refresh = 0
    threshold = 0
    bad = 0
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        while (cursor < len(todo) and not stop) or pending:
            if not stop and (folder / "PAUSE").exists():
                stop = "paused"
            if not stop and cursor < len(todo) and count >= refresh:
                try:
                    actual = balance()
                except (requests.RequestException, ValueError, KeyError):
                    stop = "balance unavailable"
                else:
                    held = sum(k[1] for k in pending.values())
                    # Never expand the original envelope with later top-ups.
                    threshold = min(cap, spent + actual - 10_000)
                    refresh = count + (128 if actual > 8_000_000 else 12)
                    with db:
                        db.execute(
                            "insert into balances values(?,?,?)", (time.time(), actual, spent + held)
                        )
                    print(
                        json.dumps(
                            {"remaining_cny": actual / 1e6, "queue_index": cursor, **report(db)}
                        ),
                        flush=True,
                    )
            while not stop and cursor < len(todo) and len(pending) < workers and count < refresh:
                r = todo[cursor]
                uid = r["uid"]
                obj = payload(r)
                identity = fingerprint(r)
                ph = fingerprint(obj)
                known = db.execute("select identity,prompt from calls where uid=?", (uid,)).fetchone()
                if known:
                    require(known == (identity, ph), "Changed task at an existing request ID")
                    cursor += 1
                    continue
                prior = db.execute("select count(*) from calls where prompt=?", (ph,)).fetchone()[0]
                require(prior == r.get("prior", 0), "Unplanned duplicate request")
                hold = request_cost(obj)
                held = sum(k[1] for k in pending.values())
                if spent + held + hold > threshold:
                    if not pending:
                        stop = "budget"
                    break
                with db:
                    db.execute(
                        "insert into calls(uid,queue,identity,prompt,started,cost) values(?,?,?,?,?,?)",
                        (uid, name, identity, ph, time.time(), hold),
                    )
                pending[pool.submit(send, obj, hold)] = (uid, hold)
                cursor += 1
                count += 1
            if not pending:
                continue
            done, _ = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
            for future in done:
                uid, hold = pending.pop(future)
                receipt, raw = future.result()
                with db:
                    db.execute(
                        "update calls set ended=?,cost=?,receipt=?,response=? where uid=? and ended is null",
                        (time.time(), receipt["cost"], json.dumps(receipt), raw, uid),
                    )
                spent += receipt["cost"]
                bad = bad + 1 if raw is None else 0
                if (
                    receipt["status"] in (400, 401, 402, 403, 404, 429)
                    or bad >= 3
                    or receipt["kind"] == "invalid_receipt"
                ):
                    stop = f"check {receipt['kind']} HTTP {receipt['status']}"
                if cursor <= 12 or not raw or (count - len(pending)) % 25 == 0:
                    print(
                        json.dumps(
                            {
                                "id": uid,
                                "http": receipt["status"],
                                "finish": receipt.get("finish"),
                                "out": receipt.get("usage", {}).get("output"),
                                **report(db),
                            }
                        ),
                        flush=True,
                    )
    print(
        json.dumps({"stop": stop or "complete", "index": cursor, "new": count, **report(db)}),
        flush=True,
    )
    db.close()
    if stop and stop not in ("paused", "budget"):
        raise SystemExit(3)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("name")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--first", type=int)
    p.add_argument("--cap-cny", type=Decimal, required=True)
    args = p.parse_args()
    run(args.folder, args.name, args.workers, args.first, int(args.cap_cny * 1_000_000))
