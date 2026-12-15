"""Check a tasks.jsonl written for the prompt pool against SPEC.md, and write check_report.md next to it.

    python3 seed_sources/prompt_pool/check_tasks_v4.py seed_sources/prompt_pool/iterations/v1_first_batch/tasks.jsonl

Hard failures (the task must be fixed or dropped): schema, canvas, detail label, style leak for cue none/mood, too much
on-screen text for the duration, banned terms, real brand names, links, near-duplicate of another task, overlap with an
eval-only benchmark prompt. Warnings: other style-cue mismatches. Also prints quota tallies against SPEC.md section 2.
Writes check_fails.json (task_id -> reasons) next to the report.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import tempfile
import zipfile
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pool_io import write_text_atomic
from duration_rules import normal_video_frames, full_spec_limits, BUCKETS, LONG_DETAIL_CAP, duration_bucket, min_timed_blocks, sentences_or_items

ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "seed_sources" / "crawl_v1" / "scripts" / "a7_scripts"))
import label  # noqa: E402  (our own labelling rules from crawl_v1: detail(), style_cue())

EVAL_DIR = ROOT / "work" / "refs" / "crawl_v2" / "b9_docs_assets_eval" / "eval_prompts"
CANVAS = {"16:9": (1920, 1080), "9:16": (1080, 1920), "1:1": (1080, 1080)}
CJK = re.compile(r"[㐀-鿿]")
QUOTED = re.compile(r"“([^”]{1,300})”|\"([^\"]{1,300})\"|‘([^’]{1,200})’|「([^」]{1,200})」|(?<![A-Za-z0-9])'([A-Za-z][^'\n]{1,199})'(?![A-Za-z])")
BANNED = re.compile(r"\b3d\b|three[- ]dimensional|voice[- ]?over|narrat(?:ion|or)\b|soundtrack|background music|sound effects?|"
                    r"\baudio (?:track|narration|clip)|with audio|add(?:ing)? audio|"
                    r"\bstock footage\b|live[- ]action|photo-?realistic|real photos?|stock video|\bVR\b|配音|旁白|背景音乐|音效|实拍", re.I)
# recognisable characters, games and franchises (also when only described: a yellow chomper in a maze is Pac-Man)
IP = re.compile(r"\b(Pac-?Man|PAC-MAN|Mario|Luigi|Sonic the|Tetris|Pikachu|Mickey|Hello Kitty|Batman|Superman|Spider-?Man|Star Wars|"
                r"Harry Potter|Minions|SpongeBob|Doraemon|Naruto|One Piece|Zelda|Space Invaders|Angry Birds|Among Us|Snoopy|Simpsons|"
                r"Shrek|Barbie|Transformers|Godzilla|Kirby|Donkey Kong|Street Fighter|Mortal Kombat|Roblox)\b|(?i:chomp\w*[^.]{0,80}\bmaze)")
HEX = re.compile(r"#[0-9A-Fa-f]{6}\b")
ASSET_LIB = {json.loads(l)["file"] for l in (HERE / "assets" / "assets.jsonl").read_text().splitlines() if l.strip()} \
    if (HERE / "assets" / "assets.jsonl").exists() else set()
ASSET_WORDS = re.compile(r"\bthe \w+ (?:icon|picture|photo|drawing|sprite|print|map|texture|pattern|illustration)s?\b|attached|provided|supplied|included|given|these|this (?:photo|icon|map|image|logo|screenshot)|\bmy |\buse |using |our (?:logo|photos?|screenshots?|icons?|illustrations?|map)|"
                         r"the (?:logo|photos?|images?|screenshots?|icons?|emoji|illustrations?|characters?|map|texture|pattern)s?\b|附件|提供的", re.I)
def _pack_grams():   # v22: only runs with at least 3 non-common words count (plain motion phrases are skipped at match time)
    f = HERE / "assets" / "asset_packs.jsonl"
    out = set()
    if f.exists():
        for line in f.read_text().splitlines():
            if line.strip():
                w = re.findall(r"[a-z0-9]+", (json.loads(line).get("idea") or "").lower())
                out |= {" ".join(w[i:i + 5]) for i in range(max(0, len(w) - 4))}
    return out


def _hint_grams():
    f = HERE / "style_variants.json"
    if not f.exists():
        return set()
    d = json.loads(f.read_text()); out = set()
    for k, v in d.items():
        if k.isdigit():
            for x in (v.get("variants") or []) + (v.get("palette_directions") or []):
                for txt in (x.get("what"), x.get("note"), x.get("hues")):
                    w = re.findall(r"[a-z0-9]+|[\u3400-\u9fff]", (txt or "").lower())
                    out |= {" ".join(w[i:i + 6]) for i in range(max(0, len(w) - 5))}
    return out
HINT_GRAMS = _hint_grams() | _pack_grams()     # v10: pack ideas count as hint text too (review v8)      # v8: six-word runs of style_variants.json text must not appear in prompts (review v6)
LOOK_WORDS = re.compile(r"\bscribbl|\bscrawl|\bdoodl|\bsketch(?:y|ed)\b|\bbrush ?strokes?\b|\blots of (?:white )?space\b|\b(?:white|negative) space\b|\bflush (?:left|right)\b|\bchalk(?:y|board)\b|\bin chalk\b|"   # v46 (review v42); v52: chalk as rock is content
                        r"runs? off the screen|one continuous line|\bcarved\b|like a (?:train|bus) timetable|\b(?:out of|from) black\b|\bthin lines?\b|\bin big letters\b|\bfine and detailed\b|\b(?:black|white|dark|light|cream|navy|pastel)\s+(?:screen|background|ground|page|text|type|letters)\b|\bno (?:navy|purple|glow|neon|glass)\b|\bin outline\b|strict grid|hard shadows?|drop shadows?|\blike an? (?:old|vintage|retro)\b|fills? the frame|\bmonochrome\b|\bpastel\b|\bgradient\b|\bglow(?:ing|s)?\b|\bserif\b|\bsans\b", re.I)
STRUCT_LABEL = re.compile(r"(?m)^\s*(?:Tokens|Look|Style|Palette|Colou?rs?|Specs?)\s*:|\b(?:The problem|The solution|The reveal|The comparison|The cause|The effect|The payoff)\s*:", re.I)
COMMON_RUN = set("a an the of in on at to and or with for from by as is are it its this that then into onto over under middle centre center top bottom left right side one two three each every all some more".split())
COMMON = set(("monday tuesday wednesday thursday friday saturday sunday january february march april may june july august september october november december world bank china india japan germany france brazil canada mexico italy spain russia africa europe asia america australia kenya nigeria egypt " + "look clients play live start next back home menu shop sale new now open today tonight free order join watch learn more stop go yes no hello welcome thanks score level win lose").split())
GENERIC_STYLE = {"whiteboard", "flat", "minimal", "minimalist", "minimalism", "editorial", "magazine", "neon", "retro", "vintage", "cartoon",
                 "sketch", "sketchy", "sketched", "doodle", "comic", "glitch", "80s", "aurora", "isometric", "wireframe", "terminal", "kawaii"}
NUMW = r"(?:\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|twelve|fifteen|twenty|thirty)"
DUR_OPEN = re.compile(r"\s*(?:(?:an?|the|one|my|our)\s+)?(?:(?:seamless|short|quick|simple|looping|tiny|little)\s+)?" + NUMW.replace(r"\d+", r"\d{1,2}") + r"(?!\d)\s*[- ]?\s*(?:s|sec|secs|second|seconds)\b(?!\w)"
                      r"|\s*(?:做|来|要)?(?:一[个段条])?\s*(?:\d+|[一二三四五六七八九十两]+)\s*秒", re.I)     # v5: Chinese openings too (review v2)
CUT_WORDS = re.compile(r"\bfades?\b|dissolve|\bsweeps?\b|changes at once|\bzoom|\bpans?\b|pull(?:s|ing)? back|push(?:es|ing)? in|dolly|camera|whip|match cut|\bcut(?:s|ting)? (?:to|away)|\bthen\b|\bnext\b|switch|transition|\bscene|\bshot\b|after that|wipe|"
                       r"slides? (?:to|over|into)|moves? (?:on )?to|followed by|finally|\bends? (?:on|with)|\bopens? (?:on|with)|"
                       r"\b(?:first|second|third|last)\b|\d+\s*[-–]\s*\d+\s*s|然后|接着|随后|最后|转场|切到|第[一二三四五]", re.I)
# v6: also "15 seconds, 1080x1920" and "8 seconds, 16:9" (audit v1)
SPEC_HEADER2 = re.compile(r"(?:^|[.:\n]\s*)\d+\s*(?:s|sec|secs|seconds)\s*,\s*(?:\d{3,4}\s*[x×]\s*\d{3,4}|16:9|9:16|1:1|vertical|square|horizontal)", re.I)
# the formula sentence "Vertical, 12 seconds." anywhere in a brief (review v2: one writer used it in nearly every brief)
SPEC_HEADER = re.compile(r"(?:^|[.:\n]\s*)(?:16:9|9:16|1:1|vertical|horizontal|square|landscape|portrait)\s*,\s*\d+\s*(?:s|sec|secs|seconds)\b", re.I)
SHOT_COUNT = re.compile(r"\b(?:\d+|two|three|four|five|six|seven|eight)\s*[- ]?(?:(?:quick|short|simple|separate|distinct|little|fast|brief)\s+)?"
                        r"(?:shots?|scenes?|beats?)\b", re.I)      # v6: also "six quick scenes" (audit v1)
SHOT_COUNT2 = re.compile(r"\b(?:\d+|two|three|four|five|six|seven|eight)\s+(?:[\w-]+\s+)?pictures\b|\b(?:one|a single)\s+(?:continuous|unbroken|single)\s+(?:shot|take)\b|\b(?:two|three|four|five)\s+(?:short\s+|quick\s+|little\s+)?moments\b", re.I)
PROSE_SEQ = re.compile(r"\b(?:first|once|by the end|afterwards|later|meanwhile|as soon as|to close|to finish|in the middle|halfway|"
                       r"at the start|at the close|closing (?:shot|frame|card|line)|last(?:ly)?|before (?:it|that|the)|after (?:it|that|the|a)|"
                       r"opens? (?:on|with)|begins? (?:on|with)|starts? (?:on|with)|ends? (?:on|with)|closes? (?:on|with)|until|when (?:it|the|that)|from there|by then)\b", re.I)   # v36; v41 more prose order words (revisers v39)
HINT_LABEL = re.compile(r"\bfor a comparison\b|\bcharacter story\b|\bdata story\b|\bproblem[- ]and[- ]solution\b|\bshape[- ]morph\b|\bhard cut\b|\bframes? per pose\b|\bon (?:ones|twos|threes)\b|\bmatch[- ]cuts?\b|\bproblem first\b|\bsmash[- ]cut\b|\bwhip[- ]pan\b|\bcross-?dissolve\b|\b[JL]-cut\b|\bproblem[- ]solution\b|\bcause[- ]and[- ]effect structure\b", re.I)   # v32 (review v28)   # v30 (review v26)
WORD_INK = {"white": "#FFFFFF", "black": "#000000", "cream": "#F5F0E1", "off-white": "#F4F4F0"}
COLOUR_WORD = {"teal": "#008080", "red": "#D62828", "orange": "#F77F00", "tangerine": "#F28500", "yellow": "#FFD60A", "green": "#2A9D8F",
               "blue": "#1D4ED8", "navy": "#1F2A44", "purple": "#6D28D9", "pink": "#F472B6", "coral": "#FF6F59", "mint": "#B8F2E6",
               "peach": "#FFCBA4", "apricot": "#FBCEB1", "sky blue": "#87CEEB", "lilac": "#C8A2C8", "mustard": "#E1AD01", "olive": "#708238"}
PAIR_HEX_WORD = re.compile(r"(#[0-9A-Fa-f]{6})\s+(?:text|type|lettering|letters|words|labels?|captions?|titles?)?\s*(?:on|over|against)\s+(?:an?\s+|the\s+)?(sky blue|teal|red|orange|tangerine|yellow|green|blue|navy|purple|pink|coral|mint|peach|apricot|lilac|mustard|olive)\b", re.I)   # v48 (writer v46)
NAMED_GROUND = {"kraft": "#C9A878", "newsprint": "#E8E4D8", "manila": "#E7C98F", "navy": "#1F2A44", "charcoal": "#333333", "parchment": "#EFE2C2"}   # v46: nominal hex for named grounds (reviser v45)
PAIR_NAMED = re.compile(r"(#[0-9A-Fa-f]{6}|white|black|cream)\s+(?:text|type|lettering|letters|words|labels?|captions?|titles?|headlines?)\s+(?:on|over|against)\s+(?:an?\s+|the\s+)?(kraft|newsprint|manila|navy|charcoal|parchment)\b", re.I)
PAIR_WORD = re.compile(r"\b(white|black|cream|off-white)\s+(?:text|type|lettering|letters|words|numbers|labels?|captions?|titles?|headlines?|copy)\s+"
                       r"(?:on|over|against)\s+(?:an?\s+|the\s+)?(?:[\w-]+\s+){0,3}?\(?(#[0-9A-Fa-f]{6})", re.I)   # v30: word colour on a hex ground
BLANKET = re.compile(r"\b(?:all|every|each)\s+(?:the\s+)?(?:text|type|lettering|labels?|words|copy)\s+(?:is\s+|in\s+|stays\s+|set\s+in\s+)?(?:an?\s+)?(?:[\w-]+\s+)?(#[0-9A-Fa-f]{6}|white|black|cream|off-white)\b"
                     r"|\b(#[0-9A-Fa-f]{6}|white|black|cream|off-white)\s+(?:for|on)\s+(?:all|every)\s+(?:the\s+)?(?:text|type|lettering|labels?|words)", re.I)
GROUND_HEX = re.compile(r"(#[0-9A-Fa-f]{6})\s+(?:background|ground|field|band|panel|slab|tile|card|block|bar|stripe|sky|wall|banner)s?\b"
                        r"|\b(?:background|ground|field|band|panel|slab|tile|card|block|banner)s?\s+(?:of\s+|in\s+|is\s+)?(#[0-9A-Fa-f]{6})", re.I)
# a pair counts only when the first colour is plainly text: "#fff on #000" or "#fff text on #000" (writer v2: "#hex shapes on
# #hex ground" is not text)
PAIR_ON = re.compile(r"(?<!, )(?<!,)(#[0-9A-Fa-f]{6})\s+(?:(?:text|type|lettering|letters|words|font|copy|headlines?|titles?|labels?|numbers?|captions?)\s+)?"
                     r"on\s+(?:an?\s+)?(#[0-9A-Fa-f]{6})\b", re.I)
PAIR_ROLE = re.compile(r"(#[0-9A-Fa-f]{6})\b\s*(?:\(|,)?\s*(text|type|lettering|letters|words|font|copy|headline|title|background|bg|ground|backdrop|field|sheet|page|panel)\b", re.I)


def luminance(h: str) -> float:
    def ch(v: int) -> float:
        c = v / 255
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (int(h[i:i + 2], 16) for i in (1, 3, 5))
    return 0.2126 * ch(r) + 0.7152 * ch(g) + 0.0722 * ch(b)


def contrast(a: str, b: str) -> float:
    la, lb = sorted((luminance(a), luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def colour_pairs(prompt: str) -> list[tuple[str, str]]:
    """Text/background hex pairs stated in the prompt: '#fff on #000', or one hex named as text and one as background."""
    pairs = [(f.upper(), b.upper()) for f, b in PAIR_ON.findall(prompt)]
    roles = PAIR_ROLE.findall(prompt)
    fgs = [h.upper() for h, r in roles if r.lower() not in ("background", "bg", "ground", "backdrop", "field", "sheet", "page", "panel")]
    bgs = [h.upper() for h, r in roles if r.lower() in ("background", "bg", "ground", "backdrop", "field", "sheet", "page", "panel")]
    pairs += [(f, b) for f in fgs for b in bgs]
    pairs += [(WORD_INK[w.lower()], b.upper()) for w, b in PAIR_WORD.findall(prompt)]
    pairs += [(WORD_INK.get(f.lower(), f).upper(), NAMED_GROUND[g.lower()]) for f, g in PAIR_NAMED.findall(prompt)]
    pairs += [(f.upper(), COLOUR_WORD[g.lower()]) for f, g in PAIR_HEX_WORD.findall(prompt)]
    # v38 (review v34): a blanket text colour ("all text #111111", "white for all text") is paired with every named ground
    blanket = [(WORD_INK.get(x.lower(), x).upper()) for g in BLANKET.findall(prompt) for x in g if x]
    grounds = bgs + [x.upper() for g in GROUND_HEX.findall(prompt) for x in g if x]
    pairs += [(f, b) for f in blanket for b in grounds if f != b]
    return list(dict.fromkeys(pairs))


def lab(h: str) -> tuple[float, float, float]:
    def lin(v):
        c = v / 255
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (lin(int(h[i:i + 2], 16)) for i in (1, 3, 5))
    x, y, z = (r * .4124 + g * .3576 + b * .1805) / .95047, r * .2126 + g * .7152 + b * .0722, (r * .0193 + g * .1192 + b * .9505) / 1.08883
    f = lambda t: t ** (1 / 3) if t > 0.008856 else 7.787 * t + 16 / 116
    fx, fy, fz = f(x), f(y), f(z)
    return 116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)


def delta_e(a: str, b: str) -> float:
    la, lb = lab(a), lab(b)
    return sum((p - q) ** 2 for p, q in zip(la, lb)) ** 0.5


def is_cream(h: str) -> bool:
    r, g, b = (int(h[i:i + 2], 16) for i in (1, 3, 5))
    return min(r, g, b) >= 215 and r - b >= 10


def is_grey(h: str) -> bool:
    r, g, b = (int(h[i:i + 2], 16) for i in (1, 3, 5))
    return max(r, g, b) - min(r, g, b) <= 12
BRANDS = re.compile(r"\b(Apple(?! (?:crisps?|pie|juice|tree|orchard|cider))|iPhone|iPad|Google|Android|Microsoft|Windows|Amazon|Netflix|Spotify|Nike|Adidas|Puma|Coca-Cola|Coke|Pepsi|Samsung|"
                    r"Tesla|Facebook|Instagram|TikTok|YouTube|Twitter|McDonald'?s|Starbucks|Disney|Marvel|Pixar|NBA|NFL|MLB|NHL|FIFA|UEFA|"
                    r"Premier League|Olympics?|ESPN|Red Bull|Uber|Airbnb|Slack|Notion|Figma|Stripe|OpenAI|ChatGPT|Anthropic|Claude|Gemini|"
                    r"Nvidia|Intel|AMD|Sony|PlayStation|Xbox|Nintendo|Pok[eé]mon|Minecraft|Fortnite|Valorant|League of Legends|Twitch|Discord|"
                    r"LinkedIn|WhatsApp|WeChat|Alibaba|Tencent|Huawei|Xiaomi|BMW|Mercedes|Ferrari|Toyota|Honda|LEGO|IKEA|Zara|Gucci|"
                    r"Louis Vuitton|Chanel|Rolex|Visa|Mastercard|PayPal|Shopify|Canva|Adobe|Photoshop|After Effects|Duolingo|Linear|Vercel)\b")
DETAILS = ["one_line", "short_brief", "structured_brief", "full_spec"]
TARGET = {"video_type": {1: 12, 2: 12, 3: 13, 4: 12, 5: 9, 6: 10, 7: 7, 8: 9, 9: 5, 10: 4, 11: 7},
          "detail": {"one_line": 25, "short_brief": 35, "structured_brief": 25, "full_spec": 15},
          "style_cue": {"none": 30, "mood": 25, "named_style": 15, "reference": 10, "tokens": 20},
          "aspect": {"16:9": 55, "9:16": 30, "1:1": 15}}


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+|[㐀-鿿]", text.lower())


def _nocredit(text: str) -> str:
    """v62: required source credits ("Source: ...", "via Our World in Data") are not phrasing reuse (writer v60)."""
    return re.sub(r"[\"“]?Source:[^\"”\n]{0,80}[\"”]?|World Bank WDI, via Our World in Data", " ", text)


def shingles(text: str, k: int) -> set:
    w = words(text)
    return {" ".join(w[i:i + k]) for i in range(max(0, len(w) - k + 1))}


def eval_texts() -> list[str]:
    out = []

    def walk(x):
        if isinstance(x, str):
            if len(words(x)) >= 8:
                out.append(x)
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    if not EVAL_DIR.exists():
        return out
    for f in EVAL_DIR.rglob("*"):
        if not f.is_file() or f.name.upper().startswith(("README", "LICENSE")) or f.stat().st_size > 30_000_000:
            continue
        try:
            if f.suffix == ".jsonl":
                for line in f.read_text(errors="ignore").splitlines():
                    if line.strip():
                        try:
                            walk(json.loads(line))
                        except json.JSONDecodeError:
                            pass
            elif f.suffix == ".json":
                walk(json.loads(f.read_text(errors="ignore")))
            elif f.suffix in (".txt", ".tsv", ".csv"):
                for line in f.read_text(errors="ignore").splitlines():
                    for cell in re.split(r"\t|\",\"", line):
                        if len(words(cell)) >= 8:
                            out.append(cell)
        except (json.JSONDecodeError, UnicodeDecodeError, OSError):
            continue
    return out


LONG_QUOTED = re.compile(QUOTED.pattern.replace("{1,300}", "+").replace("{1,200}", "+").replace("{1,199}", "*"))


def screen_text_seconds(prompt: str, long=False) -> float:
    texts = list(dict.fromkeys(next(g for g in m.groups() if g) for m in (LONG_QUOTED if long else QUOTED).finditer(prompt)))   # each text once
    texts = [t for t in texts if not re.match(r"\s*(?:Source|Data|Sources|来源|数据来源)\s*[:：]", t, re.I) or len(t) > 60]   # v82: a short credit line is not read (writers v76-v80)
    cjk = sum(len(CJK.findall(t)) for t in texts)
    other = sum(len(re.sub(r"\s", "", CJK.sub("", t))) for t in texts)
    return cjk / 9 + other / 20


# v4 cache: independent pickle members keep the two large exact-string indexes
# out of RAM at the same time. Single postings are integers, not one-item sets.
# Bump this version whenever a cached transformation changes.
CACHE_VERSION = 1
PREMISE_STOP = {"the", "a", "an", "and", "of", "to", "in", "on", "with", "for", "at", "it", "is", "as", "by", "from", "that", "then"}
MOTION = set("left right top bottom middle centre center slides slide fades fade pops pop appears appear moves move zooms zoom "
             "screen frame text title line lines card cards logo shot shots scene scenes second seconds small large big soft "
             "slowly quickly then next first last each every one two three after before while into onto over under across "
             "with from that this their there where which when your our make need want please show showing would like world bank source million data".split())


def content_words(x):
    return [w for w in re.findall(r"[a-z]{4,}", x.lower()) if w not in MOTION and w not in PREMISE_STOP]


def palette(t):
    return [h.upper() for h in dict.fromkeys(HEX.findall(t.get("prompt", ""))) if not is_grey(h)]


class PoolCache:
    """Local, trusted pickle cache; atomic publish also permits concurrent readers."""
    def __init__(self, pool_path):
        stat = pool_path.stat() if pool_path.exists() else None
        key = (CACHE_VERSION, stat.st_mtime_ns, stat.st_size) if stat else (CACHE_VERSION, 0, 0)
        directory = HERE / ".cache"
        directory.mkdir(exist_ok=True)
        self.path = directory / ("checker-v4-%s-%s-%s.pkl" % key)
        try:
            with zipfile.ZipFile(self.path) as z:
                if set(z.namelist()) == {"pool", "sh5", "idx8", "tfidf", "palettes"}:
                    return
        except (OSError, zipfile.BadZipFile):
            pass
        pool = []
        if stat:
            with pool_path.open() as f:
                pool = [json.loads(line) for line in f if line.strip()]
        fd, tmp = tempfile.mkstemp(prefix="checker-v4-", suffix=".tmp", dir=directory)
        os.close(fd)
        try:
            with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
                def save(name, value):
                    with z.open(name, "w", force_zip64=True) as f:
                        pickle.dump(value, f, protocol=pickle.HIGHEST_PROTOCOL)
                save("pool", pool)
                save("sh5", [tuple(shingles(t.get("prompt", ""), 5)) for t in pool])
                index = {}
                for i, t in enumerate(pool):
                    for g in shingles(_nocredit(t.get("prompt", "")), 8):
                        old = index.get(g)
                        if old is None:
                            index[g] = i
                        elif isinstance(old, int):
                            index[g] = [old, i]
                        else:
                            old.append(i)
                save("idx8", index)
                del index
                docs = {t["task_id"]: content_words(t.get("prompt", "")) for t in pool}
                save("tfidf", (docs, Counter(w for ws in docs.values() for w in set(ws))))
                del docs
                save("palettes", [(t["task_id"], palette(t)) for t in pool])
            # Do not publish a snapshot under a stale key if the source changed.
            after = pool_path.stat() if pool_path.exists() else None
            actual = (after.st_mtime_ns, after.st_size) if after else (0, 0)
            if actual != key[1:]:
                raise RuntimeError("pool.jsonl changed while building the cache; rerun the checker")
            os.replace(tmp, self.path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    def load(self, name):
        with zipfile.ZipFile(self.path) as z, z.open(name) as f:
            return pickle.load(f)


# Quoted screen content is not evidence of a repeated writing frame. Preserve a
# boundary instead of joining words on either side of a removed quotation.
def unquoted(x):
    return QUOTED.sub(" | ", HEX.sub(" | ", x))


def stem(z):
    # Silent-e verbs otherwise split "fade" / "fades" / "fading".
    if re.fullmatch(r"fad(?:e|es|ed|ing)", z):
        return "fade"
    for suf in ("ings", "ing", "ies", "ed", "es", "s", "ly"):
        if len(z) > len(suf) + 3 and z.endswith(suf):
            return z[:-len(suf)]
    return z


STOP_WORDS = set("the a an and of to in on with for from at by as is are it its this that then into onto over each one two three "
                 "i d m s t re ve ll we my our you your want need show shows showing every their there where which when about between through again only".split())
GENERIC_WORDS = set("black white grey gray left right centre center middle top bottom screen line lines ground background text title words "
                    "back front side corner edge half whole first last second third ffffff above below beside along under underneath "
                    "vertical horizontal portrait landscape label labels labelled letter letters lettering column columns outline outlines "
                    "space colour color colours colors off small large little big single piece number numbers panel panels round rounded mark marks marked".split()) | set(COLOUR_WORD)
GENERIC_STEMS = {stem(w) for w in GENERIC_WORDS}
# Short hint words must still be countable under the separate verbatim rule.
SHORT_HINT_WORDS = {"fade", "zoom", "grow", "hold", "mask", "wipe", "cut", "pan"}


def hint_grams(x):
    result = set()
    for clause in re.split(r"[|.!?;:,\n]", unquoted(x).lower()):
        raw = re.findall(r"[a-z]+(?:['’][a-z]+)?|\d+(?:\.\d+)?", clause)
        result.update(stem(w) for w in raw if (len(w) >= 5 or w in SHORT_HINT_WORDS) and w not in STOP_WORDS and w != "while" and w.isalpha())
        # True adjacent pairs, including short function words, at every position.
        result.update(f"{stem(a)} {stem(b)}" for a, b in zip(raw, raw[1:])
                      if a.isalpha() and b.isalpha() and not (a in STOP_WORDS and b in STOP_WORDS))
    return result


# Narrow phrase families capture grammatical variation without grouping unrelated
# motion verbs (e.g. "grow" alone is not necessarily "grows out of a dot").
HINT_FAMILIES = {
    "grows out of/from a dot/point": ("entrance_hint", r"growth", re.compile(
        r"\b(?:grows?|growing|swells?|opens?|spreads?)\s+(?:out\s+(?:of|from)|from)\s+(?:a\s+)?(?:(?:single|small|tiny)\s+)?(?:[a-z-]+\s+)?(?:dots?|points?)\b", re.I)),
    "Everything (stops and) holds/stays still": ("ending_hint", r"hold", re.compile(
        r"\beverything\s+(?:stops\s+and\s+)?(?:holds?(?:\s+still)?|stays?\s+still)\b", re.I)),
    "becomes / stays exactly where it is / keeps its position / while the": ("transition_hint", r"match cut", re.compile(
        r"\b(?:stays?|remains?|sits?)\s+(?:exactly\s+)?where\s+(?:it\s+(?:is|was)|they\s+(?:are|were))\b|\bkeeps?\s+(?:its|their|the same)\s+(?:exact\s+)?position\b|\bbecomes?\b|\bwhile the\b", re.I)),
}


def hint_word_warnings(tasks, pool, groups, warns, shape_lines):
    grams = {t["task_id"]: hint_grams(t.get("prompt", "")) for t in tasks}
    itn = lambda t: int((re.match(r"v(\d+)", (t.get("meta") or {}).get("iteration") or "") or [0, 0])[1])
    last3 = sorted({itn(t) for t in pool})[-3:]
    recent = [t for t in pool if itn(t) in last3] or pool[::3]
    recent_df = Counter(g for t in recent for g in hint_grams(t.get("prompt", "")))
    recent_n = max(1, len(recent))
    all_counts = Counter(g for gs in grams.values() for g in gs)
    prompts = {t["task_id"]: unquoted(t.get("prompt", "")) for t in tasks}
    detail_of = {t["task_id"]: (t.get("meta") or {}).get("detail") for t in tasks}
    for (gk, gv), ids in groups.items():
        if gk in ("cue", "detail") or len(ids) < 4:
            continue
        ids = list(dict.fromkeys(ids))
        inside = Counter(g for i in ids for g in grams[i])
        out_n = len(grams) - len(ids)
        id_set = set(ids)
        weights = Counter(detail_of[i] for i in ids)
        outside_details = Counter(detail_of[i] for i in grams if i not in id_set)
        outside_grams = Counter((detail_of[i], g) for i, gs in grams.items() if i not in id_set for g in gs)
        own = {stem(w)[:4] for w in re.findall(r"[a-z]{3,}", str(gv).lower()) if w not in STOP_WORDS | GENERIC_WORDS}
        hits = []
        for g, count in inside.items():
            tokens = g.split()
            if all(w in GENERIC_STEMS or w in STOP_WORDS for w in tokens):
                continue
            verbatim = any(w[:4] in own for w in tokens)
            share = count / len(ids)
            if verbatim:
                passes = len(ids) >= 5 and share >= .60
            else:
                out_count = all_counts[g] - count
                passes = count >= 4 and share >= .35 and (not out_n or share >= 4 * max(out_count / out_n, .5 / out_n))
                # Full specs have many more opportunities to use ordinary words.
                # Compare like detail levels as well as the whole batch, avoiding
                # false associations caused solely by prompt length.
                comparable_share = sum(weight / len(ids) * outside_grams[detail, g] / outside_details[detail]
                                       for detail, weight in weights.items() if outside_details[detail])
                passes = passes and share >= 4 * comparable_share
            if passes:
                hits.append((g, count, verbatim, {i for i in ids if g in grams[i]}))
        # Collapse a word and pairs that identify exactly the same tasks. Prefer
        # the more readable pair; never cap the number of distinct findings.
        distinct = []
        for hit in sorted(hits, key=lambda h: (-len(h[0].split()), h[0])):
            if not any(hit[2:] == other[2:] and set(hit[0].split()) <= set(other[0].split()) for other in distinct):
                distinct.append(hit)
        for g, count, verbatim, matched in distinct:
            kind = "hint word verbatim" if verbatim else "stock wording"
            shape_lines.append(f"{gk}={str(gv)[:25]}: {kind} '{g}' in {count} of {len(ids)}")
            for i in ids:
                if i in matched:
                    warns[i].append(f"{kind} '{g}' for {gk} '{str(gv)[:25]}': {count} of {len(ids)} such tasks use it")
                    if recent_df[g] / recent_n > .03:
                        warns[i].append(f"'{g}' for {gk}: also common in recent batches ({recent_df[g]} of {len(recent)})")
        for name, (key, value, pattern) in HINT_FAMILIES.items():
            if gk != key or not re.search(value, str(gv), re.I):
                continue
            matched = [i for i in ids if pattern.search(prompts[i])]
            outside = sum(bool(pattern.search(p)) for i, p in prompts.items() if i not in id_set)
            if len(matched) >= 4 and len(matched) / len(ids) >= .35 and (not out_n or len(matched) / len(ids) >= 4 * max(outside / out_n, .5 / out_n)):
                shape_lines.append(f"{gk}={str(gv)[:25]}: phrase family '{name}' in {len(matched)} of {len(ids)}")
                recent_count = sum(bool(pattern.search(unquoted(t.get('prompt', '')))) for t in recent)
                for i in matched:
                    warns[i].append(f"stock phrase family '{name}' for {gk}: {len(matched)} of {len(ids)} such tasks use it")
                    if recent_count / recent_n > .03:
                        warns[i].append(f"'{name}' for {gk}: also common in recent batches ({recent_count} of {len(recent)})")


MOOD_FRAME = re.compile(
    r"\bis (?:what (?:I['’]m aiming for|I want)|the (?:tone|mood|feel)\b|how\b[^.!?\n]{0,65}\b(?:I|we|our)\b)"
    r"|\bthat['’]s (?:what|how) I want\b|\bthe (?:vibe|energy)\b[^.!?\n]{0,80}\bis\b"
    r"|\bit (?:needs to|should) come across\b|(?:^|[.!?]\s+)(?:Pure|Giddy)\s+[a-z -]{2,45}\b(?:energy|mischief)\b", re.I)
FORUM_PIVOT = re.compile(r"\bhere['’]s the behavio[u]?r\b|\bshow me\b|\bpicture this\b|\ban animation of how it should\b", re.I)
REFERENCE_LIKE = re.compile(r"\blike (?:a|an|the)\b", re.I)
STYLE_CONTEXT = re.compile(
    r"\b(?:style|design|look|typograph\w*|illustration|lineart|line art|risograph|memphis|bauhaus|constructivism|"
    r"gradients?|minimalis[tm]\w*|paper cut[- ]out|acid graphics|deco|poster|zine|magazine|journal|label|diorama|sleeve|hud)\b", re.I)


def style_gloss(x):
    # Hex values are feature details; quoted screen text remains a boundary.
    plain = QUOTED.sub(" | ", HEX.sub(" HEX ", x))
    for sentence in re.split(r"(?<!\d)[.!?](?!\d)|\n", plain):
        for colon in re.finditer(":", sentence):
            before = sentence[:colon.start()].rsplit(":", 1)[-1].rsplit("|", 1)[-1]
            after = sentence[colon.end():].split(":", 1)[0].split("|", 1)[0]
            # A shot heading, screen-text list or forum problem is not a gloss.
            if not (STYLE_CONTEXT.search(before[-110:]) or REFERENCE_LIKE.search(before[-110:])
                    or any(pattern.search(before[-110:]) for pattern, _ in label.NAMED_RE)):
                continue
            after = re.sub(r"\bover and over\b|\bback and forth\b", "repeatedly", after, flags=re.I)
            items = re.split(r",\s*(?:and\s+)?|\s+and\s+", after.strip())
            if len([part for part in items if re.search(r"[a-z]", part, re.I)]) >= 3:
                return True
    return False


NUMBER_VALUES = dict(zip("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty".split(), list(range(21)) + [30, 40, 50, 60]))
NUMBER = r"(?:\d+(?:\.\d+)?|" + "|".join(NUMBER_VALUES) + r")"
UNIT = r"(?:seconds?|secs?|s)\b"


def number(x):
    return NUMBER_VALUES[x.lower()] if x.lower() in NUMBER_VALUES else float(x)


# Names in the current source vocabulary that also occur in ordinary short requests.
COMMON_SHORT_BRANDS = set("arc bolt bot dub grok hype lark mac meta muse pond ramp rive sol uber whop wise".split())


# v106 (main session): source names made only of ordinary dictionary words ("Computer", "Linear", "Deep Research") are
# matched case-sensitively and not at the start of a sentence, so "the cursor clicks" or "a linear ramp" does not fail.
try:
    _DICT_WORDS = {w.strip().lower() for w in open("/usr/share/dict/words", encoding="utf-8", errors="ignore")}
except OSError:
    _DICT_WORDS = set()
_DICT_WORDS |= set("ai ad hub tech".split())


def source_name_hit(name, text, *, strict=False):
    if not name or (not strict and name.casefold() in COMMON_SHORT_BRANDS):
        return False
    ordinary = not strict and all(w in _DICT_WORDS for w in re.findall(r"[a-z]+", name.lower())) and re.fullmatch(r"[A-Za-z ]+", name)
    if not ordinary:
        return bool(re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", text, re.I))
    for mm in re.finditer(r"(?<!\w)" + re.escape(name) + r"(?!\w)", text):
        before = text[:mm.start()].rstrip()
        if before and before[-1] not in ".!?:\n\"'“‘(-–—•*":
            return True
    return False


def normalise_times(text):
    """Convert clock times and compound minutes to seconds before parsing ranges."""
    text = re.sub(r"\b(?:16:9|9:16|1:1)\b", "aspect", text)
    text = re.sub(r"\b(\d+):([0-5]\d)\b", lambda m: f"{int(m[1])*60 + int(m[2])}s", text)
    return re.sub(r"\b(\d+)\s*(?:minutes?|mins?|m)\s*(?:and\s+)?(\d+)\s*(?:seconds?|secs?|s)\b",
                  lambda m: f"{int(m[1])*60 + int(m[2])}s", text, flags=re.I)


SECONDS_RANGE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*(?:s(?:ec(?:ond)?s?)?|秒)?\s*"
                           r"(?:[-–—]|to|through|至|到)\s*(\d+(?:\.\d+)?)\s*(?:s(?:ec(?:ond)?s?)?\b|秒)", re.I)
LENGTH_WORD = r"(?:\d+(?:\.\d+)?|a|one|two|three|four|five|thirty|forty|forty-five|fifty|sixty|seventy-five|ninety)"
LENGTH = re.compile(r"\b(" + LENGTH_WORD + r")[- ]*(minutes?|mins?|seconds?|secs?|s)\b"
                    r"(\s+and a half)?", re.I)


def stated_lengths(prompt):
    plain = normalise_times(unquoted(prompt))
    plain = SECONDS_RANGE.sub(" ", plain)
    plain = re.sub(r"\b(?:at|by|after|until)\s+(?:about\s+)?\d+\s*(?:seconds?|secs?|s)\b", " ", plain, flags=re.I)
    for minutes, seconds in re.findall(r"(\d+)\s*分(?:钟)?(?:\s*(\d+)\s*秒)?", plain):
        yield int(minutes)*60 + int(seconds or 0)
    for seconds in re.findall(r"(\d+)\s*秒", plain):
        yield int(seconds)
    for match in LENGTH.finditer(plain):
        word = match[1].lower()
        value = {"a": 1, "forty-five": 45, "seventy-five": 75, "ninety": 90}.get(word)
        if value is None:
            value = number(word)
        yield (value + (.5 if match[3] else 0)) * (60 if match[2].lower().startswith("m") else 1)


def duration_open(prompt):
    return DUR_OPEN.match(prompt) or LENGTH.match(re.sub(r"^\s*(?:(?:about|around|roughly|a|an|the)\s+)?(?=\d|about|one|two|three|four|five|a minute)", "", prompt, flags=re.I))


def long_form(prompt, meta, count, failures, warnings):
    d, detail = meta["duration_s"], meta.get("detail")
    if detail in LONG_DETAIL_CAP and d > LONG_DETAIL_CAP[detail]:
        failures.append(f"duration exceeds long {detail} cap of {LONG_DETAIL_CAP[detail]}s")
    if detail != "one_line" and sum(1 for _ in sentences_or_items(prompt)) < d / 15:
        warnings.append("thin long task")
    plain = normalise_times(unquoted(prompt))
    ranges = {(float(a), float(b)) for a,b in SECONDS_RANGE.findall(plain) if float(a) < float(b)}
    if detail == "full_spec":
        minimum = min_timed_blocks(d)
        floor, ceiling = full_spec_limits(d)
        if len(ranges) < minimum:
            failures.append(f"long full_spec has {len(ranges)} timed blocks, needs {minimum}")
        if not floor <= count <= ceiling:
            failures.append(f"long full_spec has {count} words, needs {floor}-{ceiling}")
    elif detail == "structured_brief" and count > 250:
        failures.append("long structured_brief exceeds 250 words")
    elif detail in ("one_line", "short_brief"):
        if d not in stated_lengths(prompt):
            failures.append("long request must state its length in requester words")
    checks = "\n".join(meta.get("checks") or [])
    if ranges or re.search(r"\b(?:at|after|by) \d+\s*(?:seconds?|secs?|s)\b", plain, re.I):
        times = re.findall(r"\b(\d+(?:\.\d+)?)\s*(?:s(?:ec(?:ond)?s?)?\b|秒)", normalise_times(checks), re.I)
        if not any(2*d/3 <= float(v) <= d for v in times) and not re.search(r"\b(?:closing|recap|last|final\w*|ends?|ending|end card)\b", checks, re.I):
            warnings.append("no check identifies the last third of the timed request")


def timing_warnings(prompt, duration):
    if not isinstance(duration, (int, float)) or duration <= 0:
        return []
    plain = unquoted(prompt)
    endpoints = []
    if duration > 30:
        plain = normalise_times(plain)
        endpoints.extend(float(v) for pair in SECONDS_RANGE.findall(plain) for v in pair)
        endpoints.extend(float(v) for v in re.findall(r"\b(\d+(?:\.\d+)?)\s*s\b", plain, re.I))
    for m in re.finditer(r"(?<![\w.])(" + NUMBER + r")\s*(?:" + UNIT + r")?\s*(?:[-–—]|to|through|到|至)\s*(" + NUMBER + r")\s*(?:" + UNIT + r"|秒)(?!\s+by\s+second)", plain, re.I):
        endpoints.extend([number(m[1]), number(m[2])])
    for m in re.finditer(r"\bbetween\s+(" + NUMBER + r")\s*(?:" + UNIT + r")?\s+and\s+(" + NUMBER + r")\s*" + UNIT, plain, re.I):
        endpoints.extend([number(m[1]), number(m[2])])
    for m in re.finditer(r"\bat\s+(?:roughly\s+|about\s+)?(" + NUMBER + r")\s*" + UNIT, plain, re.I):
        endpoints.append(number(m[1]))
    for m in re.finditer(r"\b(\d+):(\d{2})\s*[-–—]\s*(\d+):(\d{2})\b", plain):
        endpoints.extend([int(m[1]) * 60 + int(m[2]), int(m[3]) * 60 + int(m[4])])
    messages = []
    if endpoints and max(endpoints) > duration:
        messages.append(f"timing exceeds meta.duration_s: timeline reaches {max(endpoints):g}s in a {duration:g}s video")
    # Retain quoted numerals only for countdowns, not general quoted text.
    numeric = QUOTED.sub(lambda m: next(g for g in m.groups() if g) if re.fullmatch(NUMBER, next(g for g in m.groups() if g), re.I) else " | ", prompt)
    for sentence in re.split(r"(?<!\d)[.!?](?!\d)|\n", numeric):
        if not re.search(r"\b(?:count(?:s|ing)?\s*down|countdown|tick(?:s|ing)?\s+down|drain\w*)\b", sentence, re.I):
            continue
        if not re.search(r"second by second|(?:one|1) (?:per|each|every) second|every second|a second|per second", sentence, re.I):
            continue
        start = re.search(r"(?:from|picture|starts? (?:at|on))\s+(" + NUMBER + r")\b", sentence, re.I)
        end = re.search(r"(?:to|until)\s+(" + NUMBER + r")\b", sentence, re.I)
        count = abs(number(start[1]) - (number(end[1]) if end else 0)) if start else None
        if count is None:
            count_match = re.search(r"\b(" + NUMBER + r")\s+(?:(?:[a-z-]+)\s+){0,2}(?:bars?|dots?|lights?|steps?)\b", sentence, re.I)
            if count_match:
                count = number(count_match[1])
        if count is None:
            continue
        repeat = re.search(r"\brepeats?\s+(twice|once|" + NUMBER + r"\s+times)\b", sentence, re.I)
        if repeat:
            repeats = {"twice": 2, "once": 1}.get(repeat[1].lower())
            repeats = repeats if repeats is not None else number(repeat[1].split()[0])
            count *= repeats if re.search(r"\bin total\b", sentence, re.I) else 1 + repeats
        if count > duration:
            messages.append(f"timing exceeds meta.duration_s: stepwise count needs at least {count:g}s in a {duration:g}s video")
    return list(dict.fromkeys(messages))


# v94: batch-only habits. Keep separate from v4/--legacy-checks so these can
# be disabled without changing any existing rule or report line.
LABEL_DASH_LINE = re.compile(r"(?m)^[ \t]*[^\W\d_]+(?:[-’'][^\W\d_]+)*(?:[ \t]+[^\W\d_]+(?:[-’'][^\W\d_]+)*)*[ \t]+—[ \t]+\S")
NONPROSE_LINE = re.compile(r"(?m)^[ \t]*(?:[-•][ \t]+\S|\d+[.)][ \t]+\S)")
DEFENSIVE_DISCLAIMER = re.compile(
    r"\b(?:so (?:that )?(?:it|this|they) (?:isn['’]t|aren['’]t|won['’]t be|is not|are not)|"
    r"(?:should|must) not be) (?:read|seen|taken|interpreted|mistaken) (?:as|for)\b|"
    r"\b(?:to avoid|without) (?:suggesting|implying|claiming|giving the impression|trying to|appearing to|mistaking|confusing)\b|"
    r"\b(?:avoid|prevent) (?:any )?(?:implication|misinterpretation|confusion|misunderstanding)\b|"
    r"\bnot to be (?:confused|mistaken) (?:with|for)\b|"
    r"\b(?:this|that|it) (?:does not|doesn['’]t) (?:mean|imply|suggest|represent|claim)\b|"
    r"\bnot (?:meant|intended) (?:as|to)\b|\b(?:isn['’]t|is not) (?:meant|intended) (?:as|to)\b|"
    r"\bnot (?:a|an) (?:claim|promise|guarantee|endorsement|forecast|statement of fact|"
    r"measured|literal|actual|real|growth rate|clock whose)\b|"
    r"\b(?:rather than|instead of) (?:implying|suggesting|claiming|depicting|portraying)\b|"
    r"\b(?:only (?:in|through|as) text|(?:introduced|represented|shown) (?:only )?(?:in|through|as) text|"
    r"without (?:drawing|depicting|portraying) (?:a scene of|actual|real)|no (?:portrait|likeness))\b|"
    r"以免(?:被)?(?:误读|误解)|避免暗示|并不意味着|不代表|人物只以文字", re.I)
WIPE_EUPHEMISM = re.compile(
    r"\b(?:edge|band|strip|stripe|shutter|opening)\b[^.!?\n]{0,70}\b"
    r"(?:(?:travels?|moves?|runs?|passes?|sweeps?|slides?) (?:across|over|through|from|left|right)|"
    r"(?:replaces?|exchanges?|exposes?|uncovers?|reveals?)\b)|"
    r"\b(?:frame|screen|picture|view)\b[^.!?\n]{0,35}\b(?:is |gets |becomes )?replaced\b"
    r"[^.!?\n]{0,35}\b(?:from (?:left|right|top|bottom)|left to right|right to left|top to bottom|bottom to top)\b", re.I)
SENTENCE_PLACEMENT = re.compile(
    r"(?:^|[.!?][\"”’']?[ \t]+|\n)[ \t]*(?:[-•][ \t]+|\d+[.)][ \t]+)?(?:Put|Place|Label|Set)\b", re.I)
PROSE_CAP = "structured_brief non-prose templates"
V94_CAPS = {
    "label-dash template (2+ 'Label — text' lines)": (lambda x: len(LABEL_DASH_LINE.findall(x)) >= 2, .08),
    PROSE_CAP: (lambda x: bool(NONPROSE_LINE.search(x) or LABEL_DASH_LINE.search(x)), .60),
    "defensive anti-misinterpretation disclaimer": (lambda x: bool(DEFENSIVE_DISCLAIMER.search(x)), .03),
    "sentence starting 'Put / Place / Label / Set'": (lambda x: bool(SENTENCE_PLACEMENT.search(x)), .10),
    "'remain(s)' anywhere": (lambda x: bool(re.search(r"\bremains?\b", x, re.I)), .15),
    "wipe euphemism (travelling edge / replaced directionally)": (lambda x: bool(WIPE_EUPHEMISM.search(x)), .04),
}


# v96: retain the old prose quota and 15% remain cap only for parity mode.
V96_CAPS = {
    "'remain(s)' anywhere": (lambda x: bool(re.search(r"\bremains?\b", x, re.I)), .12),
    "'stay(s)' anywhere": (lambda x: bool(re.search(r"\bstays?\b", x, re.I)), .15),
    "'gives way to'": (lambda x: bool(re.search(r"\bgives?\s+way\s+to\b", x, re.I)), .03),
}
NUMBERED_LINE = re.compile(r"(?m)^[ \t]*\d+[.)][ \t]+\S")
BULLET_LINE = re.compile(r"(?m)^[ \t]*[-*•][ \t]+\S")
BRACKET_ASIDE = re.compile(r"\[[^\[\]\n]*[^\W\d_][^\[\]\n]*\]|【[^【】\n]+】")
AT_SECONDS_START = re.compile(
    r"(?:^|[.!?。！？][\"”’']?\s+|\n)[ \t]*"
    r"(?:[-*•][ \t]+|\d+[.)][ \t]+)?[\"“‘']?At\s+\d+(?:\.\d+)?\s+seconds?\s*,", re.I)


def layout_counts(prompt):
    return {
        "paragraphs": len([p for p in re.split(r"\r?\n[ \t]*\r?\n", prompt.strip()) if p.strip()]),
        "numbered_lines": len(NUMBERED_LINE.findall(prompt)),
        "bullet_lines": len(BULLET_LINE.findall(prompt)),
        "bracketed_asides": len(BRACKET_ASIDE.findall(prompt)),
    }


def layout_shape(prompt):
    counts = layout_counts(prompt)
    # List lengths / extra wrapping must not disguise the same list template.
    # Blank-line blocks define paragraph shapes, including blocks of timed lines.
    parts = [name for key, name in (("numbered_lines", "numbered list"),
                                   ("bullet_lines", "bullet list"),
                                   ("bracketed_asides", "bracketed aside")) if counts[key]]
    return " + ".join(parts) if parts else f"{counts['paragraphs']} paragraph(s)"


# A deliberately simple name list: count prompt mentions, not source URLs or
# inferred nationalities. Aliases of a country count once per task.
COUNTRY_NAMES = """
Afghanistan|Albania|Algeria|Andorra|Angola|Antigua and Barbuda|Argentina|Armenia|Australia|Austria|Azerbaijan|
Bahamas|Bahrain|Bangladesh|Barbados|Belarus|Belgium|Belize|Benin|Bhutan|Bolivia|Bosnia and Herzegovina|Botswana|Brazil|Brunei|Bulgaria|Burkina Faso|Burundi|
Cabo Verde|Cambodia|Cameroon|Canada|Central African Republic|Chad|Chile|China|Colombia|Comoros|Democratic Republic of the Congo|Republic of the Congo|Costa Rica|Croatia|Cuba|Cyprus|Czechia|
Denmark|Djibouti|Dominica|Dominican Republic|Ecuador|Egypt|El Salvador|Equatorial Guinea|Eritrea|Estonia|Eswatini|Ethiopia|Fiji|Finland|France|
Gabon|Gambia|Georgia|Germany|Ghana|Greece|Grenada|Guatemala|Guinea|Guinea-Bissau|Guyana|Haiti|Honduras|Hungary|Iceland|India|Indonesia|Iran|Iraq|Ireland|Israel|Italy|Ivory Coast|
Jamaica|Japan|Jordan|Kazakhstan|Kenya|Kiribati|Kosovo|Kuwait|Kyrgyzstan|Laos|Latvia|Lebanon|Lesotho|Liberia|Libya|Liechtenstein|Lithuania|Luxembourg|
Madagascar|Malawi|Malaysia|Maldives|Mali|Malta|Marshall Islands|Mauritania|Mauritius|Mexico|Micronesia|Moldova|Monaco|Mongolia|Montenegro|Morocco|Mozambique|Myanmar|
Namibia|Nauru|Nepal|Netherlands|New Zealand|Nicaragua|Niger|Nigeria|North Korea|North Macedonia|Norway|Oman|Pakistan|Palau|Palestine|Panama|Papua New Guinea|Paraguay|Peru|Philippines|Poland|Portugal|
Qatar|Romania|Russia|Rwanda|Saint Kitts and Nevis|Saint Lucia|Saint Vincent and the Grenadines|Samoa|San Marino|Sao Tome and Principe|Saudi Arabia|Senegal|Serbia|Seychelles|Sierra Leone|Singapore|Slovakia|Slovenia|Solomon Islands|Somalia|South Africa|South Korea|South Sudan|Spain|Sri Lanka|Sudan|Suriname|Sweden|Switzerland|Syria|
Taiwan|Tajikistan|Tanzania|Thailand|Timor-Leste|Togo|Tonga|Trinidad and Tobago|Tunisia|Turkey|Turkmenistan|Tuvalu|Uganda|Ukraine|United Arab Emirates|United Kingdom|United States|Uruguay|Uzbekistan|Vanuatu|Vatican City|Venezuela|Vietnam|Yemen|Zambia|Zimbabwe
"""
COUNTRY_ALIASES = {name.strip().casefold(): name.strip() for name in COUNTRY_NAMES.split("|")}
COUNTRY_ALIASES.update({
    "united states of america": "United States", "great britain": "United Kingdom",
    "britain": "United Kingdom", "czech republic": "Czechia", "cape verde": "Cabo Verde",
    "côte d'ivoire": "Ivory Coast", "cote d'ivoire": "Ivory Coast", "türkiye": "Turkey",
    "east timor": "Timor-Leste", "swaziland": "Eswatini", "burma": "Myanmar",
})
COUNTRY_PATTERN = re.compile(r"(?<!\w)(?:" + "|".join(
    re.escape(name) for name in sorted(COUNTRY_ALIASES, key=lambda s: (-len(s), s))) + r")(?!\w)", re.I)
COUNTRY_ABBREVIATIONS = {"UK": "United Kingdom", "U.K.": "United Kingdom",
                         "US": "United States", "U.S.": "United States", "USA": "United States",
                         "U.S.A.": "United States", "UAE": "United Arab Emirates", "DRC": "Democratic Republic of the Congo"}
COUNTRY_ABBREVIATION_PATTERN = re.compile(r"(?<!\w)(?:" + "|".join(
    re.escape(name) for name in sorted(COUNTRY_ABBREVIATIONS, key=lambda s: (-len(s), s))) + r")(?!\w)")


def country_mentions(prompt):
    # Abbreviations are case-sensitive so the pronoun 'us' is not a country.
    return ({COUNTRY_ALIASES[m.group().casefold()] for m in COUNTRY_PATTERN.finditer(prompt)}
            | {COUNTRY_ABBREVIATIONS[m.group()] for m in COUNTRY_ABBREVIATION_PATTERN.finditer(prompt)})


def v96_batch_checks(tasks, plan_hints, lines, warns):
    revision_batch = all((t.get("meta") or {}).get("replaces") for t in tasks)
    for detail in ("structured_brief", "full_spec"):
        subset = [t for t in tasks if (t.get("meta") or {}).get("detail") == detail]
        shapes = defaultdict(list)
        for t in subset:
            shapes[layout_shape(t.get("prompt", ""))].append(t)
        lines.append(f"- {detail} layout shapes (cap 50%): " + (
            "; ".join(f"{shape}: {len(hit)} of {len(subset)} ({len(hit) / len(subset):.0%})"
                      for shape, hit in sorted(shapes.items())) or "none"))
        for shape, hit in shapes.items():
            if len(hit) > .5 * len(subset) and not revision_batch:
                for t in hit:
                    warns[t["task_id"]].append(
                        f"{detail} layout collapse: {shape} in {len(hit)} of {len(subset)} tasks (cap 50%)")
    inline = [t for t in tasks if plan_hints.get((t.get("meta") or {}).get("slot_id"), {}).get("timing_hint")
              == "times inside full sentences"]
    prefixed = [t for t in inline if AT_SECONDS_START.search(t.get("prompt", ""))]
    lines.append(f"- sentence starts 'At N seconds,' despite inline timing hint: {len(prefixed)} of {len(inline)}")
    for t in prefixed:
        warns[t["task_id"]].append("sentence starts 'At N seconds,' despite timing_hint 'times inside full sentences'")
    s4 = [t for t in tasks if (t.get("meta") or {}).get("stream") == "S4"]
    countries = defaultdict(list)
    for t in s4:
        for country in sorted(country_mentions(t.get("prompt", ""))):
            countries[country].append(t)
    lines.append("- S4 country mentions (cap 15% of S4 tasks): " + (
        "; ".join(f"{country}: {len(hit)} of {len(s4)} ({len(hit) / len(s4):.1%})"
                  for country, hit in sorted(countries.items(), key=lambda item: (-len(item[1]), item[0]))) or "none"))
    for country, hit in countries.items():
        if len(hit) > .15 * len(s4) and not revision_batch:
            for t in hit:
                warns[t["task_id"]].append(
                    f"S4 country concentration: {country} in {len(hit)} of {len(s4)} S4 tasks (cap 15%)")


def batch_caps(tasks, pool, plan_hints, args, lines, warns):
    n = len(tasks)
    new_checks = not args.legacy_checks
    caps = {"'·' in quoted text": (lambda x: bool(re.search(r"[A-Za-z0-9]\s*·|·\s*[A-Za-z0-9]", x)) and bool(re.search(r"[\"“'‘][^\"”'’]*·[^\"”'’]*[\"”'’]", x)), 0.03),
            "under it / underneath / beneath it": (lambda x: bool(re.search(r"\bunder (?:it|that|them)\b|underneath|beneath (?:it|that)", x, re.I)), 0.12),
            "one after another": (lambda x: "one after another" in x.lower(), 0.05),
            "edit jargon (cut/switch/jump/move on to, hard change to)": (lambda x: bool(re.search(r"\b(?:cut|cuts|switch(?:es)?|jump(?:s)?|move(?:s)? on|hard change) to\b", x, re.I)), 0.05),   # v76: "Hard change to" (review v72)
            "we/our": (lambda x: bool(re.search(r"\b(?:we|our|us)\b", re.sub(r"\bUS\b|Our World in Data", "", x), re.I)), 0.40),
            "asset boilerplate (whole / never cropped)": (lambda x: bool(re.search(r"never (?:be )?cropped|kept whole|stay(?:s)? whole|not (?:be )?cropped", x, re.I)), 0.10),
            "step chain (3+ of First/Then/Next/After that/Finally)": (lambda x: len({w.lower() for w in re.findall(r"\b(First|Then|Next|After that|Finally)\b", x)}) >= 3, 0.05),   # v56: was First...Then...Finally only (review v52: ~10% vs 4% caught)
            "format line '<N> seconds, wide/vertical'": (lambda x: bool(re.search(r"(?:^|[.\n]\s*)(?:\d+|four|five|six|eight|ten|twelve|fifteen|twenty|twenty-four|thirty)[- ]seconds?,\s*(?:wide|vertical|square|landscape|portrait|16:9|9:16|1:1)", x, re.I)), 0.05),
            "final-hold sentence": (lambda x: bool(re.search(r"\b(?:hold|holds|held|rest|rests|settle|settles|sit|sits|stay|stays|freezes?|lingers?)\b[^.]{0,50}\b(?:last|final|closing|end)\b|\b(?:hold|holds|held)\s+(?:still\s+)?(?:for|on)\s+(?:the\s+)?(?:\w+\s+)?(?:seconds?|beat|moment|frame)", x, re.I)), 0.15),   # v58 wider (review v54)
            "numbered list (2+ lines starting '1.' / '2)')": (lambda x: len(re.findall(r"(?m)^\s*\d+[.)]\s", x)) >= 2, 0.10),   # v36: 18% of all = ~70% of structured briefs (review v32)
            "S4 one-liner '\"x in YEAR\"' pattern": (lambda x: len(re.findall(r"\bin (?:19|20)\d\d\b", x)) >= 2 and len(x.split()) <= 25 and ":" in x, 0.08),
            "stock phrase 'draws itself'": (lambda x: "draws itself" in x.lower() or "draw themselves" in x.lower(), 0.05),
            "stock phrase 'for every word'": (lambda x: "for every word" in x.lower(), 0.05),
            "stock phrase 'then the view' / 'it opens on'": (lambda x: bool(re.search(r"\bthen the view\b|\bit opens on\b", x, re.I)), 0.05),
            "closing mood adjective list ('Loud, cheeky, a bit Z.')": (lambda x: bool(re.search(r"(?:^|[.!?\n])\s*((?:(?:a bit |a little |very |quite |slightly |not )?[A-Za-z-]+,\s+){1,4}(?:and\s+)?(?:a bit |a little |very |quite |slightly |not )?[A-Za-z-]+)[.!]?\s*$", x.strip())) and len(re.split(r"[.!?\n]", x.strip().rstrip(".!"))[-1].split()) <= 8, 0.10),   # v48: 15% -> 10% (review v44)   # v39 (review v36: 43 of 60 mood tasks)
            "phrase 'a little nostalgic'": (lambda x: "a little nostalgic" in x.lower(), 0.02),
            "mood tail ('Adj and adj, qualifier.' / ', adj and adj')": (lambda x: bool(re.search(r"(?:(?:^|[.!?]\s+)[A-Z][a-z-]+ and [a-z-]+(?:,\s+[a-z ,-]{2,40})?|,\s+[a-z-]+ and [a-z-]+)[.!]?\s*$", x.strip())), 0.10),   # v56 (review v52: 31 of 34 mood briefs)
            "mood opening frame ('Adj, adj ...' / 'that's the feel' / 'want this to feel')": (lambda x: bool(re.match(r"\s*[A-Z][a-z-]+,\s+[a-z-]+\b", x)) or bool(re.search(r"that's the feel|\bwant (?:this|it) to feel\b|\bpeople who want it\b", x, re.I)), 0.04),   # v60 (review v56, writer v58): ~15% of mood tasks
            "hedged pair ('X and a bit/little/touch Y')": (lambda x: bool(re.search(r"\b[a-z-]+ (?:and|but) a (?:bit|little|touch|tad) (?:of )?[a-z-]+", x, re.I)), 0.10),   # v62 (review v58)
            "contrast tail ('rather than' / 'without being' / 'nothing like')": (lambda x: bool(re.search(r"\brather than (?:a |an |the )?[a-z-]+\b|\bwithout (?:being|looking|feeling) [a-z-]+|\bnothing like (?:a |an )?[a-z-]+", x, re.I)), 0.10),
            "stock form header ('Scene N (…):' / 'For the first N seconds' / 'On-screen texts, in order' / 'For the look,')": (lambda x: bool(re.search(r"\bScene \d+ \(\d|\bFor the first \w+ seconds\b|\bIn the first \d+(?:\.\d)? ?s\b|\bBetween \d+ ?s and \d+ ?s\b|On-screen texts?(?:,? in (?:this )?order)?:|\bFor the look,|\bFor colou?r,|\bOn an? [a-z -]{2,25} ground \(#", x)), 0.04),   # v66: wider (review v62, reviser v65)   # v64 (review v60)
            "mood shape ('-ly' adverb / 'it should feel' / stand-alone 'Make it X.')": (lambda x: bool(re.search(r"\b(?:it should feel|I'd like it to feel|I want it to feel|should feel (?:as|like))\b|(?:^|[.!?]\s+)Make it [a-z-]+\.", x, re.I)) or bool(re.match(r"\s*(?:An? |The )?[A-Z]?[a-z-]+,? (?:and )?[a-z-]+ [a-z -]{0,30}\bfor (?:my|our|a|the)\b", x) and label.MOOD.search(x[:40] or "")) or bool(re.match(r"\s*([A-Za-z ,-]{3,30}):\s", x) and label.MOOD.search(re.match(r"\s*([A-Za-z ,-]{3,30}):", x).group(1))), 0.05),   # v68: colon prefix only with a mood word; "[A] adj, adj ... for" opener   # v66: case-insensitive, "MOOD:" colon prefix
            "mood -ly adverb on a motion": (lambda x: len(re.findall(r"\b(?:smugly|proudly|defiantly|cheekily|happily|gleefully|lazily|briskly|gently|jauntily|cheerfully|sheepishly|boldly|playfully|calmly|warmly|nervously|confidently|triumphantly|sleepily|grumpily|shyly)\b", x, re.I)) >= 1, 0.06),
            "negation tail ('nothing X' / 'no X' closing)": (lambda x: bool(re.search(r"(?:^|[.;,]\s*)(?:nothing|no) [a-z-]+(?: [a-z-]+)?[.!]?\s*$", x.strip(), re.I)), 0.05),   # v68 (review v64)
            "', so it needs/has to/must/should'": (lambda x: bool(re.search(r",\s+so (?:it|this|the \w+) (?:needs|has to|must|should)\b", x, re.I)), 0.06),   # v74 (review v70)
            "verbless font line ('FONT for every word / throughout')": (lambda x: bool(re.search(r"(?:^|[.\n]\s*)(?:Inter|Space Grotesk|DM Sans|Nunito|Fredoka|Playfair Display|Fraunces|Instrument Serif|Anton|Bebas Neue|Archivo Black|DM Serif Display|Abril Fatface|Orbitron|JetBrains Mono|Space Mono|Press Start 2P|VT323|Caveat)\b[^.]{0,30}\b(?:for (?:every|all|the) \w+|throughout|everywhere)\.", x)), 0.06),
            "'; the only …' coda": (lambda x: bool(re.search(r";\s+the (?:only|one) \w+", x, re.I)), 0.05),
            "transition chain ('Another / A last / A final wipe')": (lambda x: bool(re.search(r"\b(?:Another|A last|A final|One more) (?:wipe|zoom|slide|fade|push|cut)\b", x)), 0.04),
            "one-liner 'label: clause, clause'": (lambda x: len(x.split()) <= 25 and bool(re.match(r"\s*[^.:!?]{2,40}:\s", x)), 0.08),   # v76 (review v72: 74% of one-liners)
            "mood tag at the end of a one-liner (', spooky')": (lambda x: len(x.split()) <= 25 and bool(re.search(r",\s+(?:[a-z-]+(?: and [a-z-]+)?|a bit [a-z-]+)[.!]?\s*$", x.strip())), 0.03),
            "opener 'We make/do/build/sell …'": (lambda x: bool(re.match(r"\s*We (?:make|do|build|sell|run|design|are)\b", x)), 0.06),
            "relayed-brief opener ('Client:', 'Agency job', 'Passing this on')": (lambda x: bool(re.match(r"\s*(?:Client(?: brief)?:|Agency (?:job|brief)|Brief from (?:my|a) client|Passing (?:this|it) on|Relaying)", x, re.I)), 0.08),
            "entrance stock verb ('speck/pinpoint swells', 'quarter turn')": (lambda x: bool(re.search(r"\b(?:speck|pinpoint|dot|point)\b[^.]{0,30}\bswells?\b|\b(?:quarter|half)[- ]turn\b", x, re.I)), 0.06),
            "mood 'should feel/be/land'": (lambda x: bool(re.search(r"\b(?:it|this|the (?:mood|tone|clip|piece|whole thing|video))\s+should\s+(?:feel|be|land|read|come across)\b", x, re.I)), 0.04),   # v78 (review v74)
            "sentence-end negation (', nothing/never/no X.')": (lambda x: len(re.findall(r",\s+(?:nothing|never|no)\b[^.,;]{0,30}[.!]", x, re.I)) >= 1, 0.06),
            "credit placement ('\"Source: …\" sits small at the bottom')": (lambda x: bool(re.search(r"Source:[^\"”]{0,80}[\"”]\s+(?:sits|stays|runs|appears|is)\s+(?:small\s+)?(?:at|in|along|across)\s+the\s+(?:bottom|foot|corner|lower)", x, re.I)), 0.06),   # v78 (review v76)
            "opener '[org] wants a [deliverable]'": (lambda x: bool(re.match(r"\s*(?:An?|The|Our|My)\s+[\w' -]{2,40}?\s+wants\s+(?:an?|one|the)\b", x)), 0.08),
            "'Heading: …' / 'The heading reads'": (lambda x: bool(re.search(r"\bHeading:|\bThe heading reads\b", x)), 0.04),
            "'#HEX for all text'": (lambda x: bool(re.search(r"#[0-9A-Fa-f]{6}\)?\s+for\s+(?:all|every)\s+(?:the\s+)?(?:text|type|lettering|label|words)", x)), 0.05),
            "wipe 'band/edge sweeps across'": (lambda x: bool(re.search(r"\b(?:band|edge|bar|panel|sheet)\b[^.]{0,20}\bsweeps?\b", x, re.I)), 0.04),   # v82 (review v78)
            "hold 'left alone / nothing else moves'": (lambda x: bool(re.search(r"\bleft alone\b|\bnothing else moves\b|\beverything else (?:stays|holds) still\b", x, re.I)), 0.04),
            "loop 'exactly as it began'": (lambda x: bool(re.search(r"\bexactly as (?:it|the clip|everything) (?:began|started|opened)\b", x, re.I)), 0.04),
            "one-liner requester tag ('For my X' / ', for X')": (lambda x: len(x.split()) <= 25 and bool(re.search(r"(?:^|[.,;]\s*)for (?:my|our) [a-z ]{2,25}[.!]?\s*$|^\s*For (?:my|our) ", x, re.I)), 0.06),
            "mood ending 'Keep it X.' / 'I want it X.'": (lambda x: bool(re.search(r"(?:^|[.!?]\s+)(?:Keep it|I want it|Make it feel) [a-z ,-]{2,30}[.!]?\s*$", x.strip())), 0.04),
            "S4 one-liner as bare quoted strings / opening on a quote": (lambda x: len(x.split()) <= 25 and (x.lstrip().startswith(("\"", "“")) or len(re.findall(r"[\"“][^\"”]+[\"”]", x)) >= 3 and len(re.sub(r"[\"“][^\"”]+[\"”]|[\s,;.:]|then|and", "", x)) < 25), 0.04),   # v84 (review v80)
            "semicolon in the prompt": (lambda x: ";" in x, 0.20),   # v90 (review v86: Codex used them in 49%)
            "sentence starting 'Keep the' / 'Use '": (lambda x: bool(re.search(r"(?:^|[.!?]\s+)(?:Keep the|Use )", x)), 0.10),
            "S3 'attached/supplied' wording": (lambda x: bool(re.search(r"\b(?:attached|supplied)\b", x, re.I)), 0.30),
            "defensive disclaimer ('…, not a claim/promise/guarantee')": (lambda x: bool(re.search(r",?\s+not (?:a|an) (?:claim|promise|guarantee|endorsement|forecast|statement of fact)\b", x, re.I)), 0.02),   # v92 (review v88)
            "fade euphemism ('lose opacity', 'becomes transparent')": (lambda x: bool(re.search(r"\blos(?:e|es|ing) (?:its |their )?opacity\b|\bbecom(?:e|es|ing) (?:fully )?transparent\b|\bcomplete rectangular picture\b", x, re.I)), 0.03),
            "bullet-list template ('- ' lines)": (lambda x: len(re.findall(r"(?m)^\s*[-•]\s+\S", x)) >= 2, 0.08),
            "stock mood pair": (lambda x: bool(re.search(r"\b(?:calm and clean|warm and playful|bold and confident|clean and modern|fun and playful)\b", x, re.I)), 0.03),
            "opens with '[deliverable] for our/my/a/the'": (lambda x: bool(re.match(r"\s*(?:an?\s+)?[\w-]+(?:\s+[\w-]+){0,2}\s+for\s+(?:our|my|a|an|the)\b", x, re.I)), 0.25)}
    hex_use = Counter(h for t in tasks for h in {x.upper() for x in re.findall(r"#[0-9A-Fa-f]{6}\b", t.get("prompt", ""))} if not (h[1:3] == h[3:5] == h[5:7]))   # v34: neutrals (#111111) are ordinary ink
    for t in tasks:
        rep = [h for h in {x.upper() for x in re.findall(r"#[0-9A-Fa-f]{6}\b", t.get("prompt", ""))} if hex_use[h] >= 3]
        if rep and not t["meta"].get("replaces"):
            warns[t["task_id"]].append(f"exact hex used by 3+ tasks in this batch: {sorted(rep)[:3]}")   # v34 (review v30)
    # v38: the same set of timed-block boundaries in 3+ full_specs is a batch habit (review v34: 0-4/4-8/8-11/11-15)
    bset = {}
    for t in tasks:
        if (t.get("meta") or {}).get("detail") == "full_spec":
            rng_ = tuple(re.findall(r"\b(\d{1,2}(?:\.\d)?)\s*[-–]\s*(\d{1,2}(?:\.\d)?)\s*s\b", t.get("prompt", "")))
            if len(rng_) >= 3:
                bset.setdefault(rng_, []).append(t["task_id"])
    for rng_, ids in bset.items():
        if len(ids) >= 2 and not all((t.get("meta") or {}).get("replaces") for t in tasks):   # v64: 2 tasks already a habit (review v60)
            for tid_ in ids:
                warns[tid_].append(f"same timed-block boundaries as {len(ids) - 1} other full_specs in this batch: {'/'.join('-'.join(r) for r in rng_)}")
    # v58 (review v54): full_spec form across the batch
    fs = [t for t in tasks if (t.get("meta") or {}).get("detail") == "full_spec"]
    if len(fs) >= 6:
        def _p2_ground(x):
            paras = [q for q in re.split(r"\n+", x.get("prompt", "")) if q.strip()]
            return len(paras) >= 2 and bool(re.match(r"\s*(?:(?:The )?(?:ground|background|backdrop|palette|colou?rs?)\b|底色|背景)", paras[1], re.I))
        def _bare_blocks(x):
            paras = [q for q in re.split(r"\n+", x.get("prompt", "")) if q.strip()]
            return bool(paras) and bool(re.match(r"\s*(?:\d|At \d|Scene \d|\[)", paras[-1]))
        g = [t for t in fs if _p2_ground(t)]
        b_ = [t for t in fs if _bare_blocks(t)]
        lines.append(f"- full_spec form: paragraph 2 opens on the ground/palette {len(g)} of {len(fs)}; ends on bare timed blocks {len(b_)} of {len(fs)} (caps 30% / 60%)")
        if len(g) / len(fs) > 0.30:
            for t in g:
                warns[t["task_id"]].append("full_spec paragraph 2 opens on the ground/palette, and the batch is over 30% (review v54 skeleton)")
        if len(b_) / len(fs) > 0.60:
            for t in b_:
                warns[t["task_id"]].append("full_spec ends on bare timed blocks, and the batch is over 60% (add a pacing or easing note to some)")
    # v62 (review v58): where the palette sits in full_specs, and where the mood sits in mood prompts
    if len(fs) >= 6:
        def _pal_pos(x):
            pr = x.get("prompt", "")
            first_t = re.search(r"(?m)^\s*(?:\d|At \d|Scene \d|\[|\(\d)|\b\d{1,2}(?:\.\d)?\s*[-–]\s*\d{1,2}(?:\.\d)?\s*s\b|\b\d:\d\d\b", pr)
            hx = [h.start() for h in HEX.finditer(pr)]
            if not hx or not first_t:
                return "other"
            return "intro" if sum(1 for h in hx if h < first_t.start()) >= max(2, len(hx) * 0.6) else "spread"
        intro = [t for t in fs if _pal_pos(t) == "intro"]
        lines.append(f"- full_spec palette before the first timed block: {len(intro)} of {len(fs)} (cap 40%)")
        if len(intro) / len(fs) > 0.40:
            for t in intro:
                warns[t["task_id"]].append("full_spec gives most colours before the first timed block, and the batch is over 40% (review v58)")
    mood_t = [t for t in tasks if (t.get("meta") or {}).get("style_cue") == "mood" and (t.get("meta") or {}).get("language", "en") == "en"]
    if len(mood_t) >= 8:
        _MW = re.compile(r"\b(?:loud|cheeky|cosy|cozy|gentle|quiet|bright|soft|upbeat|cheerful|sombre|somber|sober|nostalgic|tender|lively|punchy|chill|relaxed|serene|hopeful|proud|festive|spooky|eerie|light-hearted|breezy|bold|calm|warm|playful|fun|cute|dramatic|elegant|friendly|confident|dreamy|moody|cool|smooth|crisp|silly|goofy|sweet|earnest|solemn|bouncy)\b", re.I)
        def _sents(x):
            return [q for q in re.split(r"(?<!\d)[.!?](?!\d)", x.get("prompt", "")) if q.strip()]
        long_m = [t for t in mood_t if len(_sents(t)) >= 3]
        front = [t for t in long_m if any(label.MOOD.search(q) or _MW.search(q) for q in _sents(t)[:2])]
        lines.append(f"- mood words in the first two sentences: {len(front)} of {len(long_m)} mood prompts with 3+ sentences (cap 60%)")
        if long_m and len(front) / len(long_m) > 0.60:
            for t in front:
                warns[t["task_id"]].append("mood words sit in the first two sentences, and the batch is over 60% (review v58)")
    # v64 (review v60): the first block boundary and the stock headers per form
    firsts = Counter()
    for t in fs:
        m1 = re.search(r"\b0(?:\.0)?\s*[-–]\s*(\d{1,2}(?:\.\d)?)\s*s\b|\b0:00\s*[-–]\s*0:(\d\d)\b", t.get("prompt", ""))
        if m1:
            firsts[float(m1.group(1) or m1.group(2))] += 1
    if fs and firsts:
        top, cnt = firsts.most_common(1)[0]
        lines.append(f"- full_spec first block most often ends at {top:g} s: {cnt} of {len(fs)} (cap 35%)")
        if cnt / len(fs) > 0.35 and cnt >= 4:
            for t in fs:
                if re.search(r"\b0(?:\.0)?\s*[-–]\s*" + re.escape(f"{top:g}") + r"\s*s\b|\b0:00\s*[-–]\s*0:" + f"{int(top):02d}" + r"\b", t.get("prompt", "")):
                    warns[t["task_id"]].append(f"first timed block ends at {top:g} s like {cnt - 1} other full_specs in this batch")
    # v70 generic shape detector (reviews v58-v68): sentence openers shared within one hint value, and across the batch
    def _openers(x):
        out_ = set()
        for sent in re.split(r"(?<!\d)[.!?](?!\d)|\n+", x):
            w_ = re.findall(r"[a-z]+|\d+(?:\.\d+)?", sent.lower())
            while w_ and (re.match(r"\d", w_[0]) or w_[0] in ("s", "sec", "secs", "seconds", "second", "at", "from", "to", "by", "between", "and", "until", "scene", "beat", "step")):
                w_ = w_[1:]                                  # skip the time marker itself: the notation is the hint, the words after it are the shape
            if len(w_) >= 3:
                out_.add(" ".join("#" if re.match(r"\d", z) else z for z in w_[:3]))
        return out_
    op_of = {t["task_id"]: _openers(t.get("prompt", "")) for t in tasks}
    groups = defaultdict(list)
    for t in tasks:
        for hk, hv in (plan_hints.get((t.get("meta") or {}).get("slot_id")) or {}).items():
            if hk in ("timing_hint", "colour_hint", "ending_hint", "mood_hint", "entrance_hint", "transition_hint", "structure_pattern", "form_hint") and isinstance(hv, str):
                groups[(hk, hv)].append(t["task_id"])
    shape_lines = []
    for (hk, hv), ids in groups.items():
        if len(ids) < 3:
            continue
        cnt = Counter(o for i in ids for o in op_of[i])
        for o, c in cnt.items():
            if c >= 3 and c / len(ids) >= 0.6:
                shape_lines.append(f"{hk}='{hv[:40]}': '{o}' opens a sentence in {c} of {len(ids)}")
                for i in ids:
                    if o in op_of[i]:
                        warns[i].append(f"same sentence opener '{o}' as most tasks with {hk} '{hv[:30]}' (fixed shape per hint value)")
    gcnt = Counter(o for ops in op_of.values() for o in ops)
    stock_ok = {"the # s", "# s the", "at # s", "source world bank", "from # s"}
    for o, c in gcnt.items():
        if c >= 6 and c / max(1, n) >= 0.05 and o not in stock_ok:
            shape_lines.append(f"batch: '{o}' opens a sentence in {c} of {n}")
            for i, ops in op_of.items():
                if o in ops:
                    warns[i].append(f"sentence opener '{o}' is used by {c} tasks in this batch")
    # v74 detector v2 (review v70): mask variable words, compare start/end skeletons and post-comma clauses, also group by cue/detail
    FONT_RE = re.compile(r"\b(?:Inter|Space Grotesk|DM Sans|Nunito|Fredoka|Playfair Display|Fraunces|Instrument Serif|Anton|Bebas Neue|Archivo Black|DM Serif Display|Abril Fatface|Orbitron|JetBrains Mono|Space Mono|Press Start 2P|VT323|Caveat|Noto Sans SC|Noto Serif SC)\b")
    COLW_RE = re.compile(r"\b(?:black|white|red|blue|green|yellow|orange|purple|pink|grey|gray|navy|teal|cream|ivory|brown|gold|silver|beige|coral|mint|lilac|ochre|indigo|magenta|cyan|crimson|charcoal|plum|olive|rust|sage|mustard|amber|scarlet|tangerine|lime|violet|bronze|brick|mauve|peach|apricot|sand|slate|jade|emerald|maroon)\b", re.I)
    def _mask(sent):
        x_ = HEX.sub(" HEX ", sent)
        x_ = re.sub(r"[\"“][^\"”]{1,120}[\"”]", " QQ ", x_)
        x_ = FONT_RE.sub(" FONT ", x_)
        x_ = COLW_RE.sub(" COL ", x_)
        x_ = re.sub(r"\b(?:another|a last|a final|one more|the next|a second|a third)\b", " ORD ", x_, flags=re.I)
        x_ = re.sub(r"\d+(?:[.,:]\d+)*", " # ", x_)
        return [w if w in ("HEX", "FONT", "COL", "ORD", "QQ") else w.lower() for w in re.findall(r"HEX|FONT|COL|ORD|QQ|[A-Za-z]+|#", x_)]
    def _skeletons(x):
        out_ = set()
        for sent in re.split(r"(?<!\d)[.!?](?!\d)|\n+", x):
            w_ = _mask(sent)
            while w_ and w_[0] in ("#", "s", "sec", "seconds", "at", "from", "to", "by", "between", "and", "until"):
                w_ = w_[1:]
            if len(w_) >= 4:
                out_.add("S:" + " ".join(w_[:3]))
                out_.add("E:" + " ".join(w_[-3:]))
            for cl in re.split(r"[,;:]", sent)[1:]:
                c_ = _mask(cl)
                if len(c_) >= 3:
                    out_.add("C:" + " ".join(c_[:3]))
        return out_
    sk_of = {t["task_id"]: _skeletons(t.get("prompt", "")) for t in tasks}
    groups2 = defaultdict(list)
    for t in tasks:
        m_ = t.get("meta") or {}
        groups2[("cue", m_.get("style_cue"))].append(t["task_id"])
        groups2[("detail", m_.get("detail"))].append(t["task_id"])
        for hk, hv in (plan_hints.get(m_.get("slot_id")) or {}).items():
            if isinstance(hv, str) and hk not in ("font_hint", "subject_hint", "length_hint", "palette_direction", "style_variant", "real_user_phrasings", "grave_topic"):   # v82: every hint key, incl. frame_stepping, structure_pattern (review v78)
                groups2[(hk, hv)].append(t["task_id"])
    BORING = {"S:the COL ground", "C:and the COL", "E:of the screen", "E:the bottom right", "E:the bottom left", "C:then the COL", "E:on the left", "E:on the right"}
    flagged = set()
    for (gk, gv), ids in groups2.items():
        if len(ids) < 4:
            continue
        cnt = Counter(k for i in ids for k in sk_of[i])
        for k, c in cnt.most_common(8):
            if k in BORING or k.count("#") + k.count("QQ") >= 2:
                continue
            if c >= (5 if len(ids) < 10 else 4) and c / len(ids) >= 0.4:   # v76: 5 in small groups (writer v74)
                shape_lines.append(f"{gk}={str(gv)[:25]}: '{k}' in {c} of {len(ids)}")
                for i in ids:
                    if k in sk_of[i] and (i, k) not in flagged:
                        flagged.add((i, k))
                        warns[i].append(f"fixed shape '{k[2:]}' ({ {'S': 'sentence start', 'E': 'sentence end', 'C': 'clause'}[k[0]]}) shared by {c} of {len(ids)} tasks with {gk} {str(gv)[:20]}")
    # v4 rebuild of the v78 hint-word detector; retain the original only for
    # --legacy-checks, so cached and uncached behavior can be compared exactly.
    if new_checks:
        hint_word_warnings(tasks, pool, groups2, warns, shape_lines)
    else:
        # v78 hint-word detector (review v74): a word or word pair used by >=40% of a hint group and >=4x rarer outside it
        STOPW = set("the a an and of to in on with for from at by as is are it its this that then into onto over each one two three".split())
        def _stem(z):
            for suf in ("ings", "ing", "ies", "ed", "es", "s", "ly"):
                if len(z) > len(suf) + 3 and z.endswith(suf):
                    return z[: -len(suf)]
            return z
        def _grams(x):
            w_ = [_stem(z) for z in re.findall(r"[a-z]+", re.sub(r"[\"“][^\"”]{1,120}[\"”]", " ", x.lower())) if len(z) > 2]   # v82: stems (review v78: uncovered/uncovers)
            g1 = {z for z in w_ if z not in STOPW and len(z) >= 5}
            g2 = {f"{a_} {b_}" for a_, b_ in zip(w_, w_[1:]) if not (a_ in STOPW and b_ in STOPW)}
            return g1 | g2
        gr_of = {t["task_id"]: _grams(t.get("prompt", "")) for t in tasks}
        _itn2 = lambda t: int((re.match(r"v(\d+)", (t.get("meta") or {}).get("iteration") or "") or [0, 0])[1])
        _last3 = sorted({_itn2(t) for t in pool})[-3:]
        _ps = [t for t in pool if _itn2(t) in _last3] or pool[::3]   # v82: compare with the last three iterations, not the whole pool (review v78)
        pool_n = max(1, len(_ps))
        pool_df = Counter(g for t in _ps for g in _grams(t.get("prompt", "")))
        all_ids = list(gr_of)
        for (gk, gv), ids in groups2.items():
            if gk in ("cue", "detail") or len(ids) < 5:
                continue
            inside = Counter(g for i in ids for g in gr_of[i])
            out_ids = [i for i in all_ids if i not in set(ids)]
            if not out_ids:
                continue
            outside = Counter(g for i in out_ids for g in gr_of[i])
            if pool_df is None:
                pass
            hits = []
            hint_stems = {z[:4] for z in re.findall(r"[a-z]{3,}", str(gv).lower())}
            GENERIC = set("black white grey gray left right centre center middle top bottom screen line lines ground background text title words "
                          "back front side corner edge half whole first last second third ffffff".split())   # v82: view and frame no longer excluded
            for g, c in inside.items():
                toks = g.split()
                if any(z[:4] in hint_stems for z in toks) or all(z in GENERIC or z in STOPW for z in toks) or re.search(r"\d|^[0-9a-f]{6}$", g):
                    continue                                   # the hint's own words and layout words are not a stock substitute
                share_in = c / len(ids)
                share_out = outside.get(g, 0) / len(out_ids)
                pool_share = pool_df.get(g, 0) / pool_n
                if share_in >= 0.5 and c >= 5 and share_in >= 4 * max(share_out, 0.5 / len(out_ids)) and pool_share <= 0.03:   # v78: also rare in the whole pool
                    hits.append((share_in, g, c))
            for share_in, g, c in sorted(hits, reverse=True)[:4]:   # v82: up to 4 per group
                shape_lines.append(f"{gk}={str(gv)[:25]}: '{g}' in {c} of {len(ids)} (rare elsewhere)")
                for i in ids:
                    if g in gr_of[i]:
                        warns[i].append(f"stock wording '{g}' for {gk} '{str(gv)[:25]}': {c} of {len(ids)} such tasks use it, others rarely (word the hint your own way)")
    lines.append("- fixed shapes: " + ("; ".join(shape_lines if new_checks else shape_lines[:15]) if shape_lines else "none found"))
    if new_checks:
        caps.update({
            "mood sentence frames": (lambda x: bool(MOOD_FRAME.search(unquoted(x))), .05),
            "style/reference colon feature gloss": (lambda x: style_gloss(x), .08),
            "forum pivots": (lambda x: bool(FORUM_PIVOT.search(unquoted(x))), .06),
        })
        reference = [t for t in tasks if (t.get("meta") or {}).get("style_cue") == "reference"]
        like = [t for t in reference if REFERENCE_LIKE.search(unquoted(t.get("prompt", "")))]
        lines.append(f"- reference frame 'like a/the': {len(like)} of {len(reference)} (cap 50%)")
        if len(like) > .5 * len(reference):
            for t in like:
                warns[t["task_id"]].append(f"reference frame 'like a/the' exceeds 50% of reference tasks ({len(like)} of {len(reference)})")
    if not args.disable_v94_caps:
        caps.update(V94_CAPS)
    if not args.disable_v96_rules:
        caps.pop(PROSE_CAP, None)
        caps.update(V96_CAPS)
    for name, (fn, cap) in caps.items():
        cap_tasks = [t for t in tasks if (t.get("meta") or {}).get("detail") == "structured_brief"] if name == PROSE_CAP else tasks
        cap_n = len(cap_tasks)
        hit = [t for t in cap_tasks if fn(t.get("prompt", ""))
               and (name != "style/reference colon feature gloss" or (t.get("meta") or {}).get("style_cue") in ("named_style", "reference"))]
        if name == PROSE_CAP:
            lines.append(f"- structured_brief prose: {cap_n - len(hit)} of {cap_n} "
                         f"({(cap_n - len(hit)) / max(1, cap_n):.0%}, minimum 40%); non-prose {len(hit)} (cap 60%)")
        else:
            lines.append(f"- {name}: {len(hit)} ({len(hit) / max(1, cap_n):.0%}, cap {cap:.0%})")
        if hit and len(hit) / max(1, cap_n) > cap and not all((t.get("meta") or {}).get("replaces") for t in tasks):   # v32: no batch caps for revise batches
            for t in hit:
                warns[t["task_id"]].append(f"{name} is over its batch cap")
    if not args.disable_v96_rules:
        v96_batch_checks(tasks, plan_hints, lines, warns)
    # premise near-duplicates: TF-IDF cosine on content words, same video type, at least 3 shared words

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", type=Path)
    parser.add_argument("--output-dir", type=Path, help="write reports here instead of beside the input")
    parser.add_argument("--legacy-checks", action="store_true", help="disable v4 checks for cache/output parity validation")
    parser.add_argument("--disable-v94-caps", action="store_true", help="disable only v94 batch caps for output parity validation")
    parser.add_argument("--disable-v96-rules", action="store_true", help="restore v94 behavior, including its prose quota and 15% remain cap, for output parity validation")
    args = parser.parse_args()
    new_checks = not args.legacy_checks
    path = args.tasks.resolve()
    tasks = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    fails, warns, notes_ = defaultdict(list), defaultdict(list), defaultdict(list)   # v26: name hits are notes, not warnings

    pool_path = HERE / "pool.jsonl"
    cache = PoolCache(pool_path)
    pool_all = cache.load("pool")
    batch_ids = {t.get("task_id") for t in tasks}
    pool_rows = [i for i, t in enumerate(pool_all) if t["task_id"] not in batch_ids]
    pool_ids = [t["task_id"] for t in pool_all]
    pool = [pool_all[i] for i in pool_rows]
    del pool_all
    source_brands = {}
    crawl_video_ids = set()
    candidate_file = HERE / "candidates.jsonl"
    if candidate_file.exists():
        for line in candidate_file.open():
            if '"brand_names"' in line:
                src = json.loads(line)
                source_brands[src["cand_id"]] = src["brand_names"]
                if src.get("round") == "crawl_v9":
                    crawl_video_ids.add(src["cand_id"])
    plan_hints = {}     # v70: slot hints for the generic shape detector
    plan_phrasings = {}
    if (path.parent / "revise.jsonl").exists():   # v54: revise batches carry the phrasings in revise.jsonl (reviser v53)
        for l in (path.parent / "revise.jsonl").read_text().splitlines():
            if l.strip():
                r_ = json.loads(l)
                if r_.get("real_user_phrasings"):
                    plan_phrasings[(r_.get("task") or {}).get("meta", {}).get("slot_id")] = r_["real_user_phrasings"]
    if (path.parent / "plan.jsonl").exists():
        for l in (path.parent / "plan.jsonl").read_text().splitlines():
            if l.strip():
                s_ = json.loads(l)
                src = s_.get("source") or {}
                if src.get("round") == "crawl_v9":
                    crawl_video_ids.add(src["cand_id"])
                if src.get("brand_names"):
                    source_brands[src["cand_id"]] = src["brand_names"]
                plan_phrasings[s_.get("slot_id")] = (s_.get("hints") or {}).get("real_user_phrasings") or []
                plan_hints[s_.get("slot_id")] = s_.get("hints") or {}
    coverage_tasks = Counter()
    catalog = HERE / "audit" / "bench_coverage" / "coverage_targets.json"
    coverage_kinds = {}
    if any("coverage" in (t.get("meta") or {}) for t in tasks) and catalog.exists():
        coverage_kinds = {r["category"]: r["kind"] for r in json.loads(catalog.read_text())["targets"]}
    coverage_kinds.update({h["category"]: h["kind"] for slot in plan_hints.values()
                           for h in slot.get("coverage", [])})
    # a pool task that replaces a task of this batch is its revision, not a duplicate of it
    replaces_of = {t.get("task_id"): set((t.get("meta") or {}).get("replaces") or []) for t in tasks}   # this batch revises these
    replaced_by = defaultdict(set)
    for p_ in pool:
        for old_id in (p_.get("meta") or {}).get("replaces") or []:
            replaced_by[old_id].add(p_["task_id"])
    ev = eval_texts()
    ev_index = defaultdict(set)
    ev_sh = {}
    # The eval corpus is much larger than the pool. Retain only postings that
    # a batch query can hit, and full shingle sets only for those candidates.
    # Counts, original corpus order and exact Jaccard comparisons are unchanged.
    query8 = {g for t in tasks for g in shingles(t.get("prompt", ""), 8)}
    for i, e in enumerate(ev):
        s = shingles(e, 8)
        shared = query8.intersection(s)
        if shared:
            ev_sh[i] = s
            for g in shared:
                ev_index[g].add(i)

    seen_ids = set()
    sh_list = []
    for t in tasks:
        tid = t.get("task_id", "?")
        m = t.get("meta") or {}
        p = t.get("prompt") or ""
        if "coverage" in m:
            labels = m["coverage"]
            if not isinstance(labels, list) or not all(isinstance(k, str) for k in labels):
                fails[tid].append("meta.coverage must be a list of category labels (strings)")
            else:
                coverage_tasks.update({coverage_kinds.get(k, "unrecognized") for k in labels})
        guidance = plan_hints.get(m.get("slot_id"), {}).get("coverage", [])
        if guidance:
            runs = shingles(p, 6)
            for check in m.get("checks") or []:
                runs.update(shingles(check, 6))
            for hint in guidance:
                if runs.intersection(shingles(hint["how_to_ask"], 6)):
                    warns[tid].append(f"six-word run from coverage guidance ({hint['category']})")
        if tid in seen_ids:
            fails[tid].append("duplicate task_id")
        seen_ids.add(tid)
        for k in ("task_id", "mode", "canvas", "assets", "prompt", "reward_config", "meta"):
            if k not in t:
                fails[tid].append(f"missing {k}")
        for k in ("stream", "source_ids", "licence_class", "language", "video_type", "target_style_family", "style_disclosed",
                  "detail", "style_cue", "duration_s", "aspect", "shots", "checks"):
            if k not in m:
                fails[tid].append(f"missing meta.{k}")
        c = t.get("canvas") or {}
        a = m.get("aspect")
        if a in CANVAS and (c.get("width"), c.get("height")) != CANVAS[a]:
            fails[tid].append(f"canvas {c.get('width')}x{c.get('height')} does not match aspect {a}")
        d = m.get("duration_s") or 0
        if new_checks:
            timing = timing_warnings(p, d)
            if m.get("long") is True and timing:
                fails[tid].extend(timing)
            else:
                warns[tid].extend(timing)
            if tid in warns and not warns[tid]:
                del warns[tid]
        long = m.get("long") is True
        video_ids = crawl_video_ids.intersection(m.get("source_ids") or [])
        frames = normal_video_frames(d) if video_ids and not long and isinstance(d, (int, float)) and 3 <= d <= 30 else d * 30
        if duration_bucket(m) in ("out_of_range", "missing_or_invalid") or c.get("fps") != 30 or c.get("durationInFrames") != frames:
            fails[tid].append(f"duration {d}s / fps {c.get('fps')} / frames {c.get('durationInFrames')} inconsistent")
        lang = m.get("language", "en")
        det, n = label.detail(p, lang)
        if det == "short_brief" and m.get("detail") == "structured_brief" and lang != "zh" and 81 <= n <= 250 and len([x for x in re.split(r"(?<!\d)[.!?](?!\d)", p) if len(x.split()) >= 4]) >= 4:   # v55: 4+ sentences in the structured length band count; the then/next requirement bred step chains (revisers v39-v55)
            det = "structured_brief"     # v36: ordered prose counts, not only lists and then/next (reviser v35)
        _tb = len(label.TIMING.findall(p)) + len(label.SCENE.findall(p))
        short_full = (m.get("detail") == "full_spec" and det == "structured_brief" and
                      ((d <= 12 and n >= 150 and _tb >= 3) or (d <= 15 and n >= 170 and _tb >= 4) or (d <= 20 and n >= 200 and _tb >= 5)))   # v50: 13-15 s 170 words, 16-20 s 200 (writers v40-v48: padding)   # v36: 16-20 s from 220 words, 5 timed blocks   # v32: 13-15 s from 200 words with 4 timed blocks (writer v30)   # writer v2: no filler for short clips
        if long and d > 30:
            problems, cautions = [], []
            long_form(p, m, n, problems, cautions)
            if problems:
                fails[tid].extend(problems)
            if cautions:
                warns[tid].extend(cautions)
            if m.get("detail") == "full_spec":
                det = "full_spec"  # The long word and timed-range rules above classify it.
        if det != m.get("detail") and not short_full:
            fails[tid].append(f"detail labels as {det} ({n} words), assigned {m.get('detail')}")
        _plain = re.sub(r"\b(?:tidal|salt|mud) flats?\b|\b(?:folds?|lies?|lay|laid|sits?) flat\b|\bflat (?:tyre|tire|rate|fee|out|share)\b", " ", p, flags=re.I)   # v50: ordinary "flat" (writer v48)
        if m.get("style_cue") in ("none", "mood"):   # v56: the colour of a data mark (bars, line, dots) is content, not a look (writer v54)
            _plain = re.sub(r"\b(?:black|white|red|blue|green|yellow|orange|purple|pink|grey|gray|teal|brown|gold)\s+(?=(?:bars?|lines?|dots?|segments?|slices?|columns?|markers?|wedges?)\b)", "", _plain, flags=re.I)
        prim, cues, ev_txt, fams = label.style_cue(re.sub(r"[\"“][^\"”]{1,120}[\"”]", " ", _plain), lang)   # v46: quoted on-screen text is content (writers v42-v44)
        want = m.get("style_cue")
        mm = re.search(r"named_style: ([^;]*)", ev_txt)
        named = [x.strip().lower() for x in mm.group(1).split(",")] if mm else []
        specific = [x for x in named if x not in GENERIC_STYLE]        # "flat", "minimal", "neon" alone are often not a style
        if m.get("stream") == "S3" and prim == "reference" and not re.sub(r"(?i)attached|screenshots?|provided|supplied", "", ev_txt.split("reference:")[-1].split(";")[0]).strip(" ,"):
            prim = "none"                                  # v6b: asset words are not a style reference in S3 tasks
        if want in ("none", "mood") and (prim == "tokens" or (fams and specific)):
            fails[tid].append(f"style leak: cue {want} but text shows {'tokens' if prim == 'tokens' else 'a named style family'} ({ev_txt[:80]})")
        elif want in ("none", "mood") and (prim in ("named_style", "reference") or fams):
            warns[tid].append(f"possible style leak ({prim}): {ev_txt[:80]}")
        elif want == "none" and prim == "mood":
            warns[tid].append(f"cue none but mood words found ({ev_txt[:60]})")
        # v3: no "cue not detected" warning any more; it pushed writers toward label.py's trigger words (review v1)
        det_m = m.get("detail")
        if not long and det_m in ("one_line", "short_brief") and DUR_OPEN.match(p):
            fails[tid].append("opens with the duration (real one-line and short requests almost never do)")
        sh = SHOT_COUNT.search(p)
        if sh and det_m != "full_spec":
            fails[tid].append(f"announces a shot count '{sh.group(0)}'")
        elif sh:
            warns[tid].append(f"announces a shot count '{sh.group(0)}' (numbered, timed scenes are fine)")
        for fg, bg in colour_pairs(p):
            ratio = contrast(fg, bg)
            if ratio < 3.0:
                fails[tid].append(f"text colour {fg} on {bg} has contrast {ratio:.1f}:1 (below 3:1)")
            elif ratio < 4.5:
                warns[tid].append(f"text colour {fg} on {bg} has contrast {ratio:.1f}:1 (below 4.5:1; only very large text)")
        sents = re.split(r"(?:(?<!\d)\.|\.(?!\d)|[!?;\n。！？；])+", p)   # v5: Chinese sentences count too; v39: "1.3" is not a sentence end (reviser v39)
        beats = len([x for x in sents if len(x.split()) >= 3 or len(CJK.findall(x)) >= 6]) + len(QUOTED.findall(p))
        sent_beats = beats - len(QUOTED.findall(p))      # v52: quoted chart labels are read with their sentence (writer v50)
        if d <= 10 and sent_beats > d + 2 and det_m in ("one_line", "short_brief", "structured_brief"):
            warns[tid].append(f"crowded clip: about {beats} beats in {d}s (review v36: 6-7 beats in 8 s cannot be read)")   # v39
        if long and d / max(1, beats, m.get("shots") or 1) > 15:
            warns[tid].append("long request may have fewer than one visual or information change per 15 s")
        if not long and d >= 10 and d / max(1, beats) > 4:
            warns[tid].append(f"thin clip: {d}s for about {beats} beats (something named should happen every 3-4 s)")
        sh2 = SHOT_COUNT2.search(p)
        if sh2:
            warns[tid].append(f"announces the shot plan '{sh2.group(0)}' (describe what happens, not the count)")
        if want == "tokens" and det_m == "one_line" and len(set(h.upper() for h in re.findall(r"#[0-9A-Fa-f]{6}\b", p))) >= 2:
            warns[tid].append("tokens one-liner with two or more hex values (write it as a sentence, at most two tokens)")
        if (lang == "zh" or len(CJK.findall(p)) >= 6) and re.search(r"\b(?:Archivo Black|Bebas Neue|Anton|Abril Fatface|Orbitron|Press Start 2P|VT323|Caveat|Playfair Display|Fraunces|Instrument Serif|Fredoka)\b", p) \
                and not re.search(r"Noto Sans SC|Noto Serif SC|ZCOOL|Ma Shan Zheng|Long Cang|思源|黑体|宋体|楷|digits?|numerals?|数字|英文", p):
            warns[tid].append("Chinese text with a Latin-only font and no Chinese font named (it falls back to Noto)")
        if m.get("stream") == "S4" and re.search(r"\b(?:(?<!of )all(?! types\b)|no other|only|highest|lowest|most|least|largest|smallest|fastest|biggest)\b", " ".join(re.findall(r"[\"“]([^\"”]{3,120})[\"”]", p)), re.I) \
                and not re.search(r"\bselected\b", p, re.I) and not re.search(r"checked against the (?:whole|full|entire)", str(m.get("notes") or ""), re.I):
            warns[tid].append("S4 on-screen text makes an absolute or superlative claim: check it against the whole data table (not the article's lead)")   # v42 (review v40)
        if re.search(r"\b(?:orbit(?:s|ing)? (?:around|the)|camera orbits?|3D (?:spin|rotation|turntable)|turntable spin)\b", p, re.I):
            warns[tid].append("3D camera wording (orbit/turntable): the sandbox draws flat 2D scenes")   # v42
        if re.search(r"\bthe (?:usual |standard )?default\b|\bdeliberately not\b|\bsame (?:spring|bounce|easing)\b|\b(?:rather than|not|instead of|away from)(?: the)? (?:dark[- ])?navy\b", p, re.I):
            warns[tid].append("SPEC vocabulary in the prompt (default / deliberately not / same spring / not navy): real requesters do not know the defaults")   # v48 (review v44)
        if want in ("none", "mood") and re.search(r"大字|撑满|切到|裁掉|字是主角|插图风|手绘感|描边", p):
            warns[tid].append("Chinese look wording under cue none/mood")   # v48 (review v44)
        if re.search(r"\b(?:sound effects?|audio|music|soundtrack|voice-?over|narrat(?:or|ion)|whoosh(?:es)?|thuds?|clacks?|dings?|beeps?|(?<!tree )(?<!twig )barks? (?:at|loudly)|buzz(?:es|ing)?|chimes?|jingles?|crackl(?:e|es|ing)|sizzl(?:e|es|ing))\b", re.sub(r"[\"“][^\"”]{1,120}[\"”]", " ", p), re.I):
            warns[tid].append("sound wording: the video is silent; describe what is seen")   # v48 (writer v46)
        if want == "tokens" and det_m in ("one_line", "short_brief") and fams:
            warns[tid].append("style name inside a tokens cue: tokens give values, not a family name (review v46)")   # v50
        if want in ("none", "mood") and re.search(r"\b(?:huge|giant|chunky|massive|tiny) (?:type|letters?|text|numbers?|numerals?|title|headline|words?)\b|\bstacked (?:big|huge|tall|high)\b", _plain, re.I):
            warns[tid].append("size or layout wording under cue none/mood (review v46)")   # v50
        if re.search(r"\b(?:the )?original prompt\b|\binvented (?:test |sample )?(?:city|store|town|brand|company|name|figures?)\b|\bPicture (?:one|two|three)\b|\bin (?:two|three|four|five) moves\b", p, re.I):
            warns[tid].append("source or plan wording in the prompt ('original prompt', 'invented ...', 'Picture one', 'in N moves')")   # v52 (review v48)
        if re.search(r"\b\d{3}[-. ]\d{3}[-. ]\d{4}\b|\(\d{3}\)\s*\d{3}[-. ]\d{4}", p):
            warns[tid].append("phone number in the prompt (use a short code or none)")   # v52
        if not m.get("facts_source") and re.search(r"(?<!not )(?:checked|verified|confirmed|fetched)[^.]{0,40}(?:wikipedia|/wiki/|csv|data)", str(m.get("notes") or ""), re.I):   # v74: a positive check claim only (writer v72b)
            fails[tid].append("meta.notes say a source was checked but meta.facts_source is empty")   # v52 (review v48)
        _phr = [ph.lower() for ph in (plan_phrasings.get(m.get("slot_id")) or []) if ph and len(ph) >= 5]
        _phr = [ph for ph in _phr if not any(ph != o and ph in o for o in _phr)]   # v54: a phrase inside a longer one counts once (writer v52)
        if sum(1 for ph in _phr if re.search(r"(?<!\w)" + re.escape(ph) + r"(?!\w)", p.lower())) >= 2:
            warns[tid].append("two or more of the slot's real user phrasings pasted verbatim (use at most one, inside your own sentence)")   # v52 (review v48)
        if det_m == "full_spec":
            if not (HEX.search(p) or re.search(r"\b(?:black|white|red|blue|green|yellow|orange|purple|pink|grey|gray|navy|teal|cream|ivory|brown|gold|silver|beige|coral|mint|lilac|ochre|indigo|magenta|cyan|crimson|charcoal)\b", p, re.I)):
                fails[tid].append("full_spec names no colour at all (review v50: ground, text colour and element colours are part of a spec)")   # v54
            elif not re.search(r"\b(?:ground|background|backdrop|paper|page|sky|field|canvas|wall|sheet)\b|底|背景", p, re.I):
                warns[tid].append("full_spec does not name a ground or background colour")   # v54
            _rng = [(float(a_), float(b_)) for a_, b_ in re.findall(r"(?<![\d.])(\d{1,2}(?:\.\d)?)\s*[-–到至]\s*(\d{1,2}(?:\.\d)?)\s*(?:s\b|秒)", p)]   # v58: 秒 too
            _rng += [(int(a1) * 60 + int(a2), int(b1) * 60 + int(b2)) for a1, a2, b1, b2 in re.findall(r"\b(\d):(\d{2})\s*[-–]\s*(\d):(\d{2})\b", p)]   # v58: clock ranges
            if long:
                _rng = [(float(a), float(b)) for a,b in SECONDS_RANGE.findall(normalise_times(unquoted(p)))]
            _len = [round(b_ - a_, 1) for a_, b_ in _rng if b_ > a_]
            if not _len:   # v58: "At 3 s ... At 6 s ..." start points
                _starts = [float(x) for x in re.findall(r"\b[Aa]t (\d{1,2}(?:\.\d)?)\s*(?:s|sec|seconds?)\b", p)]
                _starts = sorted(set(_starts)) + [float(d)]
                _len = [round(b_ - a_, 1) for a_, b_ in zip(_starts, _starts[1:]) if b_ > a_]
            if any(_len[i] == _len[i + 1] == _len[i + 2] for i in range(len(_len) - 2)):
                fails[tid].append(f"three or more equal-length timed blocks in a row ({_len}); SPEC section 2 says vary the boundaries")   # v54 (review v50)
        if re.search(r"(?:keep|make sure|ensure)[^.]{0,40}(?:captions?|text|labels?|words)[^.]{0,30}(?:readable|legible|long enough to read|inside the (?:safe )?margins?)", p, re.I):
            warns[tid].append("sentence restates a harness check (legibility, margins): padding")   # v54 (review v50)
        if re.search(r"\b(?:baby blue|pale (?:blue|yellow|pink|grey|gray|green)|light (?:yellow|pink|grey|gray|blue)|pastel \w+|lemon|butter yellow)\s+(?:text|type|lettering|letters|words|labels?|captions?)\s+on\s+(?:a\s+|the\s+)?(?:white|cream|ivory|pale)", p, re.I):
            warns[tid].append("light text colour named in words on a light ground: contrast will fail")   # v54 (reviser v53)
        if re.search(r"\b(?:cut off|cropped|clipped|sliced) by the (?:edge|frame|screen)|\b(?:runs?|bleeds?|spills?) off the (?:edge|frame|screen)|\bpartly off[- ]screen\b|\bhalf off the (?:edge|frame)", p, re.I) and re.search(r"text|letters?|words?|title|type|headline|numbers?", p, re.I):
            warns[tid].append("asks for text cut off by the frame; the harness keeps text inside the 5% safe margin (review v56)")   # v60
        if re.search(r"\b(?:genocide|holocaust|massacre|ethnic cleansing|khmer rouge|pol pot|killing fields|death camp)\b", p, re.I):
            fails[tid].append("atrocity topic held back under DECISIONS E10")   # v64 (review v60)
        _lp = re.search(r"\bloop", p, re.I) and re.search(r"\b(?:as (?:it|they|everything) (?:stood|was|were|looked)|back to (?:the )?(?:state|frame|layout)) (?:at|from) (\d+(?:\.\d)?)\s*(?:s|sec|seconds?)\b", p, re.I)
        if _lp and float(_lp.group(1)) > 0:
            fails[tid].append(f"loop returns to the state at {_lp.group(1)} s, not to the opening frame (review v64: the restart would jump)")   # v68
        if m.get("stream") == "S4" and det_m == "one_line" and lang != "zh" and not re.search(r"[\"“][^\"”]*[A-Za-z]{3,}[^\"”]*[\"”]", p):   # v86: not for Chinese prompts (writer v84)
            warns[tid].append("S4 one-liner shows numbers without an on-screen label naming the measure (SPEC 3.3)")   # v70 (review v68)
        if re.search(r"\b(?:about|around|some|over|nearly)\s+\d[\d,]*\s+(?:stores|shops|clinics|branches|staff|employees|people on staff|charities|members|outlets|locations|schools|offices)\b", p, re.I) and m.get("stream") != "S4":
            warns[tid].append("invented size clause (about N stores/clinics/staff): keep the requester plain unless the source gives the number (review v78)")   # v82
        if re.search(r"\bfictional\b|\b(?:all )?(?:data|figures|numbers) (?:are|is) invented\b|\blocations? unverified\b|\b(?:made[- ]up|invented) (?:data|figures|numbers)\b", p, re.I):
            fails[tid].append("prompt says its content is fictional/invented/unverified; a real requester would not (review v86)")   # v90
        if (m.get("stream") == "S3" or t.get("assets")) and re.search(r"\buncropped\b|\bin full\b|\bfully visible\b|\b(?:keep|keeps|keeping) (?:the |their |its )?proportions\b|\bnever (?:be )?cropped\b|\bwhole\b", p, re.I):
            warns[tid].append("S3 'keep the asset whole' boilerplate: the harness enforces it; name the pictures instead (review v86)")   # v90
        if (m.get("detail") in ("one_line", "short_brief")) and ";" in p:
            warns[tid].append("semicolon in a one-liner or short brief (review v86)")
        if HINT_LABEL.search(p):
            warns[tid].append(f"plan hint label in the prompt: '{HINT_LABEL.search(p).group(0)}'")
        if (m.get("shots") or 1) >= 2 and not CUT_WORDS.search(p):
            warns[tid].append(f"meta.shots is {m.get('shots')} but the prompt describes no cut or change of shot")
        if SPEC_HEADER.search(p) or SPEC_HEADER2.search(p):
            warns[tid].append("format formula sentence (aspect, N seconds)")
        if not long and ((m.get("detail") == "one_line" and (m.get("shots") or 1) > 2) or (m.get("detail") == "short_brief" and (m.get("shots") or 1) > 3)):
            fails[tid].append(f"meta.shots {m.get('shots')} is above the cap for {m.get('detail')}")
        if re.search(r"\bit ends on\b", p, re.I):
            warns[tid].append("uses the SPEC example phrase 'it ends on'")
        if re.search(r"keep (?:all )?(?:the )?text (?:at least|above) \d+\s*px", p, re.I):
            warns[tid].append("restates a harness rule (minimum text size)")
        if m.get("stream") == "S3" or t.get("assets"):
            files = [a.get("file") for a in t.get("assets") or []]
            if t.get("mode") != "I2V" or not files:
                fails[tid].append("S3 task needs mode I2V and its input assets")
            missing = [f for f in files if f not in ASSET_LIB]
            if missing:
                fails[tid].append(f"assets not in assets/assets.jsonl: {missing[:3]}")
            if not (t.get("reward_config") or {}).get("require_asset_aspect_lock"):
                fails[tid].append("S3 task needs reward_config.require_asset_aspect_lock true")
            if not ASSET_WORDS.search(p):
                warns[tid].append("prompt does not refer to the provided assets")
        if any(re.search(r"\bcut\b", c_, re.I) for c_ in (m.get("checks") or [])) and not re.search(r"\bcut", p, re.I):
            warns[tid].append("a check mentions a cut the prompt does not mention")
        _pw = " ".join(re.findall(r"[a-z0-9]+|[\u3400-\u9fff]", p.lower()))
        hint_hits = [h for h in HINT_GRAMS if h in _pw and len(set(h.split()) - COMMON_RUN) >= 3]   # v10: ignore runs of common words
        if hint_hits or re.search(r"\bon twos\b|\b(?:problem-solution|cause-effect) (?:structure|pattern)\b", p, re.I):
            warns[tid].append("copies plan hint text into the prompt")
        _unq = re.sub(r"[\"“][^\"”]{1,120}[\"”]", " ", p)          # v44: quoted on-screen text and indicator names are content
        if want == "mood" and re.search(r"\b(?:like|as if|as though) (?:a|an|the|it|you)\b[^.]{0,60}(?:pane|sign|poster|game|zine|scrapbook|notebook|chalkboard|garage|arcade|magazine|comic|film|print|page|paper|broadsheet|newspaper|leaflet|flyer|catalogue|brochure|postcard|ticket|label|menu)\b|\bhammered together\b|\bmisted pane\b|\bas if (?:printed|drawn|painted|cut|stamped)\b", _unq, re.I):
            warns[tid].append("simile or noun that describes the look under cue mood (review v52)")   # v56
        if want == "none" and re.search(r"\b(?:loud|scrappy|cheeky|moody|dreamy|gritty)\b", _unq, re.I):
            warns[tid].append("tone adjective under cue none (tone belongs to the mood cue)")   # v46 (review v42)
        if want in ("none", "mood") and LOOK_WORDS.search(_unq):
            warns[tid].append(f"look wording under cue {want}: '{LOOK_WORDS.search(_unq).group(0)}'")
        if STRUCT_LABEL.search(p):
            warns[tid].append(f"structure label pasted into the prompt: '{STRUCT_LABEL.search(p).group(0)}'")
        if m.get("stream") == "S4" and not m.get("facts_source"):
            fails[tid].append("S4 task without meta.facts_source")
        for c_ in m.get("checks") or []:
            for q in re.findall(r"“([^”]{3,80})”|(?<![\w])\"([^\"]{3,80})\"(?![\w])", c_):
                q = q[0] or q[1]
                if q not in p:
                    warns[tid].append(f"a check quotes text not in the prompt: '{q[:30]}'")
                    break
        ip = IP.search(p)
        if ip:
            fails[tid].append(f"recognisable character, game or franchise '{ip.group(0)}'")
        secs = screen_text_seconds(p, long)
        if d and secs > 0.6 * d:
            fails[tid].append(f"on-screen text needs about {secs:.1f}s of reading in a {d}s video")
        b = BANNED.search(p)
        if b:
            fails[tid].append(f"banned term '{b.group(0)}'")
        br = BRANDS.search(p)
        if br:
            fails[tid].append(f"real brand '{br.group(0)}'")
        if re.search(r"https?://|www\.", p):
            fails[tid].append("link in prompt")
        ch = m.get("checks") or []
        names = {name for sid in m.get("source_ids") or [] for name in source_brands.get(sid, [])}
        strict_names = {name for sid in video_ids for name in source_brands.get(sid, []) if name}
        for name in sorted(names):
            if source_name_hit(name, "\n".join([p, *ch]), strict=name in strict_names):
                fails[tid].append(f"source brand '{name}' in prompt or checks")
        low, high = (4, 10) if long else (2, 6)
        if not low <= len(ch) <= high:
            fails[tid].append(f"{len(ch)} checks (want {low}-{high})")
        if m.get("style_cue") in ("none", "mood") and m.get("style_disclosed"):
            fails[tid].append("style_disclosed true with cue none/mood")
        s5 = shingles(p, 5)
        sh_list.append((tid, s5))
        hits = Counter(i for g in shingles(p, 8) for i in ev_index.get(g, ()))
        if hits:
            i, k = hits.most_common(1)[0]
            jac = len(shingles(p, 8) & ev_sh[i]) / max(1, len(shingles(p, 8) | ev_sh[i]))
            if k >= 3 or jac >= 0.2:
                fails[tid].append(f"overlaps an eval-only benchmark prompt ({k} shared 8-grams): {ev[i][:80]}")

    cached_sh5 = cache.load("sh5")
    others = [(pool_ids[i], cached_sh5[i]) for i in pool_rows]
    del cached_sh5
    for i, (tid, s) in enumerate(sh_list):
        for oid, o in sh_list[:i] + others:
            if oid in replaced_by.get(tid, ()) or oid in replaces_of.get(tid, ()):
                continue
            # Cached tuples avoid thousands of persistent set tables. Compute
            # exact Jaccard without allocating a union for every comparison.
            intersection = len(s.intersection(o)) if s and o else 0
            if s and o and intersection / (len(s) + len(o) - intersection) >= 0.5:
                fails[tid].append(f"near-duplicate of {oid}")
                break

    del others
    n = len(tasks)
    lines = [f"# check report: {path.parent.name}\n", f"{n} tasks; {len(fails)} with hard failures; warnings counted at the end; "
             f"{len(ev)} eval-only prompts indexed; {len(pool)} earlier pool tasks compared.\n", "## Quotas\n"]
    cohorts = [[t for t in tasks if t["meta"].get("long") is not True],
               [t for t in tasks if t["meta"].get("long") is True]]
    for is_long, cohort in enumerate(cohorts):
        if not cohort:
            continue
        lines.append("### Long tasks" if is_long else "### Tasks up to 30 s")
        for key, tgt in TARGET.items():
            cnt = Counter(t["meta"].get(key) for t in cohort)
            if is_long:
                lines.append(f"- {key}: {dict(cnt)}")
            else:
                lines.append(f"- {key}: " + ", ".join(f"{k} {cnt[k]} ({cnt[k]/len(cohort):.0%}, target {v}%)" for k,v in tgt.items()))
        for key in ("shots", "target_style_family", "stream", "language", "licence_class"):
            lines.append(f"- {key}: {dict(Counter(t['meta'].get(key) for t in cohort))}")
        duration_counts = Counter(dict.fromkeys(BUCKETS[3:] if is_long else BUCKETS[:3], 0))
        duration_counts.update(duration_bucket(t["meta"]) for t in cohort)
        target = "45/35/20%" if is_long else "35/40/25%"
        lines.append(f"- duration: {dict(duration_counts)} (draft target {target})")
        if is_long:
            openings = [t for t in cohort if duration_open(t["prompt"])]
            if len(openings) > .3 * len(cohort):
                for t in openings:
                    warns[t["task_id"]].append("over 30% of long requests open with their duration")
    stop = {"the", "a", "an", "and", "of", "to", "in", "on", "with", "for", "at", "it", "is", "as", "by", "from", "that", "then"}
    g3 = Counter(g for t in tasks for g in {x for x in shingles(t.get("prompt", ""), 3) if len(set(x.split()) - stop) >= 1})
    common = [(g, c) for g, c in g3.most_common(15) if c / max(1, n) > 0.05]
    lines.append(f"- phrases in more than 5% of prompts: {common}")
    cached_idx8 = cache.load("idx8")
    batch_grams = {g for t in tasks for g in shingles(_nocredit(t.get("prompt", "")), 8)}
    idx8 = defaultdict(set)
    for g in batch_grams:
        postings = cached_idx8.get(g, ())
        for row in ([postings] if isinstance(postings, int) else postings):
            if pool_ids[row] not in batch_ids:
                idx8[g].add(pool_ids[row])
    del cached_idx8
    for t in tasks:
        for g in shingles(_nocredit(t.get("prompt", "")), 8):
            idx8[g].add(t["task_id"])
    for t in tasks:
        others = ({o for g in shingles(_nocredit(t.get("prompt", "")), 8) for o in idx8[g]} - {t["task_id"]} - set(t["meta"].get("replaces") or [])
                  - replaced_by.get(t["task_id"], set()))
        if others:
            warns[t["task_id"]].append("shares an 8-word sequence with " + ", ".join(sorted(others)[:3]))
    for cohort in cohorts:
        if cohort:
            batch_caps(cohort, pool, plan_hints, args, lines, warns)

    pool_docs, dfc = cache.load("tfidf")
    for tid in batch_ids:
        if tid in pool_docs:
            dfc.subtract(set(pool_docs.pop(tid)))
    docs = {t["task_id"]: content_words(t.get("prompt", "")) for t in tasks}
    dfc.update(w for ws in docs.values() for w in set(ws))
    docs.update(pool_docs)
    del pool_docs
    N = max(1, len(docs))
    def vec(ws):
        tf = Counter(ws)
        v = {w: c * math.log(N / (1 + dfc[w])) for w, c in tf.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1
        return {w: x / norm for w, x in v.items()}
    vecs = {k: vec(v) for k, v in docs.items()}
    by_type = defaultdict(list)
    for t in tasks + pool:
        by_type[(t.get("meta") or {}).get("video_type")].append(t["task_id"])
    for t in tasks:
        vt = (t.get("meta") or {}).get("video_type")
        a = vecs[t["task_id"]]
        for o in by_type[vt]:
            if o == t["task_id"] or o in (t["meta"].get("replaces") or []) or o in replaced_by.get(t["task_id"], ()):
                continue
            b = vecs[o]
            shared = set(a) & set(b)
            if len(shared) >= 3 and sum(a[w] * b[w] for w in shared) >= 0.35:
                warns[t["task_id"]].append(f"same premise as {o}? (shared: {', '.join(sorted(shared)[:5])})")
                break
    # name registry: invented names in quotes or after 'called/named'
    def names(x):
        out = set(re.findall(r"(?:called|named)\s+([A-Z][\w'&-]+(?:\s+[A-Z][\w'&-]+)*)", x))
        for q in re.findall(r"[\"“]([^\"”]{2,40})[\"”]", x):
            if re.fullmatch(r"(?:[A-Z][\w'&-]+)(?:\s+[A-Z][\w'&-]+){0,3}", q.strip()):
                out.add(q.strip())
        return out
    names_of = {t["task_id"]: names(t.get("prompt", "")) for t in pool}
    pool_names = Counter(nm for v in names_of.values() for nm in v)
    roots = Counter(w[:5].lower() for nm in pool_names for w in nm.split() if len(w) >= 5)
    for t in tasks:
        own = set().union(*(names_of.get(o, set()) for o in replaces_of.get(t["task_id"], ()))) if replaces_of.get(t["task_id"]) else set()
        for nm in names(t.get("prompt", "")):
            if (nm.isupper() and len(nm) <= 6) or (" " not in nm and nm.lower() in COMMON):   # v6b: interface and common words
                continue
            words = [w for w in nm.split() if len(w) >= 5]
            if pool_names[nm] - (1 if nm in own else 0) > 0:
                notes_[t["task_id"]].append(f"name '{nm}' already used in the pool")
            elif any(roots[w[:5].lower()] >= 2 for w in words):
                notes_[t["task_id"]].append(f"name '{nm}' shares a root with several pool names")
    aset = defaultdict(list)                 # v10: two tasks with the same asset set read as one task (review v8)
    for t in tasks + pool:
        if t.get("assets"):
            aset[tuple(sorted(a["file"] for a in t["assets"]))].append(t["task_id"])
    for t in tasks:
        if t.get("assets"):
            others = [o for o in aset[tuple(sorted(a["file"] for a in t["assets"]))] if o != t["task_id"]
                      and o not in replaces_of.get(t["task_id"], ()) and o not in replaced_by.get(t["task_id"], ())]
            if others:
                warns[t["task_id"]].append(f"same asset set as {others[0]}")
    ones = [t for t in tasks if (t.get("meta") or {}).get("detail") == "one_line"]
    terse = sum(len(re.findall(r"[A-Za-z0-9']+", t.get("prompt", ""))) <= 12 for t in ones)
    lines.append(f"- one-liners with 12 words or fewer: {terse} of {len(ones)} (target about a third)")
    op2 = Counter(" ".join(re.findall(r"[a-z]+", t.get("prompt", "").lower())[:2]) for t in tasks)
    _forum = lambda t: any(re.match(r"f[345][-_]", str(sid)) for sid in (t.get("meta") or {}).get("source_ids") or [])
    for t in tasks:
        k = " ".join(re.findall(r"[a-z]+", t.get("prompt", "").lower())[:2])
        if _forum(t):
            continue                                   # v84: forum posters open in their own voice ("I'm trying to…") (writer v82)
        if op2[k] > max(5, 0.03 * n):
            warns[t["task_id"]].append(f"opening '{k}' is used by {op2[k]} tasks in this batch")
    hdr = sum(bool(SPEC_HEADER.search(t.get("prompt", ""))) for t in tasks)
    lines.append(f"- prompts with the format formula sentence (aspect, N seconds): {hdr}")
    openings = Counter(" ".join(re.findall(r"[a-z0-9]+", t.get("prompt", "").lower())[:2]) for t in tasks)
    sec_open = sum(bool(re.match(r"\s*\d+[- ]?(s|sec|second)", t.get("prompt", ""), re.I)) for t in tasks)
    lines.append(f"- openings: top {openings.most_common(5)}; prompts opening with a duration: {sec_open} ({sec_open / max(1, n):.0%})")
    # v44: colours are compared with recent work only. With 3,000+ distinct hexes in the pool, a pool-wide test flags
    # almost every natural colour (writers v28-v43); real requests reuse colours too.
    _itn = lambda t: int((re.match(r"v(\d+)", (t.get("meta") or {}).get("iteration") or "") or [0, 0])[1])
    _recent_n = sorted({_itn(t) for t in pool})[-3:]
    recent = [t for t in pool if _itn(t) in _recent_n]
    recent_ids = {t["task_id"] for t in recent}
    hexes = Counter(h.upper() for t in tasks + recent for h in set(HEX.findall(t.get("prompt", ""))) if not is_grey(h))
    # v6 (audit v1): near-identical colours count as reuse (CIELAB delta E < 5)
    keys = list(hexes)
    near = {h: sum(hexes[o] for o in keys if delta_e(h, o) < 5) for h in keys}
    reused = {h: c for h, c in near.items() if c > 3}
    fam_of = {t["task_id"]: (t.get("meta") or {}).get("target_style_family") for t in tasks + pool}
    pals = [(t["task_id"], palette(t)) for t in tasks]
    pals.extend((tid, pal) for tid, pal in cache.load("palettes") if tid not in batch_ids)
    pals = [(k, p_) for k, p_ in pals if len(p_) >= 3]   # v44: palettes are compared within the same style family only
    batch_ids = {t["task_id"] for t in tasks}
    for i_, (k, p_) in enumerate(pals):
        if k not in batch_ids:
            continue
        for k2, q in pals:
            if k2 == k or k2 in replaced_by.get(k, ()) or k2 in replaces_of.get(k, ()) or fam_of.get(k2) != fam_of.get(k) \
                    or (k2 not in batch_ids and k2 not in recent_ids):   # v46: palettes too are compared with recent work only (writer v44)
                continue
            if sum(any(delta_e(a, b) < 10 for b in q) for a in p_) >= 3:
                warns[k].append(f"palette nearly identical to {k2} (three colours within delta E 10)")
                break
    hex_tasks = [t for t in tasks if HEX.search(t.get("prompt", ""))]
    cream_tasks = [t for t in hex_tasks if any(is_cream(h) for h in HEX.findall(t.get("prompt", "")))]
    lines.append(f"- cream or warm off-white grounds: {len(cream_tasks)} of {len(hex_tasks)} tasks with hex colours (cap 25%)")
    if hex_tasks and len(cream_tasks) / len(hex_tasks) > 0.25:
        for t in cream_tasks:
            warns[t["task_id"]].append("cream ground while cream exceeds 25% of this batch's hex palettes")
    lines.append(f"- hex colours used in more than 3 tasks (this batch plus the last three pool iterations): {dict(sorted(reused.items(), key=lambda x: -x[1])[:12])}")
    for t in tasks:
        hs = [h.upper() for h in set(HEX.findall(t.get("prompt", ""))) if not is_grey(h)]
        hs = [h for h in hs if not is_cream(h)]   # v68: an ivory or cream ground alone is not palette reuse (writer v66)
        if hs and sum(h in reused for h in hs) >= max(1, len(hs) - 1):
            warns[t["task_id"]].append("palette reuses hex colours common in other tasks: " + ", ".join(h for h in hs if h in reused))
    reasons = Counter(re.sub(r"[\d.]+|'.*?'|\(.*", "#", re.sub(r"#[0-9A-Fa-f]{6}", "HEX", r)).strip() for v in fails.values() for r in v)
    lines.append("\n## Tasks claiming coverage by kind\n")
    for kind in ("object", "content", "motion", "style", "composition", "format"):
        lines.append(f"- {kind}: {coverage_tasks[kind]}")
    if coverage_tasks["unrecognized"]:
        lines.append(f"- unrecognized: {coverage_tasks['unrecognized']}")
    lines += ["\n## Failure reasons\n"] + [f"- {k}: {v}" for k, v in reasons.most_common()]
    lines += ["\n## Tasks with hard failures\n"] + [f"- {tid}: " + "; ".join(v) for tid, v in fails.items()]
    lines += ["\n## Warnings\n"] + [f"- {tid}: " + "; ".join(v) for tid, v in warns.items()]
    lines += ["\n## Name notes (usually noise)\n"] + [f"- {tid}: " + "; ".join(v) for tid, v in notes_.items()]
    suffix = "" if path.name == "tasks.jsonl" else "_" + path.stem      # parallel parts do not overwrite each other
    output_dir = args.output_dir or path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    write_text_atomic(output_dir / f"check_report{suffix}.md", "\n".join(lines) + "\n")
    write_text_atomic(output_dir / f"check_fails{suffix}.json", json.dumps(fails, ensure_ascii=False, indent=1))
    print(f"{n} tasks, {len(fails)} failing, {len(warns)} warnings -> {output_dir / f'check_report{suffix}.md'}")


if __name__ == "__main__":
    main()
