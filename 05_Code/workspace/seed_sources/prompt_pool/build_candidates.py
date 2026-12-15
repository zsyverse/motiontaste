"""Collect prompt-pool candidates from the collection rounds and plan the slots of one writing iteration.

    python3 seed_sources/prompt_pool/build_candidates.py --name v1_first_batch --n 240 --seed 1

Writes `candidates.jsonl` (every usable source record after the default filters) and `iterations/<name>/plan.jsonl`
(one slot per task: stream, type, detail, style cue, target family, duration, aspect, shots, source). Sources used by
earlier plans are skipped. Quotas follow SPEC.md section 2. The default filters follow the recommendations in
`seed_sources/crawl_v2/DECISIONS.md`; they only exclude records from the pool and never delete anything.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
import sys  # noqa: E402
sys.path.insert(0, str(HERE))
from pool_io import write_text_atomic
from check_tasks import BRANDS, IP  # noqa: E402  (same brand and franchise lists as the checker)
from duration_rules import normal_video_frames, LONG_DETAIL_CAP, min_timed_blocks, sentences_or_items
ROOT = HERE.parents[1]
SS = ROOT / "seed_sources"
ROUNDS = [(SS / "crawl_v1", "a[0-9]_*.jsonl"), (SS / "crawl_v2", "b[0-9]_*.jsonl"), (SS / "crawl_v3", "c[0-9]_*.jsonl"), (SS / "crawl_v4", "d[0-9]_*.jsonl"), (SS / "crawl_v5", "e[0-9]_*.jsonl"), (SS / "crawl_v6", "f[0-9]_*.jsonl"), (SS / "crawl_v7", "g[0-9]_*.jsonl"), (SS / "crawl_v8", "h[0-9]_*.jsonl"),
          (SS / "crawl_v9", "i[0-9]*_videos.jsonl"), (SS / "crawl_v10", "j[0-9]*_videos.jsonl")]   # v139: crawl_v10, videos kept locally
#   # v96: crawl_v7 (agy g1, Codex g2)   # v72: crawl_v5 collected by Codex (user, 2026-11-28)

TYPE_SHARE = {1: 12, 2: 12, 3: 13, 4: 12, 5: 9, 6: 10, 7: 7, 8: 9, 9: 5, 10: 4, 11: 7}
DETAIL = {"one_line": 25, "short_brief": 35, "structured_brief": 25, "full_spec": 15}
CUE = {"none": 30, "mood": 25, "named_style": 15, "reference": 10, "tokens": 20}
ASPECT = {"16:9": 55, "9:16": 30, "1:1": 15}
CANVAS = {"16:9": (1920, 1080), "9:16": (1080, 1920), "1:1": (1080, 1080)}
DUR = {"short": (35, [4, 5, 6, 8]), "mid": (40, [10, 12, 15]), "long": (25, [20, 24, 30])}
# v4 (review v1: "durations ignore content"): duration ranges by video type and by detail; a slot draws from the
# intersection. Judgment, adjusted from what the types usually run to (lower thirds a few seconds, explainers longer).
DUR_STEPS = [4, 5, 6, 8, 10, 12, 15, 20, 24, 30]
TYPE_DUR = {1: (8, 30), 2: (8, 30), 3: (10, 30), 4: (8, 24), 5: (5, 20), 6: (4, 10), 7: (4, 10), 8: (5, 15), 9: (4, 15),
            10: (10, 30), 11: (4, 12)}
DETAIL_DUR = {"one_line": (4, 8), "short_brief": (4, 15), "structured_brief": (8, 30), "full_spec": (15, 30)}   # v27: full_spec from 15 s
# F11 draft targets. Ranges and rationale are in SPEC 3.4.
DUR_LONG = {"31-60": (45, [35, 40, 45, 50, 60]), "61-120": (35, [75, 90, 105, 120]),
            "121-300": (20, [150, 180, 240, 300])}
TYPE_DUR_LONG = {1: 180, 2: 300, 3: 300, 4: 300, 5: 60, 8: 120, 9: 90, 10: 300}
DETAIL_LONG = {"one_line": 5, "short_brief": 20, "structured_brief": 40, "full_spec": 35}
STREAM_LONG = {"S1": 25, "S2": 30, "S4": 45}
SECONDS_PER_POINT = 12


def crawl_video(c):
    return c.get("round") in ("crawl_v9", "crawl_v10")


def source_duration(c):
    value = c.get("duration_s")
    if isinstance(value, (int, float)) and value > 30 and c["stream"] == "S2":
        if crawl_video(c):
            return min(300, max(35, 5 * int(value / 5 + .5)))
        first_step = 125 if value > 120 else 65 if value > 60 else 35
        return max(first_step, 5 * int(value / 5 + .5))
    return None


def required_s2_duration(c):
    rounded = source_duration(c)
    required = max(rounded, c["duration_s"]) if rounded else 0
    return min(required, 300) if crawl_video(c) else required


def redraw_s2_details(selected, details, cues, rng):
    """Trade detail/cue pairs when possible so fixed timings preserve the drawn mix."""
    required = {i: required_s2_duration(src) for i, _, src, _ in selected}
    for i, seconds in required.items():
        cap = LONG_DETAIL_CAP[details[i]]
        if seconds <= cap:
            continue
        donors = [j for j, other in required.items() if other <= cap and LONG_DETAIL_CAP[details[j]] >= seconds]
        if donors:
            j = rng.choice(donors)
            details[i], details[j] = details[j], details[i]
            cues[i], cues[j] = cues[j], cues[i]
        else:
            choices = [d for d in DETAIL_LONG if LONG_DETAIL_CAP[d] >= seconds]
            details[i] = rng.choices(choices, weights=[DETAIL_LONG[d] for d in choices])[0]
            if details[i] == "full_spec" and cues[i] in ("none", "mood"):
                disclosed = ["tokens", "named_style", "reference"]
                cues[i] = rng.choices(disclosed, weights=[CUE[c] for c in disclosed])[0]


def doc_evidence(record):
    """Text in the offline topic record that a writer can actually show."""
    notes = record.get("notes") or ""
    if notes.startswith(("Vital Articles level", "quality class on the list", "d2l section:",
                         "Wikibooks book listed", "Distill article;", "Share-alike:")):
        notes = ""
    elif notes.startswith("primary category "):
        notes = notes.partition("abstract:")[2]
    parts = [record.get(k) for k in ("title", "concept", "text", "description", "abstract")]
    parts.append(notes)
    # The documented unit and time span describe the scope of one series.
    parts.append(" ".join(str(v) for v in (record.get("unit"), record.get("timespan") or
                                          record.get("reference_period")) if v))
    return "\n\n".join(p.strip() for p in parts if p and p.strip())


def content_points(source):
    text = source.get("text") or ""
    text = re.sub(r"```.*?(?:```|\Z)|https?://\S+", " ", text, flags=re.S)
    # Discussion exports include file listings, standalone citations and form labels.
    text = re.sub(r"^(?:File:.*|Article\(s\):.*|Request:|\[\d+\])\s*$", "", text, flags=re.I | re.M)
    # Mark table rows and section headings as units, including unpunctuated ones.
    text = re.sub(r"^.*\|.*\n[ \t|:-]*---[ \t|:-]*$", "", text, flags=re.M)
    text = re.sub(r"^([^\n]*[|\t][^\n]*|#{1,6} .+|[^\n]{1,80}:|(?:section|chapter|scene)\s+\d+\b.*)$",
                  r"\n\n\1\n\n", text, flags=re.I | re.M)
    units = {" ".join(re.findall(r"\w+", s.casefold())) for s in sentences_or_items(text)}
    return len(units - {"hi", "hello", "thanks", "thank you"})


def preferred_long(c):
    if c["stream"] == "S2":
        return bool(source_duration(c))
    if c["stream"] == "S4":
        return bool("/wiki/" in (c.get("url") or "") or len((c.get("notes") or "").split()) >= 25
                    or c.get("data_url") and re.search(r"series|countries|regional|dataset|breakdown|time series|world development indicators",
                                                        blob(c) + " " + str(c.get("source_list") or ""), re.I))
    text = c.get("text") or ""
    lengths = re.findall(r"\b(\d+(?:\.\d+)?)[- ]*(min(?:ute)?s?|s(?:ec(?:ond)?s?)?)\b", text, re.I)
    return len(text.split()) >= 60 or any(float(n) * (60 if u.lower().startswith("m") else 1) > 30 for n, u in lengths)


FAMILY_W = {f: 1.0 for f in range(1, 21)} | {13: 0.45, 19: 0.6, 20: 0.6}
FAMILIES = ["Swiss", "Editorial", "Minimal", "Big type", "Brutalism", "Flat illustration", "Hand-drawn", "Collage / paper cut-out",
            "Risograph / halftone", "Memphis", "Y2K / acid", "Vaporwave / synthwave", "Glassmorphism / dark tech",
            "Diffuse gradient", "Line art / blueprint", "Bauhaus / Constructivism", "Art Deco", "Pixel art", "Guochao",
            "New Chinese / ink wash"]
# taxonomy section 6: tone -> (best-fit families, also-fit families)
TONES = {"T1": ([2, 3, 17, 20], [1, 4, 13, 14]), "T2": ([1, 2, 6, 15], [3, 4, 13, 16]), "T3": ([13, 15, 12], [1, 3, 4, 11, 14, 18]),
         "T4": ([4, 5, 16], [9, 11, 12, 13, 17, 19]), "T5": ([11, 5, 19], [4, 7, 8, 9, 10, 12, 14]), "T6": ([6, 7, 10], [5, 8, 9, 18, 19]),
         "T7": ([7, 6, 8], [3, 9, 14, 20]), "T8": ([3, 1, 15], [2, 6, 14, 20]), "T9": ([9, 12, 18, 17], [8, 10, 11, 16]),
         "T10": ([20, 19], [2, 3, 4, 6, 8, 9])}
FAMILY_TONES = defaultdict(list)
for t, (best, also) in TONES.items():
    for f in best + also:
        FAMILY_TONES[f].append(t)

# v94: Caveat's informal handwriting clashes with every electronic/retro variant
# in family 12. Other apparent outliers fit at least one of their family's variants.
FONT_EXCLUSIONS = {12: {"Caveat"}}


def pick_font(fam, style_variants, font_use):
    fonts = [f for f in style_variants.get(fam, {}).get("fonts", [])
             if f not in FONT_EXCLUSIONS.get(fam, set())]
    if not fonts:
        raise ValueError(f"No compatible font configured for family {fam}")
    font = min(fonts, key=lambda f: font_use[(fam, f)])
    font_use[(fam, font)] += 1
    return font


def infeasible_animation(r):
    """Screen full raw requests/captions before truncation, for S1/S2 only.

    Require phrases or co-occurring concepts, not isolated 'human', '3D', or
    'footage' tokens. Simple figures and UI/game avatars remain usable.
    """
    if r.get("kind") not in ("request", "video_ref"):
        return False
    text = " ".join(str(r.get(k) or "") for k in ("text", "caption"))
    # Explicit exclusions are not requests for those media, including lists.
    text = re.sub(r"\b(?:no|without|avoid|do not (?:use|add|include)|don't (?:use|add|include))\b"
                  r"[^.!?\n]{0,160}?\b(?:live[- ]action(?: footage)?|stock (?:video|footage)|3[dD](?: characters?)?)\b",
                  "", text, flags=re.I)
    if re.search(r"\blive[- ]action\b|\b(?:real[- ]world|filmed|camera[- ]shot) (?:footage|video)\b|"
                 r"\b(?:real[- ]life|live[- ]action) clips?\b|"
                 r"\bfootage (?:of|showing) (?:real |actual )?(?:people|actors|a man|a woman)\b|实拍(?:视频|镜头|素材)?", text, re.I):
        return True
    # Stock backgrounds can themselves be motion graphics. Require a footage
    # request, not promotional boilerplate about a library of stock clips.
    if re.search(r"\b(?:use|using|include|including|over|mix of|faceless)\b[^.!?\n]{0,60}\bstock (?:video|footage)\b", text, re.I):
        return True
    dimensional = r"(?:3[- ]?d|three[- ]dimensional|cgi)"
    character = r"(?:characters?|humans?|people|persons?|men|women|man|woman|boys?|girls?|avatars?|creatures?|robots?)"
    if re.search(r"\b" + dimensional + r"\s+(?:(?:animated|rendered|realistic|articulated|human|cartoon|environment|scene|animation|showing|featuring|with|a|two|and)\s+){0,8}"
                 + character + r"\b|\b" + character + r"\s+(?:(?:are|is|will be|should be)\s+)?(?:(?:animated|rendered|modelled|modeled)\s+)?in "
                 + dimensional + r"\b|(?:三维|3D)(?:动画)?(?:角色|人物)", text, re.I):
        return True
    humans = re.search(r"\b(?:people|persons|humans|men|women|children|crowd|couple|family|friends|dancers|actors)\b|"
                       r"\b(?:two|three|four|five|several|multiple|many|group of|pair of) (?:human |realistic )?(?:characters|figures|customers)\b|多人|人群", text, re.I)
    humans = humans or len(set(re.findall(r"\b(?:man|woman|boy|girl)\b", text.lower()))) >= 2
    realism = re.search(r"\b(?:photo[- ]?realistic|realistic|lifelike|life[- ]like|anatomically accurate|real human)\b|写实|真人", text, re.I)
    bodily_action = r"(?:walk(?:s|ed|ing)?|talk(?:s|ed|ing)?|danc(?:e|es|ed|ing)|interact(?:s|ed|ing)?|drink(?:s|ing)?|sit(?:s|ting)?|greet(?:s|ed|ing)?|handoff|handing)"
    action = re.search(r"\b(?:animat\w*|" + bodily_action + r")\b|动画|行走|交谈", text, re.I)
    # Also catch the rejected v90 cafe scene, even when labelled '2d'. Do not
    # confuse prose about a person, an audience, or a web site with choreography.
    staged = re.search(r"\b(?:man|woman|boy|girl|person|customer|waiter|waitress)\b", text, re.I)
    choreography = re.search(r"\b(?:people|men|women|children|crowd|couple|man|woman|boy|girl|person|customers?)\b"
                             r"[^.!?\n]{0,80}\b" + bodily_action + r"\b", text, re.I)
    simple = re.search(r"stick[- ]figures?|pictograms?|silhouettes?|simple (?:flat )?(?:figures|icons)|火柴人|剪影", text, re.I)
    return bool(humans and action and (realism or (staged and choreography and not simple)))


# default filters (DECISIONS.md recommendations); every exclusion is counted in the summary
FILTERS = {
    "F12 licence outside the accepted list (crawl_v9; awaiting user)": lambda r: crawl_video(r) and video_licence_class(r.get("license")) == "other",
    "B2 scraper-declared CC0": lambda r: r.get("source") in ("nyuuzyou/hailuoai", "nyuuzyou/klingai") or str(r.get("id", "")).startswith("b2-sharegpt"),
    "F1 scraper-declared licence on Midjourney prompts (like B2; awaiting user)": lambda r: "vivym/midjourney" in str(r.get("source") or "") + str(r.get("url") or ""),
    "B5 TED licence unverified": lambda r: r.get("agent") == "b3_tenders" and "ted.europa.eu" in (r.get("url") or "") and r.get("license") == "unverified",
    "C1 asks for 3D": lambda r: bool(r.get("asks_3d")),
    "B3 Vript captions": lambda r: "Vript" in str(r.get("license")),
    "C3 3D or TV cartoon": lambda r: r.get("agent") == "b6_video_captions" and (
        bool(re.search(r"\b3d\b|\bcgi\b|three-dimensional|\brender", r.get("caption") or "", re.I)) or (
            r.get("animation_kind") == "2d_character" and not re.search(r"\bflat\b|simple|minimal|paper|cut-?out|hand-drawn|doodle", r.get("caption") or "", re.I))),
    "B7 PD mark by unnamed uploader": lambda r: "unnamed uploader" in (r.get("notes") or ""),
    "B9 third-party credits": lambda r: r.get("agent") == "b5_videos_public" and bool(re.search(r"third[- ]party|end card (credits|shows)|in cooperation", r.get("notes") or "", re.I)),
    "E1 Stack Exchange ai-train=no": lambda r: r.get("agent") == "c1_se_requests" or (r.get("agent") == "a7_requests" and r.get("source") == "stackexchange"),
    "v6 gambling, tobacco or drugs": lambda r: bool(re.search(r"casino|gambl|betting odds|cigarette|smoking|vape|vaping|cannabis|marijuana|cocaine",
                                                             (r.get("text") or "") + " " + (r.get("caption") or ""), re.I)),
    "v24 celebrity or criminal topic": lambda r: r.get("agent") == "b9_doc_topics" and bool(re.search(r"\b(?:singer|rapper|band|actor|actress|footballer|drug lord|cartel|gangster|serial killer|elvis|pink floyd|escobar|beatles|film\)|sexual|sex\b|porn)\b", (r.get("title") or "") + " " + (r.get("notes") or ""), re.I)),
    "v30 film, meme, franchise or residual series": lambda r: bool(re.search(r"spongebob|\btrilog(?:y|ies)\b|\bmemes?\b|star wars|harry potter|lord of the rings|marvel|pok[eé]mon|disney|pixar|minecraft|fortnite|\bresidual\b|\bfilm\)|battle map",
                                                                        (r.get("text") or "") + " " + (r.get("title") or "") + " " + (r.get("caption") or ""), re.I)),
    "v34 war or military footage (S1/S2)": lambda r: r.get("agent") != "b9_doc_topics" and bool(re.search(r"\bmilitary\b|\bsoldiers?\b|\btroops\b|\bbattle(?:field)?s?\b|\bmissiles?\b|warplane|fighter jet|\btanks? (?:roll|fire|advance)|war map|\bbomb(?:s|ing)?\b", " ".join(str(r.get(k) or "") for k in ("text", "caption", "title")), re.I)),
    "v94 infeasible human animation, live action or 3D characters (S1/S2)": infeasible_animation,
    "v35 d1 licence unverified (awaiting user)": lambda r: str(r.get("id", "")).startswith("d1") and r.get("license") == "unverified",
    "v39 S2 data-viz of a real or grave topic": lambda r: r.get("agent") in ("b5_videos_public", "b6_video_captions") and bool(re.search(r"\bmap\b|\bchart\b|\bgraph\b|\bplot\b|data visuali", r.get("caption") or "", re.I)) and bool(re.search(r"nuclear|weapon|warhead|deaths?|casualt|refugee|pandemic|covid|election|war\b|conflict|disaster|earthquake|population|gdp|emission", r.get("caption") or "", re.I)),
    "v41 political, extremist or epidemic topic (S1/S2)": lambda r: r.get("agent") != "b9_doc_topics" and bool(re.search(r"\bnazi|hitler|swastika|thule|occult|\bisrael|palestin|\bgaza\b|ukrain|\brussia|\belection|\bcovid|coronavirus|\bpandemic|\bun (?:resolution|condemn)|condemnation|kyiv|kiev|donbas|crimea|kharkiv|mariupol|\bsyria|aleppo|yemen|darfur|kashmir|war sites?|front ?line", " ".join(str(r.get(k) or "") for k in ("text", "caption", "title")), re.I)),   # writer v40
    "v9 sensitive indicator": lambda r: bool(re.search(r"wife[- ]beating|violence against women|domestic violence|intimate partner|female genital|child marriage|suicide|homicide|self-harm", " ".join(str(r.get(k) or "") for k in ("title", "text", "caption", "notes")), re.I)),   # v32: caption and notes too
    "F7 no licence on source text (user decision 2026-11-29)": lambda r: lic_class(r.get("license")) == "none",
    "E10 atrocity or violence topic": lambda r: bool(re.search(r"pol pot|khmer rouge|killing fields|holocaust|genocide|terroris[tm]|massacre|\bexecutions?\b|mass shooting|suicide bomb|ethnic cleansing",
                                                              (r.get("text") or "") + " " + (r.get("title") or "") + " " + (r.get("caption") or ""), re.I)),
}
CHINESE_SUBJECT = re.compile(r"chin(a|ese)|lunar new year|spring festival|mid-autumn|dragon boat|lantern|calligraph|kung ?fu|"
                             r"\btea\b|dumpling|panda|zodiac|qipao|hanfu|silk road|great wall|beijing|shanghai|guangzhou|"
                             r"chengdu|hong kong|taiwan|[\u3400-\u9fff]", re.I)
CHINESE_TOPIC = re.compile(CHINESE_SUBJECT.pattern.replace("|[\\u3400-\\u9fff]", "") + r"|中国|中华|春节|中秋|端午|元宵|国潮|汉服|旗袍|书法|水墨|京剧|故宫|长城|熊猫|茶|饺子|生肖", re.I)
SERIES_CAP = 10
# v64 (review v60): colour position and timing notation are separate hints, each value names a position, not a phrasing,
# and writers get no example wording to copy.
COLOUR_POS = ["colours named where each element first appears in the text", "colours given by the requester before the timing",
              "colours gathered in one sentence after the timing", "colours split: ground and ink up front, element colours in the action"]
TIMING = ["second ranges", "clock times", "start points only", "times inside full sentences", "a list of on-screen texts, then the timing"]
FORMS = TIMING   # kept for revise scripts that import FORMS
ENDINGS = ["the last action itself", "a loop back to the opening frame", "one pacing or easing note",
           "the last action itself", "where it will be shown", "a short hold on the final frame"]
MOOD_PLACES = ["carried by the requester's situation, with one phrase that conveys it", "inside a sentence about the content, partway through the text",
               "in the requester's last sentence of the text", "in the requester's first sentence of the text"]   # v78: positions in the TEXT, not moments in the video (review v74)
LAYOUTS = {
    "structured_brief": ["one paragraph", "two paragraphs", "three short paragraphs",
                         "a short intro plus a numbered list", 'a short intro plus "- " bullets',
                         "a requester's message with an aside in brackets"],
    "full_spec": ["intro plus timed lines", "prose with times inside",
                  "intro plus a style note plus timed lines", "one dense paragraph",
                  "a list of on-screen texts, then timing"],
}
HINT_I = {"form": 0, "mood": 0, "colour": 0, "structured_brief_layout": 0, "full_spec_layout": 0}


def next_layout(detail, hints):
    """Rotate shapes without changing timing notation or colour placement.

    Colour sentences can sit before/after the timing within a dense paragraph;
    a separate style note need not contain colours (it can cover type/motion).
    """
    layouts = LAYOUTS[detail]
    key = detail + "_layout"
    timing = hints.get("timing_hint")
    for offset in range(len(layouts)):
        index = (HINT_I[key] + offset) % len(layouts)
        layout = layouts[index]
        if detail == "full_spec":
            if timing == "times inside full sentences" and layout not in ("prose with times inside", "one dense paragraph"):
                continue
            # This existing timing hint also prescribes a list-first shape.
            if timing == TIMING[-1] and layout != layouts[-1]:
                continue
        HINT_I[key] += offset + 1
        return layout
    raise ValueError(f"No compatible layout for {detail}: {timing}")


ANCHOR_HUES = ["teal", "olive", "plum", "ochre", "moss green", "slate blue", "coral", "indigo", "rust", "sage", "mustard",
               "aubergine", "petrol blue", "terracotta", "forest green", "lilac", "brick", "sea green", "mauve", "bronze",
               "emerald", "magenta", "tangerine", "turquoise", "violet", "lime", "scarlet", "sky blue"]   # v34: saturated hues too (review v30)
NO_ANCHOR_FAMS = {4, 5, 9, 10, 11, 12, 15, 17, 19, 20}   # v36: also Big type, punk zine/brutalism, riso, blueprint (writer v34)   # v34: Memphis, Y2K, synthwave, Art Deco, Guochao, ink wash have defining colours
anchor_use = __import__("collections").Counter()
# v6 (audit v1): subject and requester per slot, premise caps, S4 indicator de-duplication, style rotation, subtype draws
SUBJECTS = ["企业", "科技", "金融", "教育", "医疗", "餐饮", "旅行", "时尚", "体育", "游戏", "儿童", "公益", "文化艺术", "个人/生活",
            "媒体/创作者", "其他"]
SUBJECT_W = {s: 1.0 for s in SUBJECTS} | {"文化艺术": 0.6, "教育": 0.6, "其他": 0.5, "时尚": 1.4, "旅行": 1.4, "金融": 1.3,
                                         "医疗": 1.3, "个人/生活": 1.3, "媒体/创作者": 1.3}
REQUESTERS = ["an individual", "a family", "a freelancer passing on a client brief", "a small business", "a chain or large company",
              "a B2B software company", "a public body", "an NGO", "a teacher", "a creator or streamer", "a club or community group",
              "an agency"]
PATTERNS = ["description", "list", "sequence", "comparison", "cause-effect", "problem-solution", "reveal", "narrative"]
TRANSITIONS = ["hard cut", "fade", "slide", "wipe", "zoom", "morph", "match cut", "camera move"]
ENTRANCES = ["a wipe or mask reveal", "a drawn-on path", "a rotation", "growth from a point"]
PREMISE_KEYS = {
    "subscribe": r"subscrib|like (?:and|&) follow|\bfollow (?:us|button)|bell icon",
    "new_year": r"new year|countdown to midnight",
    "halloween": r"hallowe?en|pumpkin",
    "birthday": r"birthday",
    "wiki": r"\bwiki(?:media|pedia|data)?\b|encyclopa?edia|kiwix|vikidia",
    "space": r"\bnasa\b|hubble|\beso\b|telescope|observatory|planetarium|expedition",
    "periodic_table": r"periodic table",
    "nobel": r"\bnobel\b",
    "esports": r"e-?sports",
    "tea": r"\btea\b|teahouse",
    "watersport": r"kayak|\bsurf|sailing|rowing club|paddle",
    "lobby": r"\blobby\b|waiting room|reception screen",
}
PREMISE_CAP = {"new_year": (6, 25), "birthday": (6, 25)}       # (per batch, pool total); the rest (2, 8)
SUBTYPE_KEYS = {1: r"coupon|% off|discount|hiring|testimonial|donat", 2: r"release|changelog|onboarding|checkout|before.?after|prompt",
                3: r"flowchart|decision tree|whiteboard|step[- ]by[- ]step", 4: r"\bmap\b|race|ranking|timeline",
                5: r"letters made of|lyric|quote|typewriter", 6: r"trailer|neon sign|title card",
                7: r"loading|progress bar|alert|lower third|notification", 8: r"award|annual meeting|wedding|graduation|anniversary",
                9: r"formation|bracket|scoreboard|line-?up|leaderboard|\bhud\b", 10: r"\bchat\b|comic|pixel|fable|bedtime",
                11: r"glitch|\bcrt\b|kaleidoscope|generative"}        # C6: at most this many S2 sources per author or series


def lic_class(lic) -> str:
    s = str(lic or "").strip()
    if not s or s.lower() == "none":
        return "none"
    if "unverified" in s.lower():
        return "unverified"
    if "PRC-official" in s:
        return "official"
    if re.search(r"\bNC\b|-NC-|NonCommercial|academic|Academic", s):
        return "nc"
    if "GPL" in s:
        return "gpl"
    if re.search(r"\bND\b|-ND", s):
        return "nd"
    if re.search(r"^(MIT|Apache|BSD|ISC|MPL|Unlicense|CC0|CC-BY|ODC-BY|OGL|public[- ]domain|zlib|PD|政府資料開放)", s, re.I):
        return "open"
    return "other"


def video_licence_class(lic):
    """Accepted grants for crawl_v9 caption sources, including ported CC licences."""
    label = re.sub(r"[-\s]+", "-", str(lic or "").strip().upper())
    if re.fullmatch(r"PUBLIC-DOMAIN(?:-DEDICATION|-\((?:NASA|US-GOVERNMENT|UNLICENSE)\))?|"
                    r"CC0(?:-1\.0)?|MIT|APACHE-2\.0|BSD(?:-[0-4]-CLAUSE)?|ISC", label):
        return "open"
    cc = re.fullmatch(r"CC-BY(?P<nc>-NC)?(?:-SA)?(?:-(?:[1-4]\.0|2\.5)(?:-(?!ND$|NC$|SA$)(?:[A-Z]{2}|IGO))?)?", label)
    if cc:
        return "nc" if cc["nc"] else "open"
    return "other"


def video_groups(src):
    """Count joint agency credits and each supplied series/cluster once per plan."""
    if not crawl_video(src):
        return
    author = " ".join((src.get("author") or "").casefold().split())
    if author:
        institutions = [name for name, pattern in VIDEO_INSTITUTIONS.items() if pattern.search(author)]
        for name in institutions or [author]:
            yield ("author", name), 150
    for kind, keys in (("series", ("series", "series_id")), ("topic", ("topic_cluster", "topic_cluster_id", "topic"))):
        names = set()
        for key in keys:
            value = src.get(key)
            for name in value if isinstance(value, list) else [value]:
                if name is not None and str(name).strip():
                    names.add(" ".join(str(name).casefold().split()))
        for name in sorted(names):
            yield (kind, name), 12


VIDEO_INSTITUTIONS = {name: re.compile(r"\b(?:" + aliases + r")\b") for name, aliases in {
    "nasa": "nasa|national aeronautics and space administration",
    "esa": "esa|european space agency",
    "eso": "eso|european southern observatory",
    "noaa": "noaa|national oceanic and atmospheric administration",
    "usgs": "usgs|united states geological survey",
}.items()}


def ints(values) -> list[int]:
    out = []
    for v in values or []:
        try:
            out.append(int(v))
        except (TypeError, ValueError):
            pass
    return out


def load() -> list[dict]:
    recs = []
    for d, pat in ROUNDS:
        if not d.exists():
            continue
        for f in sorted(d.glob(pat)):
            for line in f.read_text().splitlines():
                if line.strip():
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if "kind" in r:
                        r["round"] = d.name
                        r["agent"] = f.stem
                        recs.append(r)
    return recs


def candidates(recs: list[dict]) -> tuple[list[dict], Counter]:
    dropped, out = Counter(), []
    series = Counter()
    for r in recs:
        kind, use = r.get("kind"), r.get("use")
        if kind == "request" and use == "prompt_ideas":
            stream = "S1"
        elif kind == "video_ref" and use == "video_caption" and (r.get("caption") or r.get("contact_sheet") or r.get("entry_id") and r.get("text")):
            stream = "S2"
        elif (kind == "doc_topic" and use == "doc_topic") or (kind == "doc_source" and use not in ("reference_only", None)):
            stream = "S4"
        else:
            continue
        hit = next((name for name, f in FILTERS.items() if f(r)), None)
        if hit:
            dropped[hit] += 1
            continue
        if stream == "S1" and len(re.findall(r"\w+", r.get("text") or "")) < 4:
            dropped["v24 S1 request too short to carry a premise"] += 1
            continue
        if stream == "S1" and r.get("human_made") == "likely_generated":
            dropped["E3 request likely written by a model"] += 1
            continue
        if stream == "S1" and r.get("agent") == "c3_oss_briefs":
            repo = re.sub(r"(https://github\.com/[^/]+/[^/]+).*", r"\1", r.get("url") or "")
            if series[repo] >= 3:
                dropped["E4 at most 3 briefs per repository"] += 1
                continue
            series[repo] += 1
        if stream in ("S1", "S4") and (BRANDS.search((r.get("title") or "") + " " + (r.get("text") or "")) or IP.search((r.get("title") or "") + " " + (r.get("text") or ""))):
            dropped["v14 topic or request is a brand or franchise"] += 1
            continue
        if stream == "S2" and (BRANDS.search(r.get("caption") or "") or IP.search(r.get("caption") or "")):
            dropped["v6 S2 caption names a brand or a famous franchise"] += 1
            continue
        if stream == "S2" and not r.get("entry_id") and not r.get("contact_sheet") and len(re.findall(r"\w+", r.get("caption") or "")) < 15:
            dropped["v2 S2 caption under 15 words, no frames"] += 1
            continue
        if stream == "S2" and not crawl_video(r):
            key = (r.get("author") or "").strip().lower()      # no author (dataset clips): no series cap
            cap_ = 3 if str(r.get("agent") or "").startswith(("f2_", "f6_")) else SERIES_CAP   # v82: crawl_v6 channels at most 3 (review v78)
            if key and series[key] >= cap_:
                dropped["C6 series cap"] += 1
                continue
            series[key] += 1
        c = {"round": r.get("round"), "cand_id": r["id"], "stream": stream, "agent": r["agent"], "licence": r.get("license"), "licence_class": lic_class(r.get("license")),
             "language": r.get("language") or "en", "video_types": ints(r.get("video_types")), "style_families": ints(r.get("style_families")),
             "url": r.get("url"), "title": r.get("title")}
        if stream == "S1":
            c |= {"text": (r.get("text") or "")[:3000], "detail": r.get("detail"), "style_cue": r.get("style_cue"), "duration_s": r.get("duration_s"),
                  "aspect": r.get("aspect"), "origin": r.get("origin"), "source": r.get("source"), "human_made": r.get("human_made"),
                  "subject": r.get("subject"),
                  "year": r.get("year")}
        elif stream == "S2":
            if r.get("entry_id"):
                c.update({k: r[k] for k in ("entry_id", "text", "brand_names", "stage_count", "aspect",
                          "notes", "licence_note", "licence_evidence", "reference_url_not_fetched") if k in r})
            sheet = r.get("contact_sheet")
            caption = r.get("caption") or ""
            if crawl_video(r):
                sheets = [sheet] if isinstance(sheet, str) else sheet or []
                sheet = [str(ROOT / path) for path in sheets]
                sections = r.get("sections") or []
                c.update(sections=sections, stage_count=len(sections), brand_names=r.get("brand_names") or [],
                         aspect=r.get("aspect"), film_language=r.get("language"),
                         language="zh" if (r.get("language") or "").casefold().split("-")[0] == "zh" else "en",
                         licence_class=video_licence_class(r.get("license")))
                for family in r.get("style_families") or []:
                    # Some collectors use taxonomy names with an explanatory suffix.
                    if isinstance(family, str):
                        for number, name in enumerate(FAMILIES, 1):
                            if (family == name or family.startswith(name + " / ")) and number not in c["style_families"]:
                                c["style_families"].append(number)
                c.update({k: r[k] for k in ("series", "series_id", "topic_cluster", "topic_cluster_id", "topic",
                                            "license_evidence", "video_license", "dataset_url") if k in r})
            else:
                sheet = str(ROOT / sheet) if sheet else None
                caption = caption[:1500]
            c |= {"caption": caption, "caption_source": r.get("caption_source"),
                  "contact_sheet": sheet, "local_path": r.get("local_path"), "platform": r.get("platform"),
                  "duration_s": r.get("duration_s"), "shots": r.get("shots"), "animation_kind": r.get("animation_kind"), "author": r.get("author"),
                  "start_s": r.get("start_s"), "end_s": r.get("end_s")}
        else:
            c |= {"domain": r.get("domain"), "data_url": r.get("data_url"), "source_list": r.get("source_list"),
                  "notes": (r.get("notes") or "")[:300],
                  "types_ok": [3] + ([4] if r.get("data_url") and lic_class(r.get("license")) == "open" else [])
                              + ([10] if r.get("domain") == "D06" else [])}     # v4: history topics can be told as stories
        out.append(c)
    return out, dropped


def pack_candidates() -> list[dict]:
    """S3: each asset pack (assets/asset_packs.jsonl) is one candidate; its files come from assets/assets.jsonl."""
    lib_f, pack_f = HERE / "assets" / "assets.jsonl", HERE / "assets" / "asset_packs.jsonl"
    if not (lib_f.exists() and pack_f.exists()):
        return []
    lib = {}
    for line in lib_f.read_text().splitlines():
        if line.strip():
            a = json.loads(line)
            lib[a["file"]] = a
    out = []
    for line in pack_f.read_text().splitlines():
        if not line.strip():
            continue
        p = json.loads(line)
        files = [lib[f] for f in p.get("files", []) if f in lib]
        if not files:
            continue
        lics = sorted({f.get("licence") or "" for f in files})
        for k in (1,):                                     # v9: one task per pack per round (writer v8)
          out.append({"cand_id": f"{p['pack_id']}#{k}", "stream": "S3", "agent": "s3_assets", "licence": "; ".join(lics),
                    "licence_class": "open" if all(lic_class(x) == "open" for x in lics) else "other", "language": "en",
                    "video_types": ints(p.get("video_types")), "style_families": [], "url": None, "title": p.get("idea"),
                    "idea": p.get("idea"), "licence_summary": p.get("licence_summary"),
                    "assets": [{"file": f["file"], "width": f["width"], "height": f["height"], "kind": f.get("kind"),
                                "description": f.get("description"), "attribution": f.get("attribution")} for f in files]})
    return out


def exact_counts(weights: dict, n: int, rng: random.Random) -> list:
    """Largest-remainder allocation of n items over weighted keys, returned shuffled."""
    total = sum(weights.values())
    raw = {k: n * w / total for k, w in weights.items()}
    counts = {k: int(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: raw[k] - counts[k], reverse=True)[: n - sum(counts.values())]:
        counts[k] += 1
    items = [k for k, c in counts.items() for _ in range(c)]
    rng.shuffle(items)
    return items


def weight(c: dict, stream: str) -> float:
    if stream == "S1":
        w = {"open": 3, "none": 2, "official": 1.5, "nc": 1, "gpl": 1, "unverified": 0.5}.get(c["licence_class"], 0.5)
        if c.get("human_made") == "unknown" and isinstance(c.get("year"), int) and c["year"] >= 2025:
            w *= 0.6                                    # recent texts of unknown origin are often agent-written (c3 finding)
        return w * {"en": 1.0, "zh": 0.25}.get(c["language"], 0.5)
    if stream == "S2":
        return (3 if c.get("contact_sheet") else 1) * (1.5 if c["licence_class"] == "open" else 1)
    return {"en": 1.0, "zh": 0.15}.get(c["language"], 0.3)


def grams(text: str) -> set:
    w = re.findall(r"[a-z0-9]+", (text or "").lower())
    return {" ".join(w[i:i + 3]) for i in range(max(0, len(w) - 2))}


def blob(c: dict) -> str:
    return " ".join(str(c.get(k) or "") for k in ("text", "caption", "title", "idea"))


FORUM_STOP = set("the a an and or of to in on with for at it is as by from that then this these those "
                 "there their they them my your our its are was were be been being have has had do does did "
                 "can could would should will if but so not no yes any all some each every one two three "
                 "how what when where why who which i im ive me we you he she his her am also just very "
                 "hi hello thanks thank please help want need trying tried using use used get make create "
                 "like know possible way work working code example project question problem issue "
                 "something anything anyone someone really still now here about into out up down".split())


def forum_host(c):
    if c.get("stream") != "S1" or not str(c.get("agent") or "").startswith(("f3_", "f4_", "f5_", "g1_", "g2_")):
        return None
    raw = c.get("url") or c.get("source") or ""
    host = urlsplit(raw if "://" in raw else "//" + raw).hostname
    return host.lower().removeprefix("www.") if host else None


def forum_topics(cands):
    """Connected TF-IDF cosine clusters (>= .5), plus rare content bigrams.

    A candidate may carry multiple bigram topics: do not transitively merge
    unrelated topics just because a forum post mentions both of them.
    """
    docs = {}
    bigrams = {}
    for c in cands:
        if not forum_host(c):
            continue
        words = re.findall(r"[a-z]+", blob(c).lower())
        words = [w if w in FORUM_STOP else w[:-3] + 'y' if len(w) > 4 and w.endswith('ies')
                 else w[:-1] if len(w) > 3 and w.endswith('s') and not w.endswith('ss') else w for w in words]
        docs[c["cand_id"]] = Counter(w for w in words if len(w) > 2 and w not in FORUM_STOP)
        bigrams[c["cand_id"]] = {a + " " + b for a, b in zip(words, words[1:])
                                  if a not in FORUM_STOP and b not in FORUM_STOP and len(a) > 2 and len(b) > 2}
    df = Counter(w for doc in docs.values() for w in doc)
    bg_df = Counter(b for bs in bigrams.values() for b in bs)
    parent = {cid: cid for cid in docs}

    def root(cid):
        while parent[cid] != cid:
            parent[cid] = parent[parent[cid]]
            cid = parent[cid]
        return cid

    vectors = {}
    postings = defaultdict(list)
    for cid, doc in docs.items():
        vec = {w: (1 + math.log(n)) * (1 + math.log((1 + len(docs)) / (1 + df[w]))) for w, n in doc.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1
        vec = {w: v / norm for w, v in vec.items()}
        scores = Counter()
        for w, v in vec.items():
            for other in postings[w]:
                scores[other] += v * vectors[other][w]
        for other, score in scores.items():
            if score >= .5:
                parent[root(cid)] = root(other)
        vectors[cid] = vec
        for w in vec:
            postings[w].append(cid)
    rare_limit = max(3, int(len(docs) * .10))  # health-bar variants span ~6% of current forum records
    return {cid: {"cosine:" + root(cid)} | {"bigram:" + b for b in bigrams[cid] if 2 <= bg_df[b] <= rare_limit}
            for cid in docs}


def balance_forums(selected, replace):
    """Use the actual S1 denominator; replace an overfull host before dropping.

    Dropping can shrink the denominator, so recompute until all hosts fit.
    Never pad the denominator with requested slots that could not be filled.
    """
    dropped = 0
    while True:
        counts = Counter(forum_host(src) for _, _, src, stream in selected if stream == "S1" and forum_host(src))
        limit = max(12, sum(stream == "S1" for _, _, _, stream in selected) // 5)
        over = {host for host, count in counts.items() if count > limit}
        if not over:
            return selected, dropped
        idx = next(i for i in range(len(selected) - 1, -1, -1) if forum_host(selected[i][2]) in over)
        i, t, old, stream = selected[idx]
        new = replace(t, old, counts, limit)
        if new:
            selected[idx] = (i, t, new, stream)
        else:
            selected.pop(idx)
            dropped += 1


def stem(title: str) -> str:
    t = re.sub(r"\(.*?\)", " ", (title or "").lower())
    t = re.sub(r"\b(rural|urban|current|constant|us\$|lcu|quintile|1st|2nd|3rd|4th|5th|total|male|female|of|the|in|and)\b", " ", t)
    return " ".join(t.split())


def pick(pool: list[dict], used: set, rng: random.Random, picked_s2: list | None = None, k: int = 1, blocked=None, take=None):
    """Weighted draw without replacement; for S2, skip sources whose caption repeats one already drawn in this batch;
    `blocked(c)` rejects a candidate (premise caps, indicator stems), `take(c)` books it."""
    avail = [c for c in pool if c["cand_id"] not in used]
    out = []
    for _ in range(40):
        if not avail or len(out) == k:
            break
        c = rng.choices(avail, weights=[weight(x, x["stream"]) for x in avail])[0]
        avail.remove(c)
        if blocked is not None and blocked(c):
            continue
        if picked_s2 is not None and c["stream"] == "S2":
            g = grams(c.get("caption") or c.get("title"))
            if g and any(len(g & o) / max(1, min(len(g), len(o))) >= 0.6 for o in picked_s2):
                continue
            picked_s2.append(g)
        used.add(c["cand_id"])
        out.append(c)
        if take is not None:
            take(c)
    return (out[0] if out else None) if k == 1 else out


def reservation_rows(path):
    # Active writers may be appending the final JSON record. Retry a complete
    # snapshot rather than silently treating an unparsed source as available.
    for attempt in range(5):
        try:
            return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        except (json.JSONDecodeError, UnicodeDecodeError):
            if attempt == 4:
                raise
            time.sleep(0.1 * (attempt + 1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--n", type=int, default=240)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--long", action="store_true")
    ap.add_argument("--coverage", action="store_true", help="allocate aggregate coverage targets to independent sources")
    ap.add_argument("--style-first", action="store_true",
                    help="with --coverage: every slot gets a disclosed style cue and a benchmark style category first (v117)")
    ap.add_argument("--style-set", choices=["bench", "related", "both"], default="bench",
                    help="with --style-first: benchmark style categories, labels from related datasets (v120), or both")
    ap.add_argument("--style-alternatives", action="store_true",
                    help="with --style-first: also offer two alternative style categories per slot (v124)")
    ap.add_argument("--style-cap", type=int, help="with --style-first: most slots one style category may take")
    ap.add_argument("--round", choices=[d.name for d, _ in ROUNDS])
    ap.add_argument("--streams", default="S1,S2,S3,S4")
    ap.add_argument("--s4-types", metavar="T:W,...",
                    help="v137: plan document topics (S4) as these video types with these weights, e.g. 1:15,2:15,7:16; "
                         "each slot gets four alternate topics so the writer can pick one that suits the type")
    output = ap.add_mutually_exclusive_group()
    output.add_argument("--candidates-only", action="store_true", help="rebuild candidates.jsonl without planning")
    output.add_argument("--dry-run", type=Path, metavar="DIR",
                        help="write the plan and any coverage report to DIR/<name>, using the usual source reservations")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    streams = set(args.streams.split(","))

    coverage = None
    if args.coverage and not args.candidates_only:
        from audit.bench_coverage import coverage_plan as cp
        coverage = cp.CoveragePlan(HERE, args.n, args.long, rng, round_name=args.round, style_first=args.style_first)
        streams &= cp.STREAMS[args.long].keys()
        with (HERE / "candidates.jsonl").open() as index:
            cands = [json.loads(line) for line in index if line.strip()]
        dropped = {}
    else:
        records = load()
        cands, dropped = candidates(records)
        cands += pack_candidates()
    if args.long:
        streams &= STREAM_LONG.keys()
    if not streams:
        ap.error("no eligible streams for this mode")
    if args.n < 1:
        ap.error("--n must be positive")
    if not args.dry_run and not coverage:
        write_text_atomic(HERE / "candidates.jsonl", "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cands))
    if args.candidates_only:
        licences = Counter(r.get("license") for r in records if crawl_video(r))
        for licence, count in sorted(licences.items(), key=lambda item: str(item[0])):
            print(f"crawl_v9 {licence!r} -> {video_licence_class(licence)} ({count})")
        print(f"candidates: {len(cands)} ({dict(Counter(c['stream'] for c in cands))}); dropped by filters: {dict(dropped)}")
        return
    cands = [c for c in cands if c["stream"] in streams and (not args.round or c.get("round") == args.round)
             and (not (c.get("entry_id") or crawl_video(c)) or args.long == bool(source_duration(c)))]
    used = set()
    merged_iterations = set()
    pool_f = HERE / "pool.jsonl"
    for line in pool_f.open() if pool_f.exists() else ():
        meta = json.loads(line)["meta"]
        used.update(meta.get("source_ids", []))
        merged_iterations.add(meta.get("iteration"))
    for tf in (HERE / "iterations").glob("*/tasks*.jsonl"):     # v6: sources actually used, including swaps
        if tf.parent.name == args.name:
            continue
        for task in reservation_rows(tf):
            used.update(task.get("meta", {}).get("source_ids") or [])
    reserve_all = bool(coverage) or args.round in ("crawl_v9", "crawl_v10")
    if reserve_all:
        for revision in sorted((HERE / "iterations").glob("*/revise*.jsonl")):
            for row in reservation_rows(revision):
                used.update((row.get("task") or {}).get("meta", {}).get("source_ids") or [])
                source = row.get("source")
                if isinstance(source, dict) and source.get("cand_id"):
                    used.add(source["cand_id"])
    plan_files = sorted((HERE / "iterations").glob("*/plan*.jsonl" if reserve_all else "*/plan.jsonl"))
    if reserve_all and args.dry_run:
        plan_files.extend(sorted(args.dry_run.glob("*/plan.jsonl")))
    for p in plan_files:
        if p.parent.name == args.name:          # re-planning the same iteration
            continue
        for line in p.read_text().splitlines():
            if line.strip():
                slot = json.loads(line)
                used.add(slot["source"]["cand_id"])
                if reserve_all or p.parent.name not in merged_iterations:
                    used.update(a["cand_id"] for a in slot.get("alternates", []))

    s4_types = {int(k): float(v) for k, v in (x.split(":") for x in args.s4_types.split(","))} if args.s4_types else {}
    by = defaultdict(list)          # (stream, type) -> candidates
    points = {}
    thin = Counter()
    if args.long and "S4" in streams and not coverage:
        docs = {r["id"]: r for r in records if r["kind"] in ("doc_topic", "doc_source")}
        for c in cands:
            if c["stream"] == "S4" and c["cand_id"] not in used:
                c["text"] = doc_evidence(docs[c["cand_id"]])
    for c in cands:
        types = (list(s4_types) if s4_types else c["types_ok"]) if c["stream"] == "S4" else c["video_types"]
        if coverage:
            if c["cand_id"] in used:
                continue
            # Time-specific material goes to the corresponding duration mode.
            if not args.long and (source_duration(c) or c["stream"] == "S1" and (
                    (c.get("duration_s") or 0) > 30 or content_points(c) >= 3 and preferred_long(c)
                    and any(t in TYPE_DUR_LONG for t in types))):
                continue
            types = coverage.source_types(c, types)
        if args.long:
            types = [t for t in types if t in TYPE_DUR_LONG and required_s2_duration(c) <= TYPE_DUR_LONG[t]]
            if not types or c["cand_id"] in used:
                continue
            # v109a (main session): S4 topic records hold only a title and a URL; the article the writer reads carries
            # minutes of material, so only S1 requests are measured. The writer shortens a slot the source cannot fill.
            if c["stream"] == "S1":
                cid = c["cand_id"]
                if cid not in points:
                    points[cid] = content_points(c)
                    if points[cid] * SECONDS_PER_POINT < 35:
                        thin[c["stream"]] += 1
                if points[cid] * SECONDS_PER_POINT < 35:
                    continue
        for t in types:
            by[(c["stream"], t)].append(c)

    if args.long:
        print(f"Unused sources skipped as too thin: {sum(thin.values())} (S1 {thin['S1']}, S4 {thin['S4']})")
        for stream in STREAM_LONG:
            available = {c["cand_id"] for (st, _), group in by.items() if st == stream for c in group} - used
            print(f"{stream} unused long candidates before batch caps: {len(available)}")
    type_weights = {t: w for t, w in TYPE_SHARE.items() if not args.long or t in TYPE_DUR_LONG}
    if coverage and not args.long:
        type_weights = {t: (23 if t == 3 else 22 if t == 4 else w * 55 / 75) for t, w in TYPE_SHARE.items()}
    if s4_types:      # v137: type balance from document topics
        type_weights = {t: w for t, w in s4_types.items() if not args.long or t in TYPE_DUR_LONG}
    types = exact_counts(type_weights, args.n, rng)
    detail_weights = (cp.DETAIL if coverage else DETAIL_LONG) if args.long else DETAIL
    cue_weights = ({"none": 27, "mood": 23, "named_style": 17, "reference": 11, "tokens": 22}
                   if coverage and args.long else CUE)
    style_alloc = None
    if args.style_first and not args.candidates_only:   # v117: a style category needs a disclosed cue
        cue_weights = {"named_style": 40, "reference": 15, "tokens": 45}
        if not coverage:
            from audit.bench_coverage import style_alloc as sa
            style_alloc = sa.StyleAlloc(HERE, args.n, rng, args.style_set, args.style_cap)
    details, cues = exact_counts(detail_weights, args.n, rng), exact_counts(cue_weights, args.n, rng)
    if coverage and args.long:  # Largest-remainder ties in a small plan can leave one full spec without a cue.
        missing = details.count("full_spec") - sum(c in cp.DISCLOSED for c in cues)
        for _ in range(max(0, missing)):
            cues[next(i for i, c in enumerate(cues) if c not in cp.DISCLOSED)] = "tokens"
    aspects = exact_counts(cp.ASPECT if coverage and args.long else ASPECT, args.n, rng)
    durs = exact_counts({k: v[0] for k, v in (DUR_LONG if args.long else DUR).items()}, args.n, rng)
    fams = exact_counts(FAMILY_W, args.n, rng)
    # v2 compatibility rules (writer v1): a full spec names colours and type, so it needs a disclosed cue, and it needs
    # room for several timed beats, so at least 8 s. Swaps keep every quota exact.
    disclosed = {"tokens", "named_style", "reference"}
    for i in range(len(details)):
        if details[i] != "full_spec":
            continue
        if cues[i] not in disclosed:
            j = next((j for j in range(len(cues)) if details[j] != "full_spec" and cues[j] in disclosed), None)
            if j is not None:
                cues[i], cues[j] = cues[j], cues[i]
        if durs[i] == "short":
            j = next((j for j in range(len(durs)) if details[j] != "full_spec" and durs[j] != "short"), None)
            if j is not None:
                durs[i], durs[j] = durs[j], durs[i]
    if args.long:
        first_step = {bucket: steps[0] for bucket, (_, steps) in DUR_LONG.items()}
        for i, detail in enumerate(details):
            if first_step[durs[i]] > LONG_DETAIL_CAP[detail]:
                j = next((j for j, other in enumerate(details) if first_step[durs[j]] <= LONG_DETAIL_CAP[detail]
                          and first_step[durs[i]] <= LONG_DETAIL_CAP[other]), None)
                if j is not None:
                    durs[i], durs[j] = durs[j], durs[i]
    planned_streams = exact_counts({s:w for s,w in STREAM_LONG.items() if s in streams}, args.n, rng) if args.long else []
    if coverage:
        planned_streams = exact_counts({s: w for s, w in cp.STREAMS[args.long].items() if s in streams}, args.n, rng)
    video_group_use = Counter()
    picked_entries = set()
    picked_s2: list = []
    pool_f = HERE / "pool.jsonl"
    pool_prompts = [json.loads(l)["prompt"] for l in pool_f.read_text().splitlines() if l.strip()] if pool_f.exists() else []
    prem_pool = Counter(k for ptxt in pool_prompts for k, rx in PREMISE_KEYS.items() if re.search(rx, ptxt, re.I))
    prem_batch = Counter()
    topics = forum_topics(cands)
    topic_use = Counter()
    topic_rejected = set()
    used_stems = set()
    for p in plan_files:
        if p.parent.name != args.name:
            for line in p.read_text().splitlines():
                if line.strip():
                    sc = json.loads(line)["source"]
                    if sc.get("stream") == "S4" and sc.get("data_url"):
                        used_stems.add(stem(sc.get("title")))

    def premises(c):
        # This round supplies its own series/cluster keys. An agency name in a
        # credit or title does not make every film from that agency one premise.
        if crawl_video(c):
            return []
        return [k for k, rx in PREMISE_KEYS.items() if re.search(rx, blob(c), re.I)]

    def blocked(c):
        if any(video_group_use[group] >= limit for group, limit in video_groups(c)):
            return True
        if c.get("entry_id") in picked_entries:
            return True
        if any(topic_use[k] >= 2 for k in topics.get(c["cand_id"], ())):
            topic_rejected.add(c["cand_id"])
            return True
        for k in premises(c):
            cap_b, cap_p = PREMISE_CAP.get(k, (2, 8))
            if prem_batch[k] >= max(1, round(cap_b * args.n / 400)) or prem_pool[k] + prem_batch[k] >= cap_p:
                return True
        return c["stream"] == "S4" and bool(c.get("data_url")) and stem(c.get("title")) in used_stems

    def take(c):
        video_group_use.update(group for group, _ in video_groups(c))
        if c.get("entry_id"):
            picked_entries.add(c["entry_id"])
        topic_use.update(sorted(topics.get(c["cand_id"], ())))
        prem_batch.update(premises(c))
        if c["stream"] == "S4" and c.get("data_url"):
            used_stems.add(stem(c.get("title")))

    phr = defaultdict(list)                                # v25: real users' style phrases (DiffusionDB, CC0) for named/reference slots
    pf = SS / "crawl_v2" / "b1_t2v_prompts_style_phrases.jsonl"
    if pf.exists():
        for line in pf.read_text().splitlines():
            if line.strip():
                x = json.loads(line)
                ph = x.get("phrase") or ""
                if x.get("family") and not re.search(r"dribbble|behance|vogue|new yorker|helvetica|mondrian|lissitzky|warhol|disney|pixar|ghibli|apple|nike|\bby\b|artstation|trending|time|maxim|photo|3d|hyperreal|octane|render|rodchenko|killian|cosmo|cyberpunk 2077|beeple|mucha|moebius|kandinsky|banksy", ph, re.I):
                    phr[int(x["family"])].append(ph)            # v28: no brand, magazine or artist names
    sv_f = HERE / "style_variants.json"
    style_variants = {int(k): v for k, v in json.loads(sv_f.read_text()).items() if k.isdigit()} if sv_f.exists() else {}
    var_use, pal_use, font_use = Counter(), Counter(), Counter()
    subjects = exact_counts(SUBJECT_W, args.n, rng)
    requesters = exact_counts({r: 1 for r in REQUESTERS}, args.n, rng)
    n_one = 0
    slots = []
    selected = []
    if coverage:
        selected, _ = coverage.select(by, planned_streams, types, details, durs, Counter(types), used,
                                      blocked, take, picked_s2, forum_host, grams, weight,
                                      required_s2_duration, LONG_DETAIL_CAP, TYPE_DUR_LONG, DUR_LONG)
    for i, t in enumerate([] if coverage else types):
        if args.long:
            stream = planned_streams[i]
            limit = LONG_DETAIL_CAP[details[i]]
            bin_steps = DUR_LONG[durs[i]][1]
            feasible = [v for v in TYPE_DUR_LONG if by[stream, v]]
            rng.shuffle(feasible)
            feasible.sort(key=lambda v: (min(TYPE_DUR_LONG[v], limit) < bin_steps[0], v != t))
            src = None
            for t in feasible:
                eligible = [c for c in by[stream, t] if c["cand_id"] not in used]
                preferred = [c for c in eligible if preferred_long(c)]
                if stream == "S2":
                    same_bin = [c for c in preferred if {"31-60": 31, "61-120": 61, "121-300": 121}[durs[i]]
                                <= source_duration(c) <= bin_steps[-1]]
                else:
                    same_bin = [c for c in eligible if points.get(c["cand_id"], 99) * SECONDS_PER_POINT >= bin_steps[0]]
                for group in (same_bin, preferred, eligible):
                    src = pick(group, used, rng, picked_s2, blocked=blocked, take=take)
                    if src:
                        break
                if src:
                    break
        else:
            split = ({"S4": 0.7, "S1": 0.15, "S2": 0.15} if t in (3, 4) else {"S1": 0.4, "S2": 0.3, "S4": 0.3} if t == 10
                     else {"S1": 0.55, "S2": 0.45})     # v4: S4 was 11% of the pool against 20%
            if "S3" in streams:                              # v6: asset packs, more for the types that live on assets
                split["S3"] = 0.6 if t in (1, 2, 7, 8, 9) else 0.3      # v8: S3 is 5% of the pool against 15%
            if s4_types:
                split = {"S4": 1.0}
            split = {s: w for s, w in split.items() if s in streams} or {"S1": 1.0}
            order = sorted(split, key=lambda s: -split[s] * rng.random())
            src, stream = None, None
            for s in [rng.choices(list(split), weights=list(split.values()))[0]] + order:
                pool_st = [c for c in by[(s, t)] if crawl_video(c) or not c.get("entry_id") or not c.get("duration_s")
                           or (details[i] != "one_line" or c["duration_s"] <= 8)
                           and (details[i] != "short_brief" or c["duration_s"] <= 15)
                           and (details[i] != "full_spec" or c["duration_s"] >= 10)
                           and (details[i] != "structured_brief" or c["duration_s"] >= 8)]
                if s in ("S1", "S2") and rng.random() < 0.3:          # v6: draw for under-covered subtypes
                    sub = [c for c in pool_st if re.search(SUBTYPE_KEYS[t], blob(c), re.I)]
                    src = pick(sub, used, rng, picked_s2, blocked=blocked, take=take) if sub else None
                    if src:
                        stream = s
                        break
                src = pick(pool_st, used, rng, picked_s2, blocked=blocked, take=take)
                if src:
                    stream = s
                    break
        if not src:
            continue
        selected.append((i, t, src, stream))

    def replace_forum(t, old, counts, limit):
        topic_use.subtract(topics.get(old["cand_id"], ()))
        prem_batch.subtract(premises(old))
        eligible = [c for c in by[("S1", t)] if not forum_host(c) or counts[forum_host(c)] < limit]
        return pick(eligible, used, rng, blocked=blocked, take=take)

    selected, host_dropped = balance_forums(selected, replace_forum)
    if args.long:
        redraw_s2_details(selected, details, cues, rng)
    else:
        for i, _, src, _ in selected:
            if not crawl_video(src):
                continue
            seconds = max(3, src["duration_s"])
            compatible = [d for d, (lo, hi) in {"one_line": (3, 8), "short_brief": (3, 15),
                          "structured_brief": (8, 30), "full_spec": (10, 30)}.items() if lo <= seconds <= hi]
            if details[i] not in compatible:
                details[i] = rng.choices(compatible, weights=[DETAIL[d] for d in compatible])[0]
                if details[i] == "full_spec" and cues[i] not in disclosed:
                    cues[i] = rng.choice(sorted(disclosed))
    host_counts = Counter(forum_host(src) for _, _, src, stream in selected if forum_host(src))
    host_limit = max(12, sum(stream == "S1" for _, _, _, stream in selected) // 5)   # v96: floor of 12; the 20% rule alone starved the plan (58 unfilled slots)
    if coverage and args.long:
        # Recover the full offline abstract/concept for selected articles. Read
        # only the independently collected topic catalogs behind these sources.
        topics_by_file = defaultdict(dict)
        for _, _, src, st in selected:
            if st == "S4":
                topics_by_file[SS / src["round"] / (src["agent"] + ".jsonl")][src["cand_id"]] = src
        for catalog, wanted in topics_by_file.items():
            with catalog.open() as topic_file:
                for line in topic_file:
                    row = json.loads(line) if line.strip() else {}
                    if row.get("id") in wanted:
                        wanted[row["id"]]["text"] = doc_evidence(row)
    if coverage:
        # Give scarce style-compatible sources disclosed cues when another source
        # of the same detail can trade. Preserve the entire detail and cue mix.
        style_pairs = {(st, t) for r in coverage.rows.values() if r["kind"] == "style"
                       for st in r["suitable_streams"] for t in r["suitable_video_types"]}
        def takes_style(entry):
            return (entry[3], entry[1]) in style_pairs
        donors = defaultdict(list)
        for entry in selected:
            i = entry[0]
            if cues[i] in cp.DISCLOSED and not takes_style(entry):
                donors[details[i]].append(i)
        for entry in selected:
            i = entry[0]
            if cues[i] not in cp.DISCLOSED and takes_style(entry) and donors[details[i]]:
                j = donors[details[i]].pop()
                cues[i], cues[j] = cues[j], cues[i]
    if coverage and args.long:
        # Honor fixed source aspects, then draw the remaining exact canvas counts.
        remaining = Counter(aspects)
        flexible = []
        for i, _, src, _ in selected:
            fixed = src.get("aspect")
            if fixed in CANVAS:
                remaining[fixed] -= 1
            else:
                flexible.append(i)
        available = list(remaining.elements())
        rng.shuffle(available)
        for i, aspect in zip(flexible, available):
            aspects[i] = aspect
    length_counts = Counter()
    if coverage:
        alternate = coverage.alternates(by, used, blocked, rng)
    if coverage:
        # Use portable composition hints on otherwise unserved S4 slots first.
        selected.sort(key=lambda entry: (entry[3] == "S4" and entry[0] in coverage.primary, entry[0]))
    for i, t, src, stream in selected:
        if args.long:
            limit = min(TYPE_DUR_LONG[t], LONG_DETAIL_CAP[details[i]])
            if src["cand_id"] in points:
                limit = min(limit, points[src["cand_id"]] * SECONDS_PER_POINT)
            steps = [v for v in DUR_LONG[durs[i]][1] if v <= limit]
            if not steps:
                steps = [v for _, vs in DUR_LONG.values() for v in vs if v <= limit]
            dur = source_duration(src) or rng.choice(steps)
            shots = min(16, src.get("stage_count") or max(4, round(dur / 12)))
            aspect = src.get("aspect") if src.get("aspect") in CANVAS else aspects[i]
        else:
            lo = max(TYPE_DUR[t][0], DETAIL_DUR[details[i]][0])
            hi = min(TYPE_DUR[t][1], DETAIL_DUR[details[i]][1])
            steps = [s for s in DUR_STEPS if lo <= s <= hi] or [min(DUR_STEPS, key=lambda s: abs(s - lo))]
            bins = {"short": [4, 5, 6], "mid": [8, 10, 12, 15], "long": [20, 24, 30]}
            in_bin = [s for s in steps if s in bins[durs[i]]]          # keep the bin quota where the ranges allow it
            dur = rng.choice(in_bin or steps)
            aspect = aspects[i]
            if stream == "S1":
                sd = src.get("duration_s")
                if isinstance(sd, (int, float)) and 3 <= sd <= 30 and not (details[i] == "full_spec" and sd < 8):
                    dur = int(sd)
                if src.get("aspect") in CANVAS:
                    aspect = src["aspect"]
            if stream == "S2" and src.get("shots") == "multi" and dur < 10:
                dur = rng.choice([10, 12, 15, 20])
            if details[i] == "full_spec" and stream != "S1":                 # v36: spread full_spec durations (review v32: 22 of 27 were 15 s)
                dur = rng.choice([s for s in (15, 15, 20, 24, 30) if s <= TYPE_DUR[t][1]] or [15])
            dur = max(DETAIL_DUR[details[i]][0], min(dur, DETAIL_DUR[details[i]][1], TYPE_DUR[t][1]))   # v6: caps after the S2 bump
            if details[i] == "structured_brief" and dur < 10 and TYPE_DUR[t][1] >= 10:
                dur = 10                                                     # v41: 81+ words cannot be read in 8 s (writer v40)
            if crawl_video(src):
                dur = max(3, src["duration_s"])
                if src.get("aspect") in CANVAS:
                    aspect = src["aspect"]
            elif src.get("entry_id"):
                dur = src.get("duration_s") or dur
                aspect = src["aspect"]
            shots = 1 if dur < 8 else (rng.choice([1, 1, 2, 3]) if dur <= 15 else rng.choice([2, 3, 4, 4, 5, 6]))
            if details[i] == "one_line":                     # a one-line request cannot carry a multi-shot plan
                shots = min(shots, rng.choice([1, 1, 2]))
            elif details[i] == "short_brief":
                shots = min(shots, 3)
        alternate_pool = [] if coverage else [c for c in by[(stream, t)] if c["cand_id"] not in used
                          and not c.get("entry_id") and not crawl_video(c) and (not args.long or source_duration(c) in (None, dur))
                          and (not args.long or c["cand_id"] not in points or points[c["cand_id"]] * SECONDS_PER_POINT >= dur)
                          and (not args.long or required_s2_duration(c) <= LONG_DETAIL_CAP[details[i]])
                          and not any(topic_use[k] >= 2 for k in topics.get(c["cand_id"], ()))
                          and (not forum_host(c) or host_counts[forum_host(c)] - (forum_host(src) == forum_host(c)) < host_limit)]
        alternates = rng.sample(alternate_pool, 2) if len(alternate_pool) >= 2 else []
        if s4_types and len(alternate_pool) >= 4:
            alternates = rng.sample(alternate_pool, 4)
            used.update(a["cand_id"] for a in alternates)      # one topic is offered to one slot only
        if coverage:
            alternates = alternate(i, stream, t, src)
        fam = fams[i]
        cue = cues[i]
        if cue in ("none", "mood") and "diffusiondb" in str(src.get("source") or src.get("url") or "").lower() \
                and len(re.findall(r"\b(?:style|aesthetic|retro|futuristic|acid|vaporwave|minimal|flat|neon|grunge|vintage|cyberpunk|y2k|ui|design|poster|art|illustration|vector|graphic|trending|artstation|colorful|glossy|glow|pastel|gradient)\b", src.get("text") or "", re.I)) >= 2:   # v76: threshold 3 -> 2 (review v72: 18 of 36 lost their seed)
            cue = "named_style"                          # v74: a look-keyword image prompt keeps its look only under a disclosed cue (writer v72a)
        named = [f for f in src.get("style_families", []) if 1 <= f <= 20]
        if named and rng.random() < 0.7:
            fam = named[0]
        src_text = blob(src)
        if fam in (19, 20) and not CHINESE_TOPIC.search(src_text):   # v86: a Chinese-language text about a non-Chinese subject is not Guochao (review v84)
            fam = rng.choice([f for f in range(1, 19) if f != 13])     # v6: Guochao and ink wash only for Chinese subjects
        if stream == "S4" and re.search(r"death|mortality|refugee|displac|war\b|famine|disease burden", src_text, re.I) and fam in (6, 7, 10, 11, 12, 18):
            fam = rng.choice([1, 2, 3, 15])                # v14: grave data gets a sober family (writer v12)
        if re.search(r"(?<!final )deaths?\b(?! (?:valley|metal|stranding|note|star|race))|mortality|malnutrition|unaffordab|hunger|refugee|displac|\bwars?\b|armed conflict|famine|disease burden|"
                     r"child labou?r|cancer|covid|pandemic|\bhiv\b|malaria|tuberculosis|cures? (?:for|cancer)|flood(?:s|ing)? (?:killed|victims|death)|"
                     r"earthquake|disaster victims|died|killed|hostilit|prison|incarcerat|homeless|domestic violence|intimate partner|suicide|\babuse|"
                     r"战争|战役|死亡|饥荒|饥饿|难民|疫情|屠杀|冲突|cannot afford|nutrient.adequate|\bdying\b|probability of d|undernourish|food insecurity|children in employment|ages 7-14|\.0714\.|child workers?|tetanus|nuclear test|eating disorder|anorexi|bulimi|famine|stunting|wasting|malnourish|child soldier|trafficking", src_text, re.I):   # v24: topic phrases, not single words (writer v22)
            grave = True
        else:
            grave = False
        if crawl_video(src):
            lang = src["language"]
        else:
            lang = "zh" if src["language"] == "zh" and (fam in (19, 20) or rng.random() < 0.5) else "en"
        w, h = CANVAS[aspect]
        if not args.long and stream in ("S3", "S4"):
            dur = min(dur, 10 if (len(src.get("assets") or []) <= 2 or stream == "S4" and not details[i].startswith("struct")) and details[i] != "full_spec" else (20 if stream == "S4" and details[i] in ("structured_brief", "full_spec") else 15))   # v32: S4 up to 20 s (15-30 s at 4%)   # v9; v30: full_spec keeps 15 s (writer v28)
            w, h = CANVAS[aspect]
        if dur < 15:
            shots = min(shots, 3)                        # v13: 4+ shots only from 15 s (review v10), also after the S3/S4 cap
        if dur < 8:
            shots = 1
        hints = {"requester_hint": requesters[i]} if stream == "S3" else {"subject_hint": src.get("subject") or subjects[i], "requester_hint": requesters[i]}
        if stream == "S1" and hints.get("requester_hint") in ("a B2B software company", "a freelancer passing on a client brief", "an agency") \
                and re.search(r"\b(?:card|birthday|wedding|food|nails?|carpet|cake|pizza|burger|coffee|bakery|pet|dog|cat|toy|fashion|dress|shoe|flower|party|holiday|christmas|halloween|valentine)\b", src.get("text") or "", re.I):
            hints["requester_hint"] = rng.choice(["an individual", "a small business", "a family"])   # v76: one requester layer at most (review v72)
        if stream == "S1" and (str(src.get("agent") or "").startswith(("f3_", "f4_", "f5_", "g1_", "g2_")) or "oasst" in str(src.get("source") or "").lower()):
            hints["requester_hint"] = "the person in the source request"   # v82: forum and OpenAssistant posters ask for themselves (review v78)
        if details[i] == "one_line":
            hints.pop("requester_hint", None)                                # v82: one-liners carry no requester persona (review v78)
        if stream == "S1" and re.search(r"\b(?:my|our) (?:own )?(?:logo|brand|company|shop|store|studio|channel|band|business|restaurant|cafe|bakery|podcast)\b", src.get("text") or "", re.I):
            hints["requester_hint"] = "the person in the source request"   # v74: a first-person request fixes its own requester (writer v72a)
        coverage_style = None
        if coverage:
            child = hints.get("subject_hint") == "儿童"
            if grave and cue == "tokens" and details[i] == "one_line":
                cue = "mood"
            keys = coverage.secondaries(i, t, src, details[i], cue, dur, aspect, (w, h),
                                        grave, child, CHINESE_TOPIC.search(src_text))
            hints["coverage"] = [{field: coverage.rows[k][field] for field in ("category", "kind", "how_to_ask")}
                                 for k in keys]
            for k in keys:
                if coverage.rows[k]["kind"] == "style":
                    coverage_style = coverage.families[k]
                    if isinstance(coverage_style, int):
                        fam = coverage_style
                    else:
                        hints["coverage_look"] = "Use the coverage style for the look. Retain the planned family in meta."
        if style_alloc:                                    # v117: one benchmark style category per slot
            k = None if grave and cue == "tokens" and details[i] == "one_line" else style_alloc.pick(
                t, cue, grave, hints.get("subject_hint") == "儿童", CHINESE_TOPIC.search(src_text))
            if k:
                hints["coverage"] = [style_alloc.hint(k)]
                if args.style_alternatives and style_alloc.last_alternatives:   # v124
                    hints["coverage_alternatives"] = [style_alloc.hint(a) for a in style_alloc.last_alternatives]
                coverage_style = style_alloc.families[k]
                if isinstance(coverage_style, int):
                    fam = coverage_style
                else:
                    hints["coverage_look"] = sa.LOOK
        sv = style_variants.get(fam)
        if sv:                                            # rotate sub-variant, palette direction and font within the family
            v = min(sv.get("variants") or [{}], key=lambda x: var_use[(fam, x.get("name"))])
            def fits(x, vname=v.get("name")):           # a direction may be tied to some variants ("only_for")
                of = x.get("only_for")
                return not of or vname in (of if isinstance(of, list) else [of])
            dirs = [x for x in (sv.get("palette_directions") or []) if fits(x)] or (sv.get("palette_directions") or [{}])
            pd = min(dirs, key=lambda x: (pal_use[(fam, x.get("ground"), x.get("hues"), v.get("name"))], pal_use[(fam, x.get("ground"), x.get("hues"))]))
            pal_use[(fam, pd.get("ground"), pd.get("hues"), v.get("name"))] += 1   # v12: avoid repeating variant + direction
            fo = pick_font(fam, style_variants, font_use)
            var_use[(fam, v.get("name"))] += 1
            pal_use[(fam, pd.get("ground"), pd.get("hues"))] += 1
            feat = " ".join(re.split(r"[;.]", v.get("what") or "")[0].split()[:12])        # v20: a whole first clause, at most 12 words
            short_v = {"name": v.get("name")}   # v27: no feature text for any cue (review v24)
            hints |= {"style_variant": short_v, "font_hint": fo}
            if cue in ("tokens", "none", "mood"):                 # v20: no palette text for named_style/reference (review v16)
                hints["palette_direction"] = {"ground": pd.get("ground"), "hues": pd.get("hues")}
            if cue == "tokens" and fam not in NO_ANCHOR_FAMS:     # v30; v34 not for families with defining colours: one anchor hue, least used first (writer v28: orange/cobalt/red exhausted)
                ah = min(ANCHOR_HUES, key=lambda x: (anchor_use[x], rng.random()))
                anchor_use[ah] += 1
                hints["anchor_hue"] = ah
        if stream == "S4" and hints.get("requester_hint") in ("a family", "a small business", "a B2B software company"):
            hints["requester_hint"] = rng.choice(["a teacher", "a public body", "an NGO", "an agency", "an individual"])   # v18
        if (grave or hints.get("subject_hint") == "儿童") and re.search(r"fashion|luxury|acid|glam|y2k|chrome", str((hints.get("style_variant") or {}).get("name", "")), re.I):
            for k in ("style_variant", "palette_direction", "font_hint"):   # v38: no fashion/luxury/acid looks for grave or children's topics (review v34)
                hints.pop(k, None)
        if grave:
            if fam not in (1, 2, 3, 15, 16):           # v21: never glossy families (Y2K, Memphis) for grave or rights topics
                fam = rng.choice([1, 2, 3, 15])
                for k in ("style_variant", "palette_direction", "font_hint"):
                    hints.pop(k, None)
                hints["font_hint"] = pick_font(fam, style_variants, font_use)
            hints["grave_topic"] = True
            hints["requester_hint"] = rng.choice(["a public body", "an NGO", "a teacher", "an individual"])
            hints.pop("frame_stepping", None)
        if cue == "tokens" and not grave and hints.get("requester_hint") in ("an individual", "a family"):   # v64: never override a grave slot's requester (writer v62)
            hints["requester_hint"] = rng.choice(["a small business", "an agency", "a B2B software company", "a freelancer passing on a client brief"])
        if grave and cue == "tokens" and details[i] == "one_line":
            cue = "mood"                                   # v32: no one-line tokens cards for grave topics (writer v30)
        if hints.get("subject_hint") == "儿童" and fam in (1, 2, 5, 13):
            fam = rng.choice([3, 6, 7, 8, 18])              # v32: no Swiss/Editorial/Brutalism/dark tech for children's content (review v28)
            hints.pop("style_variant", None); hints.pop("palette_direction", None); hints.pop("font_hint", None)
            hints["font_hint"] = pick_font(fam, style_variants, font_use)
        if fam == 17 and (t == 2 or hints.get("subject_hint") == "儿童"):
            fam = rng.choice([1, 3, 6, 15])                 # v16: no Art Deco for UI screens or children's content
            hints.pop("style_variant", None); hints.pop("palette_direction", None); hints.pop("font_hint", None)
            hints["font_hint"] = pick_font(fam, style_variants, font_use)
        # Early switches (source style/Chinese/grave) precede selection; late
        # switches above re-pick immediately. Reject stale or excluded hints.
        if (hints.get("font_hint") not in style_variants.get(fam, {}).get("fonts", [])
                or hints.get("font_hint") in FONT_EXCLUSIONS.get(fam, set())):
            hints["font_hint"] = pick_font(fam, style_variants, font_use)
        if cue == "named_style" and phr.get(fam):          # v29: reference slots get no style names (they drifted into named_style)
            _ph = rng.sample(phr[fam], min(5, len(phr[fam])))
            _ph = [x for x in _ph if not any(x != o and x.lower() in o.lower() for o in _ph)]   # v54: no phrase nested in another (writer v52)
            hints["real_user_phrasings"] = _ph[:3]
        if details[i] == "one_line":
            n_one += 1
            if n_one % 3 == 0 and len(src.get("assets") or []) < 3 and stream != "S4":   # v16; v38: not for S4 (writer v36)
                hints["length_hint"] = "terse: 12 words or fewer; may be lowercase or a fragment"
        if details[i] == "full_spec":            # v60 (review v56): assign form and ending per slot; asking for variety only changed wording
            hints["timing_hint"] = TIMING[HINT_I["form"] % len(TIMING)]
            hints["colour_hint"] = COLOUR_POS[(HINT_I["form"] // len(TIMING) + HINT_I["colour"]) % len(COLOUR_POS)]
            HINT_I["colour"] += 1
            _e = (HINT_I["form"] * 2 + 1) % len(ENDINGS)
            if hints["colour_hint"].startswith("colours gathered in one sentence after") and ENDINGS[_e].startswith("the last action"):
                _e = (_e + 1) % len(ENDINGS)          # v62: a colour sentence after the timing cannot end on the last action
            hints["ending_hint"] = ENDINGS[_e]
            HINT_I["form"] += 1
        if details[i] in LAYOUTS:
            hints["layout_hint"] = next_layout(details[i], hints)
        if cue == "mood":
            hints["mood_hint"] = MOOD_PLACES[HINT_I["mood"] % len(MOOD_PLACES)]
            HINT_I["mood"] += 1
        if shots >= 2:
            hints |= {"structure_pattern": rng.choice(PATTERNS), "transition_hint": rng.choice(TRANSITIONS)}
        if args.long:
            minimum = 1 if src.get("stage_count") else 4
            if details[i] == "full_spec":
                minimum = min_timed_blocks(dur)
            sections = max(minimum, shots)  # One continuous view can contain several timed blocks.
            hints["sections"] = f"{max(minimum, sections - 1)}-{min(16, sections + 1)}"
            if src["cand_id"] in points:
                hints["content_points"] = points[src["cand_id"]]
            hints.pop("length_hint", None)
            if details[i] == "full_spec":
                hints["timing_hint"] = "time ranges for every section"
            if details[i] == "full_spec":
                band = 0 if dur <= 60 else 1 if dur <= 120 else 2
                ranges = (("300-450", "450-600", "600-800", "800-1,000"),
                          ("380-550", "550-750", "750-950", "950-1,200"),
                          ("450-600", "600-800", "900-1,300", "500-650", "650-800", "1,300-1,600"))
                group = ranges[band]
                hints["length_target"] = group[length_counts[band] % len(group)] + " words"
                length_counts[band] += 1
        if rng.random() < 0.25:
            hints["entrance_hint"] = rng.choice(ENTRANCES)
        if fam in (7, 8, 18) and cue not in ("none", "mood") and rng.random() < 0.34:
            hints["frame_stepping"] = "on twos"
        if coverage_style == "none of the 20":
            for key in ("style_variant", "font_hint", "palette_direction", "anchor_hue",
                        "real_user_phrasings", "frame_stepping"):
                hints.pop(key, None)
        slots.append({**({"long": True} if args.long else {}), "slot_id": f"{args.name}-{i + 1:04d}", "stream": stream, "video_type": t, "detail": details[i], "style_cue": cue,
                      "target_style_family": fam, "family_name": FAMILIES[fam - 1], "tone_hint": sorted(FAMILY_TONES[fam]),
                      "duration_s": dur, "aspect": aspect, "canvas": {"width": w, "height": h, "fps": 30, "durationInFrames": normal_video_frames(dur) if crawl_video(src) and not args.long else dur * 30},
                      "shots": shots, "language": lang, "hints": hints, "source": src,
                      "mode": "I2V" if stream == "S3" else "T2V",
                      "assets": [{"file": a["file"], "width": a["width"], "height": a["height"]} for a in src.get("assets", [])],
                      "alternates": [{"cand_id": a["cand_id"], "title": a.get("title"), "text": (a.get("text") or a.get("caption") or "")[:600],
                                      "contact_sheet": a.get("contact_sheet"), "url": a.get("url"), "data_url": a.get("data_url"),
                                      "licence_class": a["licence_class"]} for a in alternates]})
    out = (args.dry_run or HERE / "iterations") / args.name
    out.mkdir(parents=True, exist_ok=True)
    if coverage:
        slots.sort(key=lambda slot: int(slot["slot_id"].rsplit("-", 1)[1]))
        write_text_atomic(out / "coverage_report.md", coverage.report(slots, args.n))
    write_text_atomic(out / "plan.jsonl", "".join(json.dumps(s, ensure_ascii=False) + "\n" for s in slots))
    print(f"candidates: {len(cands)} ({dict(Counter(c['stream'] for c in cands))}); dropped by filters: {dict(dropped)}")
    print(f"forum topic-cap rejections: {len(topic_rejected)} unique candidates; forum host-cap unfilled slots: {host_dropped}; "
          f"S1 host limit: {host_limit}; forum hosts: {dict(host_counts)}")
    print(f"plan {out / 'plan.jsonl'}: {len(slots)} slots; streams {dict(Counter(s['stream'] for s in slots))}; "
          f"types {dict(sorted(Counter(s['video_type'] for s in slots).items()))}; families {len(set(s['target_style_family'] for s in slots))}")


if __name__ == "__main__":
    main()
