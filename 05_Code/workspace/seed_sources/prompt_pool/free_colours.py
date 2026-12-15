"""List hex colours that are far (CIELAB ΔE) from every hex already used in pool.jsonl.

    python3 seed_sources/prompt_pool/free_colours.py "#2E7D6B"        # near a given hex
    python3 seed_sources/prompt_pool/free_colours.py teal --n 12       # near a hue name
    python3 seed_sources/prompt_pool/free_colours.py coral --min-de 8 --light 0.6

Candidates are drawn around the given colour in HSL (hue ±18°, saturation and lightness varied) and ranked by their
distance to the nearest pool colour. Writers asked for this (v28-v43): most natural colours already count as reused.
"""
from __future__ import annotations

import argparse
import colorsys
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
HUES = {"red": 0, "scarlet": 355, "brick": 8, "coral": 12, "rust": 18, "terracotta": 16, "orange": 28, "tangerine": 25,
        "amber": 40, "ochre": 42, "mustard": 48, "gold": 46, "yellow": 54, "lime": 85, "olive": 70, "moss green": 95,
        "sage": 110, "green": 125, "forest green": 135, "emerald": 145, "sea green": 155, "teal": 175, "turquoise": 178,
        "petrol blue": 195, "sky blue": 200, "cobalt": 215, "slate blue": 225, "blue": 220, "indigo": 240, "violet": 265,
        "lilac": 275, "plum": 300, "aubergine": 295, "magenta": 310, "mauve": 320, "pink": 335, "bronze": 32}


def lab(h: str):
    def lin(v):
        c = v / 255
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (lin(int(h[i:i + 2], 16)) for i in (1, 3, 5))
    x, y, z = (r * .4124 + g * .3576 + b * .1805) / .95047, r * .2126 + g * .7152 + b * .0722, (r * .0193 + g * .1192 + b * .9505) / 1.08883
    f = lambda t: t ** (1 / 3) if t > 0.008856 else 7.787 * t + 16 / 116
    return 116 * f(y) - 16, 500 * (f(x) - f(y)), 200 * (f(y) - f(z))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("colour", help="a #rrggbb hex or a hue name: " + ", ".join(sorted(HUES)))
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--min-de", type=float, default=5.0, help="minimum ΔE to every pool colour (the checker warns below 5 for one hex, below 10 for palettes)")
    ap.add_argument("--light", type=float, help="target lightness 0-1 (default: that of the given hex, else 0.5)")
    ap.add_argument("--all", action="store_true", help="compare with the whole pool instead of the last three iterations")
    a = ap.parse_args()
    if re.fullmatch(r"#[0-9A-Fa-f]{6}", a.colour):
        r, g, b = (int(a.colour[i:i + 2], 16) / 255 for i in (1, 3, 5))
        h0, l0, s0 = colorsys.rgb_to_hls(r, g, b)
        h0 *= 360
    else:
        h0, l0, s0 = HUES[a.colour.lower()], 0.5, 0.65
    if a.light is not None:
        l0 = a.light
    pool = [json.loads(line) for line in (HERE / "pool.jsonl").read_text().splitlines() if line.strip()]
    itn = lambda t: int((re.match(r"v(\d+)", t["meta"].get("iteration") or "") or [0, 0])[1])
    if not a.all:   # the checker compares single colours with the last three iterations only (v44)
        last = sorted({itn(t) for t in pool})[-3:]
        pool = [t for t in pool if itn(t) in last]
    used = set()
    for t in pool:
        used.update(x.upper() for x in re.findall(r"#[0-9A-Fa-f]{6}\b", t["prompt"]))
    used_lab = [lab(u) for u in used]
    cands = {}
    for dh in range(-18, 19, 3):
        for ds in (-0.25, -0.15, -0.05, 0.05, 0.15):
            for dl in (-0.15, -0.08, 0, 0.08, 0.15):
                h, s, l = (h0 + dh) % 360, min(1, max(0.05, s0 + ds)), min(0.95, max(0.05, l0 + dl))
                r, g, b = colorsys.hls_to_rgb(h / 360, l, s)
                hx = "#%02X%02X%02X" % (round(r * 255), round(g * 255), round(b * 255))
                L = lab(hx)
                de = min((sum((p - q) ** 2 for p, q in zip(L, u)) ** 0.5 for u in used_lab), default=99)
                cands[hx] = (de, abs(dh) + 100 * (abs(ds) + abs(dl)))
    ok = sorted((hx for hx, (de, _) in cands.items() if de >= a.min_de), key=lambda x: cands[x][1])[:a.n]
    print(f"{len(used)} colours in the pool; {len(ok)} free candidates (ΔE ≥ {a.min_de:g}) near {a.colour}:")
    for hx in ok:
        print(f"  {hx}  nearest pool colour ΔE {cands[hx][0]:.1f}")


if __name__ == "__main__":
    main()
