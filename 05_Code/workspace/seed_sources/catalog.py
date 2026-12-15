"""List every seed unit in work/refs/ and label it. Writes seed_sources/units.jsonl and seed_sources/stats.json.

    python3 seed_sources/catalog.py

A unit is one source file a strong model can turn into a Remotion scene. Which files count:
  - any source: a .tsx/.jsx/.js file that imports `remotion` and contains JSX (frame-driven code already);
  - other channels: the files matched by UNIT_GLOBS for that source (component registry, templates, blocks);
  - Markdown guides that carry animation code blocks are listed with scope "doc".
Labels come from file paths, file contents and the library's own docs (title, description, category).
Nothing is rendered here. The role is decided by the library's category when it has one, otherwise by keywords
in the file name; see role_of(). Field meanings are in seed_sources/README.md.
"""
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REFS = ROOT / "work" / "refs"

UNIT_GLOBS = {
    # HTML video compositions (GSAP timelines, rendered by HyperFrames-style tools)
    "hyperframes": ["registry/components/*/*.html", "registry/blocks/*/*.html", "registry/examples/**/*.html",
                    "skills/hyperframes/assets/**/*.html"],
    "html-video": ["templates/**/*.html"],
    "hyperframes-motion": ["templates/*.html"],
    "apple-video-kit": ["compositions/tpl/*.html", "components/*.html", "library/*.html"],
    "plotbeat": ["skills/plotbeat/assets/templates/*/*.html"],
    "launch-video-kit": ["film/templates/*.html", "examples/**/*.html"],
    "hyperframes-templates": ["templates/*.html"],
    "opus-video-templates": ["templates/*/*.html"],
    "motion-graphics-agent": ["assets/style-previews/sources/*/index.html"],
    # React components animated with Motion / CSS
    "magicui": ["apps/www/registry/magicui/*.tsx"],
    "motion-primitives": ["components/core/*.tsx"],
    "animata": ["animata/*/*.tsx"],
    "cult-ui": ["apps/www/registry/default/ui/*.tsx"],
    "eldoraui": ["apps/www/registry/eldoraui/*.tsx"],
    "kokonutui": ["components/kokonutui/**/*.tsx"],
    "fancy": ["src/fancy/components/**/*.tsx"],
    "smoothui": ["packages/smoothui/components/*/*.tsx", "packages/smoothui/blocks/**/*.tsx"],
    "syntaxui": ["src/showcase/**/*.tsx"],
    "uilayouts": ["apps/ui-layout/registry/components/**/*.tsx", "packages/blocks/src/**/*.tsx"],
    "hextaui": ["components/ui/*.tsx"],
    "beui": ["components/motion/**/*.tsx"],
    "ui-beats": ["components/demo/**/*.tsx"],
    "bundui": ["components/core/*.tsx"],
    "velora-ui": ["src/components/velora/**/*.tsx", "src/components/blocks/**/*.tsx"],
    "spectrum-ui": ["components/spectrumui/**/*.tsx"],
    # other animation code
    "motion-canvas-examples": ["examples/*/src/scenes/*.tsx"],
    "motion-canvas": ["packages/examples/src/scenes/*.tsx"],
    "revideo": ["packages/examples/src/scenes/*.tsx"],
    "anime": ["tests/playground/*.html", "tests/playground/*/index.html"],
    "motion": ["dev/react/src/examples/*.tsx"],
    "uiverse-galaxy": ["*/*.html"],
    "magic-css": ["assets/scss/*/*.scss"],
    "spinkit": ["spinkit.css"],
    "css-loaders": ["css/load*.css"],
    "svg-spinners": ["svg-css/*.svg", "svg-smil/*.svg"],
    "svg-loaders": ["svg-loaders/*.svg"],
    "tailwindcss-motion": ["src/*.js", "src/*.ts"],
    "open-props": ["src/props.easing.css", "src/props.animations.css"],
    # static layouts: no motion, the model adds it
    "shadcn-ui": ["apps/v4/registry/new-york-v4/blocks/*/page.tsx", "apps/v4/registry/new-york-v4/charts/*.tsx"],
    "tailark-blocks": ["registry/bases/radix/*/blocks/**/*.tsx"],
    "hyperui": ["public/examples/*/*/*.html"],
    "merakiui": ["components/*/*.html"],
    "launch-ui": ["components/sections/*/*.tsx"],
    "tremor-blocks": ["src/content/components/*/*.tsx"],
}

SKIP_PATH = re.compile(r"(^|/)(node_modules|__tests__|tests?|fixtures|e2e|cypress|\.storybook|dist|build)/|\.(test|spec|stories|d)\.[jt]sx?$|\.min\.")
SKIP_PATH_ANIME = re.compile(r"(^|/)(node_modules|dist)/")          # anime keeps its demos under tests/playground
SITE_PATH = re.compile(r"(^|/)(app|pages)/|(^|/)components/(ui|docs|landing|site|website|mdx)/")  # the library's own website
REMOTION_IMPORT = re.compile(r"""from\s+['"](remotion|@remotion/[\w-]+)['"]""")
IMPORT = re.compile(r"""(?:from\s+|import\s+|require\()\s*['"]([^'"]+)['"]""")
ALLOWED = {"react", "remotion", "lucide-react"}

# role = what the unit shows. Checked in this order against name tokens first, then directory tokens.
ROLES = [
    ("transition", "transition transitions wipe dissolve crossfade whip iris curtain cut swipe pageturn fadethrough"),
    ("caption", "caption captions subtitle lowerthird lower karaoke lyric lt"),
    ("promo_scene", "promo launch product demo commercial explainer trailer teaser release showcase pitch announcement saas onboarding "
                    "recap wrapped sprint film reel story ad ads hook outro intro cta endcard opener walkthrough tutorial benefits slides "
                    "shot shots short act acts keynote presentation pitchdeck"),
    ("chart_data", "chart graph plot bar bars race counter count number ticker stat stats metric kpi progress gauge meter funnel pie donut "
                   "sparkline timeline leaderboard ranking heatmap treemap data percent countdown clock calendar map globe table axis "
                   "scatter area histogram radar sankey candlestick timer infographic"),
    ("logo_brand", "logo brand wordmark sting bumper monogram"),
    ("text", "text type typo typing typewriter typography letter word title headline heading kinetic char font glyph scramble decode quote "
             "slogan label acronym anagram paragraph sentence highlight underline titlecard handwritten"),
    ("media", "image images photo picture video audio music podcast waveform audiogram slideshow visualizer spectrum cinemagraph filmed"),
    ("ui_mock", "browser phone iphone device mockup macbook safari window terminal code cursor chat message notification toast dock keyboard "
                "app dashboard screen modal dialog menu search login sidebar tweet email command ide editor player social post comment "
                "inbox agent ai prompt signup auth file upload kanban settings hud widget island receipt panel document overlay github"),
    ("card_list", "card list bento marquee testimonial pricing feature gallery carousel stack masonry avatar cloud review faq team step "
                  "checklist todo comparison versus vs before hero header footer navbar banner section newsletter contact blog"),
    ("background", "background bg backdrop gradient aurora pattern grid dot noise grain mesh wave star particle snow rain meteor beam spotlight glow "
                   "flicker ripple orb blob bokeh light shader plasma fog smoke flare vignette confetti firework spark environment texture sky "
                   "starfield stripes holographic"),
    ("illustration", "character mascot game pixel avatar cartoon doodle whiteboard sketch isometric scene3d"),
    ("shape_fx", "shape circle ring line path morph svg draw stroke border shine shimmer cube sphere tilt parallax camera zoom blur "
                 "glitch rgb distort mask trail echo fx effect effects 3d liquid roller vfx lens"),
    ("motion_primitive", "fade pop burst scale drop roll swap stagger staggered spring jitter wobble bounce slide enter exit entrance reveal "
                         "tracking squash stretch float pulse shake rotate spin flip primitive primitives easing wiggle orbit"),
    ("icon_loader", "loader loading spinner skeleton icon emoji sticker badge"),
    ("control", "button btn toggle switch checkbox radio slider tooltip dropdown select hover input form accordion pagination picker tabs tab "
                "drawer popover combobox stepper breadcrumb otp alert toolbar empty"),
]
ROLES = [(r, set(k.split())) for r, k in ROLES]
STOP = {"components", "component", "registry", "src", "ui", "lib", "index", "default", "new", "york", "apps", "www", "web", "bases", "core",
        "examples", "example", "page", "packages", "public", "assets", "templates", "template", "scenes", "scene", "compositions", "skills",
        "motions", "radix", "base", "blocks", "block", "content", "html", "tsx", "animations", "animation", "animated", "motion", "v4"}

CANVAS = re.compile(r"""['"](three|@react-three/[\w-]+|ogl|pixi\.js|p5|regl|twgl\.js|@remotion/three|@remotion/skia)['"]|getContext\(|<canvas|gl_FragColor|precision\s+\w+p\s+float""")
MEDIA = {"image": re.compile(r"<Img\b|<img\b|staticFile\([^)]*\.(png|jpe?g|webp|svg)|next/image"),
         "video": re.compile(r"<(OffthreadVideo|Video)\b|<video\b"),
         "audio": re.compile(r"<Audio\b|<audio\b")}
TRIGGERS = [
    ("timeline", re.compile(r"gsap\.timeline|\.timeline\(|createTimeline|data-start=|yield\*")),
    ("autoplay", re.compile(r"@keyframes|animation\s*:|animate=\{|animate\(|\banimate-(?!none)[\w\[]|repeat:\s*Infinity|requestAnimationFrame|"
                            r"useAnimationFrame|setInterval|<animate|initial=\{|gsap\.(to|from|fromTo)")),
    ("scroll", re.compile(r"useScroll|whileInView|useInView|IntersectionObserver|ScrollTrigger|onScroll")),
    ("state", re.compile(r"AnimatePresence|onClick=|useState\(")),
    ("hover", re.compile(r"whileHover|onMouseEnter|group-hover|\bhover:|:hover")),
    ("pointer", re.compile(r"onMouseMove|onPointerMove|\bdrag\b|useDrag|mousemove")),
]


def tokens(s):
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", s)
    s = re.sub(r"([A-Za-z])(\d)", r"\1 \2", s)
    return [t for t in re.split(r"[^a-z0-9]+", s.lower()) if t and t not in STOP and not t.isdigit()]


def unit_name(path):
    p = Path(path)
    return p.stem if p.stem not in ("index", "page", "demo") else p.parent.name


STRONG = {"transition", "caption", "promo_scene", "chart_data", "logo_brand", "text", "media", "ui_mock", "card_list", "illustration"}

# The category a library files a unit under (folder or docs section) -> role. Checked before the name.
CATEGORY_PATH = {
    "opus-motion-library": r"src/motions/([^/]+)/", "remotion-scenes": r"src/scenes/([^/]+?)(?:Animations)?/",
    "video-shotcraft": r"demos/(?:_legacy/)?([^/_][^/]*)/", "animata": r"animata/([^/]+)/", "uiverse-galaxy": r"^([^/]+)/",
    "tailark-blocks": r"blocks/([^/]+)/", "hyperui": r"public/examples/[^/]+/([^/]+)/", "merakiui": r"components/([^/]+)/",
    "tremor-blocks": r"src/content/components/([^/]+)/", "onda": r"registry/(transitions)/", "magic-css": r"assets/scss/([^/]+)/",
    "syntaxui": r"src/showcase/[^/]+/([^/]+)/", "fancy": r"src/fancy/components/([^/]+)/", "cinetic": r"assets/templates/([^/]+)/",
}
CATEGORY_ROLE = {r: k.split() for r, k in {
    "text": "text typography text-effects",
    "chart_data": "data numbers charts graphs progress map",
    "ui_mock": "ui ui-blocks screens ui-flows code-and-terminal ai ai-input ai-composers hud document widget interaction cursor social "
               "maps-and-devices demo notifications",
    "shape_fx": "3d fx shape camera effects effect liquid roller paths-and-shapes motion-graphics graphic-looks shaders cinematic",
    "background": "environment texture background backgrounds patterns particle",
    "media": "image music media audio",
    "illustration": "game character mascot",
    "promo_scene": "product product-scenes scenes compositions templates opening outro collections creator hero",
    "style_sample": "theme",
    "transition": "transition transitions",
    "logo_brand": "logo logo-stings logos",
    "caption": "captions",
    "motion_primitive": "ui-entrance rhythm motion primitives craft",
    "card_list": "list layout card cards bento-grid feature-cards layouts-and-cards",
    "control": "buttons toggle-switches inputs forms checkboxes radio-buttons tooltips button tabs accordion fabs",
    "icon_loader": "loaders skeleton preloader icon icons",
}.items()}
CATEGORY_ROLE = {c: r for r, cs in CATEGORY_ROLE.items() for c in cs}
LIBRARIES = {"remocn", "snapcn", "remotion-scenes", "opus-motion-library", "remotion-ui", "onda", "remotion-bits", "clippkit",
             "remotion-animated", "remotionui-dev", "remotion-captions-themes"}
HELPER_PATH = re.compile(r"(^|/)(lib|utils?|core|hooks|helpers?|shared|theme|constants?|config|fonts?)(/|\.)", re.I)
SCENE_NAME = re.compile(r"^(Scene|Slide|Act|Shot|Chapter|Segment)[\dA-Z]|(Scene|Slide|Segment|Act|Shot|Intro|Outro|Chapter|Section)\d*[A-Za-z]?$")


def keyword_role(toks):
    """Role of the last 'what it is' word (card, chart, text ...); effect words (fade, glow ...) only count if nothing else hits."""
    weak = None
    for t in reversed(toks):
        for role, kws in ROLES:
            if t in kws or (len(t) > 4 and t.rstrip("s") in kws):
                if role in STRONG:
                    return role
                weak = weak or role
                break
    return weak


def role_of(path, category, tags, description):
    """Library category first, then the name, the library's tags, the folders, the description."""
    if category and category.lower() in CATEGORY_ROLE:
        return CATEGORY_ROLE[category.lower()], "category"
    p = Path(path)
    for where, toks in (("category", tokens(category or "")), ("name", tokens(unit_name(path))), ("tags", tokens(" ".join(tags))),
                        ("folder", tokens("/".join(p.parts[-4:-1]))), ("description", tokens(description))):
        role = keyword_role(toks)
        if role:
            return role, where
    return "other", None


FRONT = re.compile(r"\A---\n(.*?)\n---", re.S)


def docs_index(root):
    """Component name -> title / description / docs folder, from the library's own docs pages and registry items."""
    idx = {}
    for f in root.rglob("*.md*"):
        if not f.is_file():
            continue
        m = FRONT.match(f.read_text(errors="ignore")[:3000])
        if m:
            fm = dict(re.findall(r"^(title|description):\s*[\"']?(.+?)[\"']?\s*$", m.group(1), re.M))
            if fm:
                idx.setdefault(f.stem, {"title": fm.get("title"), "description": fm.get("description"), "tags": [f.parent.name]})
    for f in root.rglob("registry-item.json"):
        try:
            d = json.loads(f.read_text())
        except ValueError:
            continue
        idx[f.parent.name] = {"title": d.get("title"), "description": d.get("description"), "tags": d.get("tags") or []}
    return idx


SOURCE_ROLE = {"motion-graphics-agent": "style_sample"}      # 143 one-style-each demo animations
VIDEO_SECTIONS = set("hero feature pricing testimonial stat cta logo cloud card banner announcement chart kpi team content comparison timeline "
                     "step product bento grid gallery integration dashboard tracker progress list feed call action poll badge".split())


def stack_of(text, imports, ext):
    s = []
    def has(*names): return any(i == n or i.startswith(n + "/") for i in imports for n in names)
    if has("remotion") or any(i.startswith("@remotion/") for i in imports): s.append("remotion")
    if has("motion", "framer-motion", "motion-dom"): s.append("motion")
    if has("gsap", "@gsap/react") or "gsap." in text: s.append("gsap")
    if has("animejs") or "anime(" in text: s.append("animejs")
    if has("@motion-canvas/core", "@motion-canvas/2d", "@revideo/2d", "@revideo/core"): s.append("motion-canvas")
    if has("recharts", "d3", "@visx", "@tremor/react") or any(i.startswith(("d3-", "@visx/")) for i in imports): s.append("charts")
    if CANVAS.search(text): s.append("canvas/webgl")
    if "@keyframes" in text or re.search(r"\banimate-(?!none)[\w\[]", text): s.append("css-animation")
    if ext == ".svg" and re.search(r"<animate|@keyframes", text): s.append("svg-animation")
    if re.search(r"className=|class=\"[^\"]*\b(flex|grid|p-\d|text-\w+)", text): s.append("tailwind")
    return s


def main():
    sources = {s["id"]: s for s in json.loads((HERE / "sources.json").read_text()) if s.get("fetch")}
    used = defaultdict(list)                       # ref path -> seeds already built from it
    for meta in sorted((ROOT / "seeds").glob("seed_*/meta.json")):
        m = json.loads(meta.read_text())
        if m["source"].get("ref"):
            used[(m["source"]["type"], m["source"]["ref"])].append(m["id"])

    units, seen = [], {}
    for sid, src in sources.items():
        root = REFS / sid
        info = json.loads((root / ".source.json").read_text()) if (root / ".source.json").exists() else {}
        skip = SKIP_PATH_ANIME if sid == "anime" else SKIP_PATH
        docs = docs_index(root)
        picked = {}
        for g in UNIT_GLOBS.get(sid, []):
            for f in root.glob(g):
                if f.is_file() and f.name != "demo.html":
                    picked[f] = "glob"
        for f in root.rglob("*"):
            if f.suffix in (".tsx", ".jsx", ".js") and f.is_file() and f not in picked:
                t = f.read_text(errors="ignore")
                if REMOTION_IMPORT.search(t) and re.search(r"<[A-Za-z][\w.]*[\s/>]", t):
                    picked[f] = "remotion"
            elif f.suffix in (".md", ".mdx") and f.is_file() and src["channel"] in ("remotion", "html_video"):
                t = f.read_text(errors="ignore")
                if "```" in t and re.search(r"useCurrentFrame|interpolate\(|spring\(|gsap\.", t):
                    picked[f] = "doc"
        for f, how in sorted(picked.items()):
            rel = f.relative_to(root).as_posix()
            if skip.search(rel):
                continue
            text = f.read_text(errors="ignore")
            if how == "remotion" and re.search(r"registerRoot\(|<Composition\b|<Player\b", text) and "useCurrentFrame" not in text:
                continue                                   # entry files and web players, not scenes
            digest = hashlib.sha1(re.sub(r"\s+", "", text).encode()).hexdigest()[:16]
            imports = set(IMPORT.findall(text)) if f.suffix != ".html" else set()
            pkgs = {i if not i.startswith("@") else "/".join(i.split("/")[:2]) for i in imports if not i.startswith((".", "@/", "~/", "#"))}
            pkgs = {p.split("/")[0] if not p.startswith("@") else p for p in pkgs}
            local = sum(i.startswith((".", "@/", "~/")) for i in imports)
            stack = stack_of(text, imports, f.suffix)
            is_remotion = "remotion" in stack and how != "doc"
            triggers = ["frame"] if is_remotion else [n for n, rx in TRIGGERS if rx.search(text)]
            needs_canvas = "canvas/webgl" in stack
            if how == "doc":
                scope, fit = "doc", "reference"
            elif is_remotion:
                scope = "scene" if "AbsoluteFill" in text else "component"
                fit = "redesign" if needs_canvas else ("direct" if pkgs <= ALLOWED else "inline_deps")
            else:
                scope = "scene" if src["channel"] == "html_video" or "motion-canvas" in stack else "component"
                moving = set(triggers) & {"timeline", "autoplay", "scroll", "state"}
                fit = "redesign" if needs_canvas or (triggers and not moving) else ("rewrite_timing" if moving else "add_motion")
            if src["channel"] == "static_layout" and not set(triggers) & {"timeline", "autoplay"}:
                fit = "add_motion"                         # hover styles and click handlers in a layout block are not motion
            doc = docs.get(unit_name(rel), {})
            m = re.search(CATEGORY_PATH[sid], rel) if sid in CATEGORY_PATH else None
            category = m.group(1) if m else (doc.get("tags") or [None])[0]
            category = category and category.strip("()")
            role, role_from = role_of(rel, category, doc.get("tags") or [], doc.get("description") or "")
            if sid in SOURCE_ROLE:
                role, role_from = SOURCE_ROLE[sid], "source"
            elif is_remotion and sid not in LIBRARIES and (SCENE_NAME.search(unit_name(rel)) or (role == "other" and scope == "scene")):
                role, role_from = "promo_scene", "project"       # a scene of a complete video
            if is_remotion and HELPER_PATH.search(rel) and scope != "scene":
                scope = "helper"
            relevant = src["channel"] != "static_layout" or bool(VIDEO_SECTIONS & {t.rstrip("s") for t in tokens(rel)})
            if scope == "helper" or text.count("\n") < 15:
                tier = 4
            elif is_remotion and fit != "redesign" and not SITE_PATH.search(rel):
                tier = 1
            elif fit == "rewrite_timing" and src["channel"] in ("html_video", "react_component") and role not in ("control", "icon_loader"):
                tier = 2
            elif fit in ("rewrite_timing", "add_motion") and role not in ("control", "icon_loader", "other") and relevant:
                tier = 3
            else:
                tier = 4
            u = {"uid": f"{sid}:{rel}", "source": sid, "channel": src["channel"], "license": src["license"], "path": rel,
                 "url": f"https://github.com/{src['repo']}/blob/{info.get('commit', 'HEAD')}/{rel}",
                 "group": Path(rel).parent.as_posix(), "title": doc.get("title"), "description": (doc.get("description") or "")[:300] or None,
                 "category": category, "scope": scope, "role": role, "role_from": role_from, "stack": stack, "triggers": triggers, "fit": fit,
                 "tier": tier if scope != "doc" else None, "media": [k for k, rx in MEDIA.items() if rx.search(text)],
                 "packages": sorted(pkgs - {"react"}), "local_imports": local, "lines": text.count("\n") + 1, "chars": len(text),
                 "site_code": bool(SITE_PATH.search(rel)), "dup_of": seen.get(digest),
                 "used_by": used.get((sid, rel), [])}
            seen.setdefault(digest, u["uid"])
            units.append(u)

    with open(HERE / "units.jsonl", "w") as out:
        for u in units:
            out.write(json.dumps(u, ensure_ascii=False) + "\n")
    live = [u for u in units if not u["dup_of"] and u["scope"] != "doc"]
    stats = {"units_total": len(units), "duplicates": sum(bool(u["dup_of"]) for u in units), "docs": sum(u["scope"] == "doc" and not u["dup_of"] for u in units),
             "units": len(live)}
    for key in ("channel", "tier", "fit", "role", "role_from", "scope"):
        stats["by_" + key] = dict(Counter(str(u[key]) for u in live).most_common())
    stats["tier_by_channel"] = {c: dict(sorted(Counter(str(u["tier"]) for u in live if u["channel"] == c).items())) for c in stats["by_channel"]}
    stats["role_by_tier"] = {t: dict(Counter(u["role"] for u in live if str(u["tier"]) == t).most_common()) for t in sorted(stats["by_tier"])}
    stats["by_source"] = {s: {"units": n, "tier1": sum(u["source"] == s and u["tier"] == 1 for u in live)} for s, n in Counter(u["source"] for u in live).most_common()}
    (HERE / "stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in stats.items() if k != "by_source"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
