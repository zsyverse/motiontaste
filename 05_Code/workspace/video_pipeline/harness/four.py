"""Opt-in Studio with one read-only view tool. Run in its own CLI process."""

from . import protocol, run, three, view

VIEW = {
    "name": "view",
    "description": (
        "Inspect exactly one global frame OR one current deliverable. Call alone only when needed. "
        "Does not change files, run acceptance checks or submit."
    ),
    "parameters": {
        "type": "object",
        "required": [],
        "minProperties": 1,
        "maxProperties": 1,
        "additionalProperties": False,
        "properties": {
            "frame": {
                "type": "integer",
                "minimum": 0,
                "description": "Zero-based, whole movie, 30 fps.",
            },
            "path": {
                "type": "string",
                "pattern": "^" + protocol.WRITABLE.pattern + "$",
                "description": "video_plan.json, src/Shared.tsx or src/Segment_N.tsx.",
            },
        },
    },
}
TOOLS = [*three.TOOLS[:-1], VIEW, three.TOOLS[-1]]
SYSTEM = """Design refined motion graphics in Remotion. Use write, edit, view or finish.
Use one concise call per reply. Changes trigger automatic checks and previews.
View only when the supplied evidence is insufficient. Finish promptly when the brief is met."""


def brief(prompt, width, height, duration_s, media=None):
    return three.brief(prompt, width, height, duration_s, media) + (
        "\n\n## Optional inspection\n"
        f'Call view with {{"frame": 0}} for one rendered frame (global 0–{round(duration_s * 30) - 1}) '
        'or {"path": "src/Segment_1.tsx"} for current source before an exact edit. '
        "Use one field and no other calls. Each view costs one step. Skip it when previews suffice."
    )


class Studio(three.Studio):
    tools = protocol.VIEW_TOOLS

    def __init__(self, d, max_images):
        super().__init__(d, max_images)
        self.frames = view.Frames()

    def feedback(self):
        self.frames.clear()
        result = super().feedback()
        if result.get("images"):
            self.frames.remember_audit(self.d)
        return result

    def _view(self, args):
        protocol.view_args(args)
        if "path" in args:
            return view.source(self, args["path"])
        return self.frames.observe(self, args["frame"])


def profile():
    return three.profile(system=SYSTEM, tools=TOOLS, workspace=Studio, message=brief)


def main():
    import sys

    with profile():
        run.main(["--max-steps", "15", "--model", "deepseek-flash", *sys.argv[1:]])


if __name__ == "__main__":
    main()
