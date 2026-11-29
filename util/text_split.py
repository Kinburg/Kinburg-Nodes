"""Text Split — cut a text into a ComfyUI list of strings at a delimiter.

The inverse of Unlim Text Concat: one text in, one list item per piece out (``OUTPUT_IS_LIST``),
so everything downstream runs once per item — For Each, a sampler per prompt, Get by Index.

The delimiter is literal by default (newline = one item per line). With ``use_regex`` it is a
regular expression; capture groups in it never become items. An empty delimiter splits on any run
of whitespace, as ``str.split()`` does.
"""
import re
from ..categories import CAT_UTIL


class TextSplit:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {"multiline": True, "default": "", "tooltip": "The text to split (type here or wire a STRING in)."}),
                "delimiter": ("STRING", {"multiline": True, "default": "\n", "tooltip": "Where to cut. Multi-line is fine; the default is a newline (one item per line). Empty = any run of whitespace."}),
                "use_regex": ("BOOLEAN", {"default": False, "tooltip": "Treat the delimiter as a regular expression, e.g. [,;] for either character or \\n\\s*\\n for blank-line paragraphs."}),
                "strip": ("BOOLEAN", {"default": True, "tooltip": "Trim whitespace around each item, so 'a, b' split on ',' gives 'b', not ' b'."}),
                "skip_empty": ("BOOLEAN", {"default": True, "tooltip": "Drop empty items — doubled delimiters, a trailing newline, blank lines."}),
            },
        }

    RETURN_TYPES = ("STRING", "INT")
    RETURN_NAMES = ("list", "count")
    OUTPUT_IS_LIST = (True, False)
    OUTPUT_TOOLTIPS = ("One STRING per item, as a ComfyUI list.", "How many items the list has.")
    FUNCTION = "run"
    CATEGORY = CAT_UTIL

    def run(self, text, delimiter, use_regex, strip, skip_empty):
        if delimiter == "":
            items = text.split()
        elif use_regex:
            rx = re.compile(delimiter)
            items = rx.split(text)[::rx.groups + 1]
        else:
            items = text.split(delimiter)
        if strip:
            items = [s.strip() for s in items]
        if skip_empty:
            items = [s for s in items if s]
        return (items, len(items))


NODE_CLASS_MAPPINGS = {"KinburgTextSplit": TextSplit}
NODE_DISPLAY_NAME_MAPPINGS = {"KinburgTextSplit": "Text Split"}
