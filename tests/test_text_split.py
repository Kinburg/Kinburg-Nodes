"""Text Split: one text in, one list item per piece out.

  * the first output is a ComfyUI list (``OUTPUT_IS_LIST``) and ``count`` is not — flip either and
    the downstream runs once with the whole list, or once per count;
  * literal by default: a newline splits lines, and regex metacharacters in a plain delimiter are
    just characters;
  * ``use_regex`` splits on a pattern, and its capture groups do not leak in as items (``re.split``
    would return them, or ``None`` for one that did not take part);
  * an empty delimiter splits on whitespace instead of raising ``empty separator``;
  * ``strip`` / ``skip_empty`` each do their one job and nothing else.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _env import Checker, fake_package, load_module  # noqa: E402

fake_package("kn", "util")
mod = load_module("kn.util.text_split", "util/text_split.py")
node = mod.TextSplit()
check = Checker()


def split(text, delimiter="\n", use_regex=False, strip=True, skip_empty=True):
    return node.run(text=text, delimiter=delimiter, use_regex=use_regex, strip=strip, skip_empty=skip_empty)


# ------------------------------------------------------------------------------ the declarations
spec = mod.TextSplit.INPUT_TYPES()["required"]
check("list is a ComfyUI list, count is a plain INT", mod.TextSplit.OUTPUT_IS_LIST == (True, False))
check("outputs are STRING and INT", mod.TextSplit.RETURN_TYPES == ("STRING", "INT"))
check("the default delimiter is a newline", spec["delimiter"][1]["default"] == "\n")
check("the node is registered under its id",
      mod.NODE_CLASS_MAPPINGS.get("KinburgTextSplit") is mod.TextSplit
      and mod.NODE_DISPLAY_NAME_MAPPINGS["KinburgTextSplit"] == "Text Split")

# ---------------------------------------------------------------------------------- literal split
out = split("a cat\na dog\n\n  a fox  \n")
check("lines: one item per line, blank and trailing dropped, trimmed",
      out == (["a cat", "a dog", "a fox"], 3), out)

out = split("red, green,, blue", ",")
check("comma: trimmed, doubled delimiter dropped", out == (["red", "green", "blue"], 3), out)

out = split("red, green,, blue", ",", strip=False, skip_empty=False)
check("strip/skip_empty off: the raw pieces", out == (["red", " green", "", " blue"], 4), out)

out = split("a, ,b", ",", strip=False)
check("skip_empty alone keeps a whitespace-only item", out == (["a", " ", "b"], 3), out)

out = split("a.b|c", ".")
check("a plain delimiter is literal, not a pattern", out == (["a", "b|c"], 2), out)

out = split("one --- two --- three", " --- ")
check("multi-character delimiter", out == (["one", "two", "three"], 3), out)

out = split("x\r\ny", "\n")
check("CRLF text: strip removes the stray \\r", out == (["x", "y"], 2), out)

out = split("no delimiter here", ";")
check("no delimiter: the whole text is one item", out == (["no delimiter here"], 1), out)

out = split("", "\n")
check("empty text: an empty list", out == ([], 0), out)

out = split("", "\n", skip_empty=False)
check("empty text, skip_empty off: one empty item", out == ([""], 1), out)

# ------------------------------------------------------------------------------ empty = whitespace
out = split("  alpha \t beta\n\ngamma ", "")
check("empty delimiter splits on any whitespace", out == (["alpha", "beta", "gamma"], 3), out)

out = split("a b", "", use_regex=True)
check("empty delimiter with use_regex is whitespace too", out == (["a", "b"], 2), out)

# ------------------------------------------------------------------------------------------ regex
out = split("a,b;c", "[,;]", use_regex=True)
check("regex: character class", out == (["a", "b", "c"], 3), out)

out = split("first para\nline two\n\n \nsecond para", r"\n\s*\n", use_regex=True)
check("regex: blank-line paragraphs", out == (["first para\nline two", "second para"], 2), out)

out = split("a1b22c", r"(\d+)", use_regex=True)
check("regex: a capture group does not become an item", out == (["a", "b", "c"], 3), out)

out = split("a-b_c", r"(-)|(_)", use_regex=True, strip=False, skip_empty=False)
check("regex: groups that did not match leave no None behind", out == (["a", "b", "c"], 3), out)

out = split("a.b", ".", use_regex=True, skip_empty=False)
check("regex: '.' is a pattern here", out == (["", "", "", ""], 4), out)

try:
    split("abc", "[", use_regex=True)
    check("a bad pattern raises", False)
except re.error as e:
    check("a bad pattern raises re.error", True, repr(e))

check.done()
