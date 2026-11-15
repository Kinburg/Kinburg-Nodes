"""Any Stash — keep whatever came down a link, and hand it back without running the upstream.

Show Text's ``use_saved_text`` for values that are not text. Wire the node into a link; with the
toggle off it is a plain wire that also remembers what passed through. Flip it on and the
remembered value is the output — the ``value`` input is **lazy**, so ``check_lazy_status`` asks
for nothing and the upstream never runs, whatever its seeds do.

The value cannot ride in the workflow the way Show Text's string does, so it lives under a
``slot`` name:

  * ``keep = disk`` — ``user/kinburg-nodes/stash/<slot>.pt`` (a ``torch.save`` pickle, so tensors,
    and lists/dicts of them, come back as they were). Survives a restart. Something that will
    not pickle — a MODEL, a CLIP — stays in memory instead and ``info`` says so.
  * ``keep = memory`` — a reference held in this process until ComfyUI restarts. Costs no disk
    and no time, which matters for a multi-GB frame batch.

The slot is the whole identity: two nodes naming the same slot share one value, across
workflows too (fill it in one graph, read it frozen in another; a node with nothing wired in
reads as well). web/stash.js gives a new node a random slot and a pasted one the next free
number, so two of them only ever share a slot because someone typed it in.

The input is gathered as a list (INPUT_IS_LIST) and handed back as one, so a list-output upstream
is stashed whole rather than one item overwriting the last.
"""
import logging
import os
import re
import time

from .anytype import ANY
from .diskcache import Store
from ..categories import CAT_UTIL

KEEP_MODES = ["disk", "memory"]

_STORE = Store("stash", "Any Stash")
_MEM = {}      # slot -> (time written, the value list)


def _first(v, default=None):
    """Unwrap the 1-element list that INPUT_IS_LIST wraps scalar widgets in."""
    if isinstance(v, list):
        return v[0] if v else default
    return v


def slot_name(slot, unique_id=None):
    """The file-safe name of a slot. It becomes a file name, so nothing that could leave the
    stash folder survives; an empty slot falls back to the node's id."""
    name = re.sub(r"[^\w\- ]", "_", str(slot or "")).strip()
    return name or f"node-{unique_id}"


def _path(name):
    return os.path.join(_STORE.dir(), name + ".pt")


def _describe(v):
    if hasattr(v, "shape"):
        return f"{type(v).__name__} {tuple(v.shape)}"
    if isinstance(v, (list, tuple)):
        return f"{type(v).__name__} of {len(v)}" + (f" × {_describe(v[0])}" if v else "")
    if isinstance(v, dict):
        return "dict {" + ", ".join(str(k) for k in list(v)[:8]) + (", …" if len(v) > 8 else "") + "}"
    if isinstance(v, str):
        return f"str, {len(v)} chars"
    return type(v).__name__


def _write(name, value, keep):
    """Store the value list; returns where it ended up, for `info`."""
    path = _path(name)
    where = "memory"
    if keep != "memory":
        import torch
        try:
            # to a temp name first, so a crash half way through a big write leaves the old file whole
            torch.save(value, path + ".tmp")
            os.replace(path + ".tmp", path)
            _MEM.pop(name, None)
            return "disk"
        except Exception as e:
            if os.path.exists(path + ".tmp"):
                os.remove(path + ".tmp")
            logging.warning(f"[Any Stash] '{name}' will not pickle, kept in memory: {e}")
            where = "memory (it will not pickle, so it is gone after a restart)"
    # a slot holds one value: the file from an earlier run would come back as this one after a restart
    if os.path.isfile(path):
        os.remove(path)
    _MEM[name] = (time.time(), value)
    return where


def _read(name):
    """(value list, where from). Memory wins: it only holds a slot whose latest write went there."""
    if name in _MEM:
        return _MEM[name][1], "memory"
    path = _path(name)
    if not os.path.isfile(path):
        raise RuntimeError(f"Any Stash: slot '{name}' is empty. Run the node once with the toggle on 'input' to fill it.")
    import torch
    # weights_only=False: the file is this node's own pickle of an arbitrary value, not a download
    return torch.load(path, weights_only=False), "disk"


def _stamp(name):
    if name in _MEM:
        return _MEM[name][0]
    path = _path(name)
    return os.path.getmtime(path) if os.path.isfile(path) else 0


class AnyStash:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {},
            "optional": {
                "value": (ANY, {"lazy": True, "tooltip": "Anything — shots, latents, images, conditioning, audio… LAZY: with 'saved' on, this input (and everything upstream of it) is NOT evaluated."}),
                "use_saved": ("BOOLEAN", {"default": False, "label_on": "🔒 saved (skip upstream)", "label_off": "input (run & save)",
                                          "tooltip": "Off: take the connected input (running its upstream), pass it on and save it in the slot. On: output what the slot holds and DON'T evaluate the input, so the upstream never runs — re-roll what comes after as often as you like. With nothing wired in, the node always reads the slot."}),
                "slot": ("STRING", {"default": "", "tooltip": "The name the value is kept under. Nodes with the same slot share one value — also across workflows. A new node gets a random name — rename it to something you will recognise; a copy gets the same name with the next number."}),
                "keep": (KEEP_MODES, {"default": "disk",
                                      "tooltip": "disk = written to user/kinburg-nodes/stash/<slot>.pt on every run with the toggle off; survives a restart. Objects that cannot be pickled (MODEL, CLIP, VAE) fall back to memory.\n\nmemory = only a reference, gone when ComfyUI restarts. No disk, no write time — the choice for a huge frame batch."}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    INPUT_IS_LIST = True
    RETURN_TYPES = (ANY, "STRING")
    RETURN_NAMES = ("value", "info")
    OUTPUT_IS_LIST = (True, False)
    OUTPUT_TOOLTIPS = ("The input, or what the slot holds when 'saved' is on.",
                       "What the slot holds and where: 'shots · list of 4 × dict {prompt, frames, …} · saved to disk'.")
    FUNCTION = "run"
    # an output node, so it can be run on its own to fill the slot without running what follows
    OUTPUT_NODE = True
    CATEGORY = CAT_UTIL
    DESCRIPTION = ("Show Text's 'use saved text' for any type. Off, it is a plain wire that also "
                   "saves what passes through under 'slot'. On, it outputs the saved value and the "
                   "input is not evaluated — the upstream never runs, even after a restart or with "
                   "random seeds upstream.")

    @classmethod
    def IS_CHANGED(cls, use_saved=False, slot="", unique_id=None, **kwargs):
        # Only while frozen: another node (or another workflow) may refill the slot, and ComfyUI's
        # cache would keep serving the old value. Not while live — the node's own write would move
        # the stamp and re-run everything downstream on the next queue.
        if not bool(_first(use_saved, False)):
            return ""
        return _stamp(slot_name(_first(slot, ""), _first(unique_id)))

    def check_lazy_status(self, value=None, use_saved=False, **kwargs):
        """Frozen → [] (never touch the upstream). `value is None` → [] too: the input is
        unconnected, and requesting it would be an error. Otherwise it is connected and pending
        (it arrives as (None,)) → request it."""
        if bool(_first(use_saved, False)) or value is None:
            return []
        return ["value"]

    def run(self, value=None, use_saved=False, slot="", keep="disk", unique_id=None):
        name = slot_name(_first(slot, ""), _first(unique_id))
        if bool(_first(use_saved, False)) or value is None:
            value, where = _read(name)
            where = "read from " + where
        else:
            where = "saved to " + _write(name, value, _first(keep, "disk"))
        what = _describe(value[0] if isinstance(value, list) and len(value) == 1 else value)
        return (value, f"{name} · {what} · {where}")


NODE_CLASS_MAPPINGS = {"KinburgAnyStash": AnyStash}
NODE_DISPLAY_NAME_MAPPINGS = {"KinburgAnyStash": "Any Stash"}
