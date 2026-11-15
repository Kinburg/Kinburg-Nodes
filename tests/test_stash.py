"""Any Stash: the freeze has to keep the upstream from running, and the value has to come back.

Same executor contracts as Show Text's ``use_saved_text`` (lazy ``value``, ``[]`` when frozen or
unconnected, list-wrapped widgets), plus what is this node's own:

  * a pending link reaches ``check_lazy_status`` as ``(None,)`` and an unconnected input as
    ``None`` — the first must be requested, the second must not;
  * the value survives the process: ``keep = disk`` is read back from the file with the memory
    side empty, tensors intact;
  * what will not pickle stays in memory, and the file an earlier run left under that slot goes,
    so a restart finds the slot empty rather than handing back the older value;
  * the slot name becomes a file name, so it cannot leave the stash folder;
  * ``IS_CHANGED`` moves only while frozen — live, the node's own write would re-run everything
    downstream on every queue.
"""
import os
import sys
import tempfile
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _env import Checker, comfy_on_path, fake_package, load_module  # noqa: E402

comfy_on_path()
import folder_paths  # noqa: E402
import torch  # noqa: E402

TMP = tempfile.mkdtemp()
folder_paths.get_user_directory = lambda: TMP

fake_package("kn", "util")
stash = load_module("kn.util.stash", "util/stash.py")
node = stash.AnyStash()
check = Checker()


def run(**kw):
    return node.run(**{k: v if k == "value" else [v] for k, v in kw.items()})


# ------------------------------------------------------------------------------ the declarations
spec = stash.AnyStash.INPUT_TYPES()["optional"]
check("value is declared lazy", spec["value"][1].get("lazy") is True)
check("the value output is a list, as the input was gathered",
      stash.AnyStash.INPUT_IS_LIST is True and stash.AnyStash.OUTPUT_IS_LIST == (True, False))

# -------------------------------------------------------------------------------- the lazy gate
check("frozen: nothing requested", node.check_lazy_status(value=(None,), use_saved=[True], slot=["a"]) == [])
check("live and connected: value requested", node.check_lazy_status(value=(None,), use_saved=[False]) == ["value"])
check("live and unconnected: nothing to request", node.check_lazy_status(use_saved=[False]) == [])

# ------------------------------------------------------------------------------------ disk round
shots = [{"prompt": "a fennec girl waves", "frames": 124, "start_frame": torch.rand(1, 8, 8, 3), "end_frame": None}]
out, info = run(value=[shots], use_saved=False, slot="shots", keep="disk")
check("live: the input passes through untouched", out[0] is shots, info)
check("...and lands in the stash folder", os.path.isfile(os.path.join(TMP, "kinburg-nodes", "stash", "shots.pt")))
check("...not in memory", "shots" not in stash._MEM)

out, info = run(value=(None,), use_saved=True, slot="shots", keep="disk")
back = out[0][0]
check("frozen: the saved value comes back from disk", back["prompt"] == shots[0]["prompt"] and back["frames"] == 124
      and torch.equal(back["start_frame"], shots[0]["start_frame"]) and back["end_frame"] is None, info)
check("unconnected reads the slot too", run(use_saved=False, slot="shots")[0][0][0]["frames"] == 124)

# a list-output upstream arrives as several items and leaves as several
out, _ = run(value=[1, 2, 3], use_saved=False, slot="many", keep="disk")
check("a list of items is stashed whole", run(value=(None,), use_saved=True, slot="many")[0] == [1, 2, 3])

# ---------------------------------------------------------------------------------- empty slot
try:
    run(value=(None,), use_saved=True, slot="nothing here")
    check("an empty slot raises", False)
except RuntimeError as e:
    check("an empty slot raises, naming the slot", "nothing here" in str(e), e)

# -------------------------------------------------------------------------------------- memory
big = torch.zeros(2, 4)
out, info = run(value=[big], use_saved=False, slot="mem", keep="memory")
check("memory: no file written", not os.path.exists(os.path.join(TMP, "kinburg-nodes", "stash", "mem.pt")), info)
check("memory: the very same object comes back", run(value=(None,), use_saved=True, slot="mem")[0][0] is big)

# ---------------------------------------------------------------------------- will not pickle
run(value=["good"], use_saved=False, slot="lock", keep="disk")
lock = threading.Lock()
out, info = run(value=[lock], use_saved=False, slot="lock", keep="disk")
check("unpicklable: kept in memory, and info says so", "lock" in stash._MEM and "memory" in info, info)
check("...the frozen read returns it", run(value=(None,), use_saved=True, slot="lock")[0][0] is lock)
check("...no temp file is left behind", not os.path.exists(os.path.join(TMP, "kinburg-nodes", "stash", "lock.pt.tmp")))
stash._MEM.clear()   # a restart
try:
    run(value=(None,), use_saved=True, slot="lock")
    check("...and after one the slot is empty, not the older value", False)
except RuntimeError:
    check("...and after one the slot is empty, not the older value", True)

# ----------------------------------------------------------------------------------- slot names
check("a path in the slot cannot leave the folder", stash.slot_name("..\\..\\evil/x") == "______evil_x",
      stash.slot_name("..\\..\\evil/x"))
check("an empty slot falls back to the node id", stash.slot_name("  ", "17") == "node-17")

# ----------------------------------------------------------------------------------- IS_CHANGED
changed = stash.AnyStash.IS_CHANGED
live = changed(use_saved=[False], slot=["shots"], value=(None,))
frozen = changed(use_saved=[True], slot=["shots"], value=(None,))
os.utime(os.path.join(TMP, "kinburg-nodes", "stash", "shots.pt"), (1, 1))
check("live: constant, so the node's own write re-runs nothing",
      changed(use_saved=[False], slot=["shots"], value=(None,)) == live)
check("frozen: follows the slot, so a refill from elsewhere is picked up",
      changed(use_saved=[True], slot=["shots"], value=(None,)) != frozen)

check.done()
