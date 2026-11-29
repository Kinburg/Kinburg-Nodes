"""Run every suite. `python tests/run.py`, or `python tests/run.py chat board` to pick a few.

Each suite is a separate process on purpose: they stub `folder_paths`, `llama_cpp` and parts of the
pack itself, and those stubs must not leak into one another. The exit code is non-zero if anything
failed, so this drops straight into a pre-commit hook or CI.
"""
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _env import COMFY, TESTS  # noqa: E402

# (name, kind, path). JS suites are built and then run — the build step writes run_*.mjs next to it.
SUITES = [
    ("chat", "py", TESTS / "test_chat.py"),
    ("worker", "py", TESTS / "test_worker.py"),
    ("llm_reasoning", "py", TESTS / "test_llm_reasoning.py"),
    ("llm_gateway", "py", TESTS / "test_llm_gateway.py"),
    ("llm_server_options", "py", TESTS / "test_llm_server_options.py"),
    ("llm_server_events", "py", TESTS / "test_llm_server_events.py"),
    ("gguf_info", "py", TESTS / "test_gguf_info.py"),
    ("send_image", "py", TESTS / "test_send_image.py"),
    ("send_image_log", "py", TESTS / "test_send_image_log.py"),
    ("dream_board", "py", TESTS / "test_dream_board.py"),
    ("storyboard", "py", TESTS / "test_storyboard.py"),
    ("phantas_timing", "py", TESTS / "test_phantas_timing.py"),
    ("orpheus_timing", "py", TESTS / "test_orpheus_timing.py"),
    ("orpheus_detect", "py", TESTS / "test_orpheus_detect.py"),
    ("orpheus_node", "py", TESTS / "test_orpheus_node.py"),
    ("morpheus_trims", "py", TESTS / "test_morpheus_trims.py"),
    ("morpheus_cast", "py", TESTS / "test_morpheus_cast.py"),
    ("phantas_board", "py", TESTS / "test_phantas_board.py"),
    ("phantas", "py", TESTS / "test_phantas.py"),
    ("card_presets", "py", TESTS / "test_card_presets.py"),
    ("grammar_presets", "py", TESTS / "test_grammar_presets.py"),
    ("save_clip", "py", TESTS / "test_save_clip.py"),
    ("lora_triggers", "py", TESTS / "test_lora_triggers.py"),
    ("model_triggers", "py", TESTS / "test_model_triggers.py"),
    ("siren_cast", "py", TESTS / "test_siren_cast.py"),
    ("siren_score", "py", TESTS / "test_siren_score.py"),
    ("lazy_guard", "py", TESTS / "test_lazy_guard.py"),
    ("show_text", "py", TESTS / "test_show_text.py"),
    ("gate", "py", TESTS / "test_gate.py"),
    ("unplug", "py", TESTS / "test_unplug.py"),
    ("stash", "py", TESTS / "test_stash.py"),
    ("text_split", "py", TESTS / "test_text_split.py"),
    ("diskcache", "py", TESTS / "test_diskcache.py"),
    ("audio_sr", "py", TESTS / "test_audio_sr.py"),
    ("remaster", "py", TESTS / "test_remaster.py"),
    ("vae_loader", "py", TESTS / "test_vae_loader.py"),
    ("echo_translit", "py", TESTS / "test_echo_translit.py"),
    ("echo_subs", "py", TESTS / "test_echo_subs.py"),
    ("echo_track", "py", TESTS / "test_echo_track.py"),
    ("echo_align", "py", TESTS / "test_echo_align.py"),
    ("echo_plan", "py", TESTS / "test_echo_plan.py"),
    ("echo_burn", "py", TESTS / "test_echo_burn.py"),
    ("satyr_notation", "py", TESTS / "test_satyr_notation.py"),
    ("satyr_bands", "py", TESTS / "test_satyr_bands.py"),
    ("satyr_rewrite", "py", TESTS / "test_satyr_rewrite.py"),
    ("satyr_layout", "py", TESTS / "test_satyr_layout.py"),
    ("satyr_node", "py", TESTS / "test_satyr_node.py"),
    ("satyr_trim", "py", TESTS / "test_satyr_trim.py"),
    ("satyr_music", "py", TESTS / "test_satyr_music.py"),
    ("satyr_midi", "py", TESTS / "test_satyr_midi.py"),
    ("satyr_edit", "py", TESTS / "test_satyr_edit.py"),
    ("docs", "py", TESTS / "test_docs.py"),
    ("chat.js", "js", TESTS / "js" / "build_chat.mjs"),
    ("dream_board.js", "js", TESTS / "js" / "build_dream_board.mjs"),
    ("group_control.js", "js", TESTS / "js" / "build_group_control.mjs"),
    ("model_presets.js", "js", TESTS / "js" / "build_model_presets.mjs"),
    ("card_presets.js", "js", TESTS / "js" / "build_card_presets.mjs"),
    ("grammar_presets.js", "js", TESTS / "js" / "build_grammar_presets.mjs"),
    ("ouroboros_log.js", "js", TESTS / "js" / "build_ouroboros_log.mjs"),
    ("llm_server_log.js", "js", TESTS / "js" / "build_llm_server_log.mjs"),
    ("satyr_edit.js", "js", TESTS / "js" / "build_satyr_edit.mjs"),
]


def _python():
    """ComfyUI's own interpreter. The suites import torch, PIL and comfy, so the system python —
    or the Windows Store shim that answers to `python` on this machine — will not do."""
    for c in (COMFY / ".venv" / "Scripts" / "python.exe", COMFY / ".venv" / "bin" / "python"):
        if c.is_file():
            return str(c)
    return sys.executable


def _run(cmd, cwd):
    # PYTHONIOENCODING: the suites print → ⚠ 🎬, and a Windows console defaults to cp1251.
    env = {**__import__("os").environ, "PYTHONIOENCODING": "utf-8"}
    p = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("only", nargs="*", help="substrings of suite names to run (default: all)")
    ap.add_argument("-v", "--verbose", action="store_true", help="print every check, not just failures")
    args = ap.parse_args()

    suites = [s for s in SUITES if not args.only or any(o in s[0] for o in args.only)]
    if not suites:
        print("no suite matches " + " ".join(args.only))
        return 2
    if any(k == "js" for _, k, _ in suites) and not shutil.which("node"):
        print("! node is not on PATH — the JS suites will be skipped")
        suites = [s for s in suites if s[1] != "js"]

    py = _python()
    print(f"python: {py}\n")
    bad, total = [], 0
    for name, kind, path in suites:
        t0 = time.time()
        if kind == "py":
            rc, out = _run([py, str(path)], COMFY)
        else:
            rc, out = _run(["node", str(path)], path.parent)      # build
            if rc == 0:
                rc, out = _run(["node", str(path.parent / f"run_{path.stem[6:]}.mjs")], path.parent)
        checks = out.count("  ok   ") + out.count("  ok    ")
        total += checks
        ok = rc == 0
        print(f"  {'PASS' if ok else 'FAIL'}  {name:<16} {checks:>4} checks   {time.time() - t0:5.1f}s")
        if not ok:
            bad.append(name)
        if args.verbose or not ok:
            print("\n".join("        " + ln for ln in out.splitlines() if ln.strip()))
            print()

    print(f"\n{total} checks in {len(suites)} suite(s)")
    if bad:
        print("FAILED: " + ", ".join(bad))
        return 1
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
