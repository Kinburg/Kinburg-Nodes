# tests

Run from the pack root:

```bash
python tests/run.py
```

Use ComfyUI's own interpreter — `.venv/Scripts/python.exe` on Windows, `.venv/bin/python`
elsewhere. `run.py` finds it by itself when you invoke it with something else, but the suites
import torch, PIL and comfy, so a bare system `python` will not do. Node.js is needed for the two
JS suites; without it they are skipped with a note rather than failing.

```bash
python tests/run.py chat            # only the suites whose name contains "chat"
python tests/run.py board -v        # -v prints every check, not just the failures
```

Non-zero exit on any failure, so this drops into a pre-commit hook as-is.

## What is here

| suite | covers |
|---|---|
| `test_chat.py` | `LocalLLMChatGGUF.run()` — personas 1..6, the Approve gate, attachment refs and the `[image]` markers that stand in for them, path resolution and its traversal guard |
| `test_worker.py` | the real `gguf_worker` main loop over a **stubbed `llama_cpp`** — the projector attach/release swap, load-signature stability, chat-template handling (incl. the reasoning variables bound onto the handler on the text, override, vision and resume paths), grammar streaming, and ⏹ stopping a reply mid-stream (the stdin reader thread, the partial text it keeps, no bleed into the next request) |
| `test_llm_server_events.py` | what the gateway puts in its live log, and what it must not — the default summary carries shape and numbers and **never** message text (asserted literally, because the log is drawn on a shared canvas), the sampler settings the client actually sent, token counts under either spelling llama.cpp uses, and a streamed answer measured by counting frames as they fly past rather than by holding the reply. Plus the ring: seq numbering, `after=` backlogs and its bound |
| `test_llm_server_options.py` | the server nodes' settings against the two command lines they have to become — every flag read out of the real binaries' own `--help`. The neutral rule (a widget left alone emits nothing), the polarity traps (llama.cpp's Flash Attention is off until asked, koboldcpp's is on until refused), the dialect (`-ncmoe` vs `--moecpu`, `-ctk/-ctv` vs `--quantkv`), what koboldcpp has no word for and the node therefore reports, and the embedding split — a second command line on llama-server, inline flags on koboldcpp |
| `test_llm_gateway.py` | the **LLM gateway** end to end against a stand-in backend that is a real subprocess (same argv shape, same `/health` probe, real sockets): connecting with nothing loaded, the first POST loading the model and being forwarded, SillyTavern's `dry_sequence_breakers` string reaching the model as an array, an unknown field named in a 400 being dropped and retried, streaming passing through chunk by chunk, and every way the VRAM goes back — the explicit unload, the queue hook that spares prompts holding the pack's own two nodes, and the reload on the next request |
| `test_gguf_info.py` | reading a GGUF's own answers out of its header — the hand-rolled KV parser against **synthesised GGUF bytes** (a real key placed after a skipped 9000-entry array, so an off-by-one in the skip fails loudly), and the chat-template probe against templates that behave like the real families: Qwen-style effort validation (only what it accepts survives, its default is found), Gemma-style `enable_thinking` with the opposite polarity and no effort at all, an mmproj, a template that refuses a system turn, no template, and a file that is not a GGUF |
| `test_llm_reasoning.py` | the Settings node's `enable_thinking` / `reasoning_effort` — what each option puts in the request (and that `model default` puts nothing), that neither touches the load signature, that they are appended last so saved workflows keep their widget values, and the reasoning split for templates that prefill the opening `<think>` |
| `test_send_image.py` | `Send Image to Chat` — megapixel downscale, the content-hash filename, the payload, and `attachments.discard()` including everything it must refuse to delete |
| `test_send_image_log.py` | `Send Image to Live Log 📜` — which frames of a batch go over the websocket (and that `all` is capped), the block label it builds, the encoder-refused warning, and the channel + node id the event carries |
| `test_dream_board.py` | `Dream Board` — the whole "pictures define the shots" rule, the outputs, the `MORPHEUS_SHOT` chain |
| `test_storyboard.py` | `Morpheus Storyboard.write()` over a **faked LLM** — filling a wired chain in place vs appending, per-shot keyframes/durations/links, the beats override |
| `test_phantas_timing.py` | Phantas' clock — the fifteen legal shot lengths (checked against ComfyUI's own `align_frame_count`), the three counting units, and laying a target length onto shots by weight to within half a grid step |
| `test_phantas_board.py` | `Phantas Storyboard.write()` over a **faked LLM** — the counting, the generated plan grammar, the bible stamped byte-for-byte, causal keys, the prompt override, and the over-determined-target error |
| `test_phantas.py` | `Phantas.render()` over a **stubbed sampler** with a real disk cache — the shot chain and its shared boundary frames, the anchor rules, both reference mechanisms, `redo`, and that a cached frame is bit-identical to the fresh one |
| `test_diskcache.py` | `util/diskcache.py` and the Morpheus adapter over it — causal keys, content hashes, the fp16 store round-trip, LRU pruning |
| `test_lora_triggers.py` | `_with_triggers` — where trigger words land in a MiniMax prompt, and that they never land in `[Negative]` |
| `test_model_triggers.py` | the Model Library's LoRA trigger words end to end — harvesting them out of a captured recipe (order, dedupe, a LoRA turned off), the store's keep-on-None rule, Model Select's prompt join / encode / zeroed negative, that no prompt means no encode at all, that a resident bundle is not unloaded on a prompt edit, and Capture's starting preset. Also the store's **write safety** (an unreadable file refuses every write and leaves the file alone; each write rolls a `.bak`) and **family** rename / delete across every holder at once. Runs against a temp store, never the real library |
| `test_save_clip.py` | `Save Clip`'s timeline — the plan read for its proportions and scaled onto the audio (so a slideshow cannot drift off its song), the three slide layouts (subdividing, cycling, the chorus shot coming back, neighbours on the same picture fused), the crossfade centred on the cut and clamped to its shorter neighbour, the Ken Burns moves, and the .srt matched to sections by label. No torch, no PyAV, no PIL — the encoder is ComfyUI's own recipe and fails loudly on the first frame |
| `test_card_presets.py` | the Card Presets store as the card library's editor uses it — the field schema it reads off the card nodes themselves (order, labels, the multiline flag, the save-only fields left out), renaming in one write (no ghost left behind, tags inherited, a stale `old_name` degrading to a create), and the preview renderer over unsaved values. Runs against a temp store, never the real library |
| `test_grammar_presets.py` | `Prompt Presets` (class id `GrammarPresets`) — the old Grammar Presets file read as grammar-only presets and rewritten in the new shape on the next save, built-ins read-only with an edit sitting over them and deleting it restoring the original, a preset with neither field refused, rename in one write, and the node emitting `grammar` / `prompt` / `name` but stopping on a preset the library doesn't have instead of emitting nothing. Runs against a temp store, never the real library |
| `test_siren_cast.py` | `Siren Cast` — plan parsing (lengths in seconds / bars / `m:ss`, voices, the 4th column), the per-section caption and its negative under each `guidance` mode, and that `seconds` matches the codes actually written |
| `test_siren_score.py` | `Siren Score` — section and voice detection off a lyric sheet, syllable counting, the backwards length split (Hamilton on 2-bar units, floors, `tail_bars`, `pad_placement`) and the rate it reports |
| `test_lazy_guard.py` | `util/imports.py`'s `defuse_lazy_modules()` — speechbrain parks unimportable `LazyModule`s in `sys.modules` and its `inspect` guard only matches forward slashes, so on Windows `inspect.getmodule()` raises for every node. Checked against a stand-in with the same failure mode (only the unimportable entries are stubbed, once per process, nothing outside the named package touched), then against the real speechbrain when it is installed |
| `test_show_text.py` | `Show Text (Markdown)` and `Show Text (Lite)` — `use_saved_text` keeps the upstream from running (`value` declared lazy, `check_lazy_status` requesting nothing when frozen or unconnected, the list-wrapped toggle), frozen vs live output, autosave writing `<save_path>.md` and Lite writing nothing, and Lite having no STRING input, so a text link dropped onto a fresh node lands on `value` instead of the hidden `saved_text` |
| `test_stash.py` | `Any Stash` — `use_saved` keeps the upstream from running (lazy `value`, nothing requested when frozen or unconnected), a `shots`-shaped value with tensors coming back from disk after a restart, a list input stashed whole, `keep` = `memory` holding the same object and writing no file, an unpicklable value falling back to memory without leaving a stale file, slot names that cannot leave the stash folder, and `IS_CHANGED` moving only while frozen |
| `test_text_split.py` | `Text Split` — `list` is a ComfyUI list and `count` is not, a plain delimiter is literal (newline by default, regex metacharacters just characters), `use_regex` splits on a pattern without its capture groups leaking in as items or `None`, an empty delimiter splits on whitespace instead of raising, and what `strip` / `skip_empty` each drop |
| `test_audio_sr.py` | `Audio SR` — the chunk plan and its pulled-back tail, the periodic-Hann crossfade summing to 1, mid/side vs sum-to-mono, `match_level` below the roll-off, and `defuse_lazy_modules()` |
| `test_echo_translit.py` | Echo's romanizer — that nothing outside `MMS_FA`'s 28-character dictionary can ever reach the model, the uk/ru fork on `г` and `и` guessed per word from the letters only one language has, the silent soft signs against a real inner apostrophe, and that the DISPLAY spelling survives everything the aligner needed |
| `test_echo_subs.py` | Echo's subtitle files — the three parts of ASS that are byte order rather than taste: `&HAABBGGRR` with blue first and alpha meaning transparency, Primary/Secondary being the sung/unsung pair the names suggest backwards, and 400 random lines proving the `\k` runs sum to the event's own length instead of drifting a centisecond per word |
| `test_echo_track.py` | Echo's windowing — a plan row is the alignment unit (so sub-sections alternating voices stay together), a window is bounded by its section and never by the song, the corrected span is where the words are rather than where the plan said, and an unspellable word is carried onto its neighbours instead of vanishing off the screen |
| `test_echo_align.py` | The aligner's orchestration over a STUB that obeys the one real constraint (words must be placed INSIDE the window given) — anchoring reproduces the author's own take: un-anchored 1 of 6 sections fits its window, anchored 6 of 6, and the never-sung Outro stops being laid on top of the chorus that IS singing. Plus the parts that need no weights — the encode-window split that must never lose a line (with overlapping seams so a word on a split point is still inside some window), and the length-weighted word confidence |
| `test_echo_plan.py` | The corrected plan Echo writes back, built from the author first real song — a section found INSIDE the one before it used to make a negative-length row that clamped to `0.00s` and was then dropped by the parser, deleting a section from the table whose job is to be trustworthy. Now emitted in found order, every row positive, the overlap named. Also that five instrumental `Break` rows against one marker is not a fault worth warning about, while a chorus sung more often than the plan allows still is |
| `test_echo_burn.py` | Karaoke painted onto a frame — that a line is laid out and drawn ONCE for the whole render (asserted by counting layouts after 240 frames, not by trusting the comment), that the wipe only ever advances, that a line lands inside the frame in all three positions and wraps when it is too wide, and that the singer colour reaches the pixels only after the words are sung. PIL only |
| `test_docs.py` | `tools/gen_readme_index.py --check` — the README index matches the registered nodes, every node folder has a `docs/` section, every local link and anchor resolves, and every backticked term is a real input/output |
| `js/build_chat.mjs` | `web/chat_llm.js` + `web/chat_send.js` — the attachment tray, paste/upload, 🗑 Clear and its file cleanup, `sendToChat` |
| `js/build_dream_board.mjs` | `web/dream_board.js` — the JS shot-derivation port (same fixtures as the Python one), the snapshot pull, ref holding |
| `js/build_model_presets.mjs` | `web/model_presets.js` — the saved-workflow migration (Model Select's and Settings Select's outputs re-ordered by NAME so any older layout works, width/height wires dropped from the link table, the target inputs and the slots alike, `widgets_values` anchored from the END per node, and idempotence) plus the Library dialog's two reachability sections: shared presets listed with no models in the library at all, and a family's armed delete posting once for every holder |
| `js/build_card_presets.mjs` | `web/card_presets.js` — the **card library** dialog against a stubbed backend that behaves like the real routes: the rename following every node that picked the card (and no node that merely owns a `preset` widget), the values merge that keeps the fields the editor never drew, the editor end to end (opens on the card, previews the block, a new card taking its library name from Name until you type one), search / tag narrowing / focus-first ordering, and the armed delete |
| `js/build_grammar_presets.mjs` | `web/grammar_presets.js` — the **prompt library** dialog against a stubbed backend that behaves like the real routes: a rename following every node that picked the preset, a renamed built-in saved as a copy beside it (no `old_name` that would silently reset it), creating or renaming onto a taken name stopped before anything is posted, a grammar-only preset saving, and the armed delete with reset standing in for it on an edited built-in |
| `js/build_ouroboros_log.mjs` | `web/ouroboros_log.js` — the **Ouroboros Live Log**, driven through ComfyUI's own lifecycle (onNodeCreated / onConfigure / onRemoved, nodes entering and leaving `app.graph`). It is about DELIVERY, because the reported failure was the log going quiet: every live node gets every event even when another node's row throws, a node the frontend rebuilt without firing onRemoved is dropped rather than left to shadow the live one and double its history, and a re-run ComfyUI served from its execution cache says so instead of showing an empty log |
| `js/build_llm_server_log.mjs` | `web/llm_server_log.js` — the LLM Server live log against a stubbed backend: one request is two events and must be ONE row (opened on arrival, filled in on completion) with an unmatched result still showing, the backlog fetch overlapping the websocket without rendering anything twice, message text appearing only when the event carried it, polls collapsing into a counted row, the row cap, and the same fan-out rules as the Ouroboros log |
| `js/build_group_control.mjs` | `web/group_control.js` — the **group links** engine: the pure resolver (polarity, one-of, chains, contradictory cycles) and the live side against a hand-built graph — toggling, changes made outside the panel, pause, bulk overrides, and the nested-group snapshot/restore |

A JS suite is *assembled*: `build_*.mjs` concatenates `js/stubs.mjs`, the extension file with its
`import` lines stripped, and the assertions, then writes `run_*.mjs` and `run.py` executes it. That
is how a test reaches module-private functions and can call the real `setup()`, `onExecuted` and
widget callbacks. The generated `run_*.mjs` are build artifacts and are git-ignored.

## What is NOT here — read this before trusting a green run

- **Most of the pack.** These suites cover `local_llm/`, `morpheus/`, the pure logic of `siren/`
  (Cast's plan parsing and Score's length maths, not a sampling run), `audio_sr/`, `lora/` and three
  `web/*.js` files. Chimera, Image Compare, Ouroboros, Vision Judge, the model/prompt presets nodes,
  `util/`, `loops/`, `accumulators/` and the rest — well over half of the 90 nodes — have no tests at
  all. The `docs` suite is not coverage either: it checks what the README *says* about a node, never
  what the node does.
- **Nothing real is loaded.** No llama.cpp, no H3, no diffusion model, no VAE. `llama_cpp` is a
  stub, the LLM call in the storyboard suite is a stub, and the H3 frame grid is faked in the Dream
  Board suite. These prove control flow and data shape, never that a model behaves.
- **No browser.** The JS suites run against a hand-written DOM stub, so they verify logic and
  wiring, not rendering, layout or ComfyUI integration. Two live bugs this year — a stale widget
  read and a missing delete affordance — were invisible here and only turned up in the real app.
- **No graph execution.** Nothing checks that a node's declared inputs match how ComfyUI actually
  calls it, beyond the signature checks in the trigger suite.

So: a regression net for the LLM / chat / Morpheus text path. Still test in the real app.

## Adding to a suite

Fixtures are synthetic and must stay that way — no real conversation content, ever. `_env.py` has
the shared plumbing: `load_pack()` for the whole pack, `fake_package()` + `load_module()` to load
one module without dragging its neighbours in, and `Checker` for the `check(label, cond, extra)`
lines every suite prints.
