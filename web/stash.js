import { app } from "../../scripts/app.js";

// Any Stash — the slot name is the value's whole identity, so a node never gets one by accident
// that another node already has: a new node gets a random slot, a pasted one gets the original's
// with the number bumped ("shots" → "shots 2" → "shots 3"), the way a copied Set Results gets the
// next index. Typing a slot in by hand is how two nodes share one on purpose, and that is left
// alone. The title shows the slot, and 🔒 while the node is frozen.
const wv = (node, name) => node.widgets?.find((w) => w.name === name);

function retitle(node) {
  node.title = `${wv(node, "use_saved")?.value ? "🔒 " : ""}Stash ${wv(node, "slot")?.value || "?"}`;
}

function nextFreeSlot(slot, taken) {
  if (!slot) return "stash-" + Math.random().toString(36).slice(2, 8);
  if (!taken.has(slot)) return slot;
  const m = /^(.*?)\s*(\d+)$/.exec(slot);
  const base = m ? m[1] : slot;
  let n = m ? Number(m[2]) : 1;
  do n++; while (taken.has(`${base} ${n}`));
  return `${base} ${n}`;
}

function ownSlot(node) {
  const slot = wv(node, "slot");
  if (!slot) return;
  const taken = new Set((node.graph?._nodes || [])
    .filter((n) => n !== node && n.type === node.type).map((n) => wv(n, "slot")?.value));
  slot.value = nextFreeSlot(slot.value, taken);
}

app.registerExtension({
  name: "Kinburg.AnyStash",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== "KinburgAnyStash") return;
    const onAdded = nodeType.prototype.onAdded;
    nodeType.prototype.onAdded = function () {
      const r = onAdded?.apply(this, arguments);
      this._justAdded = true;
      const retit = () => retitle(this);
      for (const wn of ["slot", "use_saved"]) {
        const wd = wv(this, wn);
        if (wd) { const cb = wd.callback; wd.callback = function (...a) { const rr = cb?.apply(this, a); retit(); return rr; }; }
      }
      if (!app.configuringGraph) ownSlot(this); // menu-add
      retit();
      return r;
    };
    const onConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const r = onConfigure?.apply(this, arguments);
      // Paste: configure() just restored the COPIED slot. A workflow load comes through here too,
      // but with app.configuringGraph true, so saved slots (shared ones included) are kept.
      if (this._justAdded && this.graph && !app.configuringGraph) ownSlot(this);
      this._justAdded = false;
      retitle(this);
      return r;
    };
  },
});
