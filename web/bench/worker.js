// Phase 6 spike (docs/roadmap.md): runs 會意 in a Web Worker, as phase 10
// would, so the timings include no main-thread contention.
import init, { Lm } from "./pkg/tinylm_wasm.js";

// (context tokens, candidates, candidate tokens): the configurations of
// crates/tinylm-wasm/examples/bench.rs (which takes 7 runs, not 5).
const CONFIGS = [
  [0, 1, 63],
  [0, 4, 63],
  [0, 8, 63],
  [0, 16, 63],
  [31, 8, 32],
  [31, 16, 32],
  [47, 16, 16],
  [0, 8, 20],
];
const REPS = 5;

const post = (type, data) => postMessage({ type, ...data });

onmessage = async () => {
  try {
    await init();
    let t = performance.now();
    const [bytes, fixture] = await Promise.all([
      fetch("tinylm.sjtl").then((r) => {
        if (!r.ok) throw new Error(`tinylm.sjtl: HTTP ${r.status}`);
        return r.arrayBuffer();
      }),
      fetch("parity.json").then((r) => {
        if (!r.ok) throw new Error(`parity.json: HTTP ${r.status}`);
        return r.json();
      }),
    ]);
    const fetchMs = performance.now() - t;
    t = performance.now();
    const lm = new Lm(new Uint8Array(bytes));
    post("load", { fetchMs, parseMs: performance.now() - t, mb: bytes.byteLength / 1e6 });

    let worst = 0;
    for (const g of fixture.groups) {
      const got = lm.ll(g.context, g.cands.join("\n"));
      g.ll.forEach((want, i) => (worst = Math.max(worst, Math.abs(want - got[i]))));
    }
    post("parity", { worst });

    for (const [ctx, n, len] of CONFIGS) {
      lm.synthetic(ctx, n, len, 99); // warm-up
      const times = [];
      for (let rep = 0; rep < REPS; rep++) {
        const s = performance.now();
        lm.synthetic(ctx, n, len, rep);
        times.push(performance.now() - s);
      }
      times.sort((a, b) => a - b);
      post("row", { ctx, n, len, median: times[REPS >> 1], min: times[0] });
    }
    post("done", {});
  } catch (e) {
    post("error", { message: String(e) });
  }
};
