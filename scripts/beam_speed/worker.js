// Times the converter's search (roadmap phase 9) on the lines of inputs.txt,
// in a Web Worker as the page will run it. `make beam-speed` builds it.
import init, { Beam } from "./pkg/tinylm_wasm.js";

const get = async (path, as) => {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`);
  return response[as]();
};

const at = (sorted, share) => sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * share))];

onmessage = async () => {
  try {
    await init();
    const [index, scripts, model, inputs] = await Promise.all([
      get("index.tsv", "text"),
      get("script.tsv", "text"),
      get("model.tslm", "arrayBuffer"),
      get("inputs.txt", "text"),
    ]);
    let start = performance.now();
    const beam = new Beam(index, scripts, new Uint8Array(model));
    postMessage(`load ${(performance.now() - start).toFixed(0)} ms`);

    // Output characters stand for tokens: a chunk is at most 64 of them.
    const buckets = [[10, []], [20, []], [40, []], [Infinity, []]];
    const all = [];
    let tokens = 0;
    for (const line of inputs.split("\n").filter(Boolean)) {
      start = performance.now();
      const [ran, text] = beam.convert(line).split("\t");
      const ms = performance.now() - start;
      tokens += Number(ran);
      all.push(ms);
      buckets.find(([longest]) => [...text].length <= longest)[1].push(ms);
    }
    const line = (name, times) => {
      times.sort((a, b) => a - b);
      return `${name}: ${times.length} texts, p50 ${at(times, 0.5).toFixed(0)} ms, p95 ${at(times, 0.95).toFixed(0)} ms, max ${times.at(-1).toFixed(0)} ms`;
    };
    const sum = all.reduce((a, b) => a + b, 0);
    postMessage(line("all", all));
    for (const [longest, times] of buckets) {
      if (times.length) postMessage(line(`up to ${longest} characters`, times));
    }
    postMessage(`${((tokens / sum) * 1e3).toFixed(0)} tokens/s`);
    postMessage("done");
  } catch (error) {
    postMessage(`failed: ${error}`);
  }
};
