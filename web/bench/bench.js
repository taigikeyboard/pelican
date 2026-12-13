const $ = (id) => document.getElementById(id);
const lines = [`userAgent: ${navigator.userAgent}`, `cores: ${navigator.hardwareConcurrency}`];
const log = (s) => {
  lines.push(s);
  $("log").textContent = lines.join("\n");
};
log("");

$("start").onclick = () => {
  $("start").disabled = true;
  $("status").textContent = "Loading the model…";
  const worker = new Worker("worker.js", { type: "module" });
  worker.onmessage = ({ data: m }) => {
    if (m.type === "load") {
      log(`model ${m.mb.toFixed(1)} MB: fetch ${m.fetchMs.toFixed(0)} ms, parse ${m.parseMs.toFixed(0)} ms`);
      $("status").textContent = "Checking log-likelihoods…";
    } else if (m.type === "parity") {
      log(`max |ΔLL| against the numpy reference: ${m.worst.toExponential(2)} (log10)`);
      $("status").textContent = "Timing…";
    } else if (m.type === "row") {
      // Tokens the forward pass runs: a candidate's last token is never input.
      const tokens = 1 + m.ctx + m.n * (m.len - 1);
      const row = `${m.ctx} + ${m.n} × ${m.len}`;
      $("rows").insertAdjacentHTML(
        "beforeend",
        `<tr><td>${row}</td><td>${m.median.toFixed(1)}</td><td>${m.min.toFixed(1)}</td><td>${((tokens / m.median) * 1e3).toFixed(0)}</td></tr>`,
      );
      log(`${row}: median ${m.median.toFixed(1)} ms, min ${m.min.toFixed(1)} ms`);
    } else if (m.type === "done") {
      $("status").textContent = "Done.";
      $("copy").disabled = false;
    } else if (m.type === "error") {
      $("status").textContent = `Failed: ${m.message}`;
      log(`error: ${m.message}`);
    }
  };
  worker.postMessage("start");
};

$("copy").onclick = () => navigator.clipboard.writeText(lines.join("\n"));
