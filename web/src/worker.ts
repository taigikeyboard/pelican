// The converter in a Web Worker, so that typing stays responsive while the
// language model runs: loads everything once, then answers each text posted
// to it with a `Reply`.

import init, { Converter } from "./pkg/segmenter_wasm.js";

export type Reply =
  /** Bytes of the language model so far; `total` is null when not announced. */
  | { kind: "loading"; loaded: number; total: number | null }
  | { kind: "ready" }
  /** The `Output` of one posted text, as JSON. */
  | { kind: "converted"; output: string }
  | { kind: "failed"; error: string };

const INDEX_URL = "index.tsv.gz";
const SCRIPT_URL = "script.tsv.gz";
const MODEL_URL = "hanlo.tslm";

function reply(message: Reply): void {
  postMessage(message);
}

async function load(url: string): Promise<Response & { body: ReadableStream<Uint8Array> }> {
  const response = await fetch(url);
  if (!response.ok || !response.body) {
    throw new Error(`${url}: HTTP ${response.status}`);
  }
  return response as Response & { body: ReadableStream<Uint8Array> };
}

async function loadGzipText(url: string): Promise<string> {
  const { body } = await load(url);
  return new Response(body.pipeThrough(new DecompressionStream("gzip") as ReadableWritablePair)).text();
}

async function loadModel(): Promise<Uint8Array> {
  const { body, headers } = await load(MODEL_URL);
  // The length of a compressed response is not that of its content.
  const length = headers.get("Content-Encoding") ? null : headers.get("Content-Length");
  const total = length === null ? null : Number(length);
  let loaded = 0;
  const counter = new TransformStream<Uint8Array, Uint8Array>({
    transform(chunk, controller) {
      loaded += chunk.length;
      reply({ kind: "loading", loaded, total });
      controller.enqueue(chunk);
    },
  });
  return new Uint8Array(await new Response(body.pipeThrough(counter)).arrayBuffer());
}

const converter = Promise.all([loadGzipText(INDEX_URL), loadGzipText(SCRIPT_URL), loadModel(), init()]).then(
  ([index, scripts, model]) => new Converter(index, scripts, model),
);

const fail = (error: unknown) => reply({ kind: "failed", error: String(error) });

converter.then(() => reply({ kind: "ready" }), fail);

onmessage = async ({ data }: MessageEvent<string>) => {
  try {
    reply({ kind: "converted", output: (await converter).convert(data) });
  } catch (error) {
    fail(error);
  }
};
