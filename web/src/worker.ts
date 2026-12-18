// The converter in a Web Worker, so that typing stays responsive while the
// language model runs: loads everything once, then answers each text posted
// to it with a `Reply`.

import init, { Converter } from "./pkg/segmenter_wasm.js";

export type Reply =
  /** Bytes of the language model so far. Of how many is written in the page
   *  (#progress): the site sends the model compressed, and announces only the
   *  compressed length. */
  | { kind: "loading"; loaded: number }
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
  const { body } = await load(MODEL_URL);
  let loaded = 0;
  const counter = new TransformStream<Uint8Array, Uint8Array>({
    transform(chunk, controller) {
      loaded += chunk.length;
      reply({ kind: "loading", loaded });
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
