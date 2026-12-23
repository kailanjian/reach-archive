// Downloads the model and index, then answers queries off the main thread.
import * as ort from "./vendor/ort/ort.wasm.bundle.min.mjs";
import { loadEpisodes, makeEmbedder, makeSearch, makeTokenizer } from "./search-core.js";

ort.env.wasm.numThreads = 1;  // GitHub Pages can't send the headers threads need
ort.env.wasm.wasmPaths = new URL("./vendor/ort/", import.meta.url).href;

async function get(path, options) {
  const response = await fetch(new URL(path, import.meta.url), options);
  if (!response.ok) throw new Error(`${path}: ${response.status}`);
  return response;
}

async function load() {
  const manifest = await (await get("./search/index.json", { cache: "no-cache" })).json();
  const [episodes, vocab, model] = await Promise.all([
    loadEpisodes(manifest, async (path) => (await get(path)).json()),
    get("./vendor/bge-small/vocab.txt").then((r) => r.text()),
    get("./vendor/bge-small/model_quantized.onnx").then((r) => r.arrayBuffer()),
  ]);
  const session = await ort.InferenceSession.create(new Uint8Array(model));
  const engine = makeSearch(episodes, makeEmbedder(ort, session, makeTokenizer(vocab)));
  await engine.search("warm up");
  return engine;
}

const ready = load();
ready.then(() => postMessage({ type: "ready" }), (error) => postMessage({ type: "error", message: String(error) }));

let latest = 0;
let queue = Promise.resolve();
onmessage = ({ data: { id, text } }) => {
  latest = id;
  // One at a time: the model session cannot run two requests at once.
  queue = queue.then(async () => {
    if (id !== latest) return;
    const engine = await ready;
    const found = await engine.search(text);
    if (id !== latest) return;
    postMessage({ type: "results", id, results: found.results });
    // Yield between sentences so a newer query can cancel this one.
    const cancelled = () => id !== latest;
    if (await engine.refine(found, cancelled)) postMessage({ type: "results", id, results: found.results });
  }).catch((error) => postMessage({ type: "failed", id, message: String(error) }));
};
