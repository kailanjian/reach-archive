// Run the site's own search code on the questions in search_questions.json.
//     node scripts/test_search.mjs [--verbose]
// A question passes when a top-5 result is from the expected episode and contains the pattern.
import { readFile } from "node:fs/promises";
import * as ort from "../docs/vendor/ort/ort.wasm.bundle.min.mjs";
import { loadEpisodes, makeEmbedder, makeSearch, makeTokenizer } from "../web/search-core.js";

const site = new URL("../docs/", import.meta.url);
const json = async (path) => JSON.parse(await readFile(new URL(path.split("?")[0], site)));
ort.env.wasm.numThreads = 1;
const vocab = await readFile(new URL("vendor/bge-small/vocab.txt", site), "utf8");
const session = await ort.InferenceSession.create(await readFile(new URL("vendor/bge-small/model_quantized.onnx", site)));
const embed = makeEmbedder(ort, session, makeTokenizer(vocab));
const engine = makeSearch(await loadEpisodes(await json("search/index.json"), json), embed);
const questions = JSON.parse(await readFile(new URL("search_questions.json", import.meta.url)));

let top5 = 0, top1 = 0, sentence = 0;
const started = Date.now();
for (const [question, episode, pattern] of questions) {
  const found = await engine.search(question);
  await engine.refine(found);
  const wanted = new RegExp(pattern, "i");
  const rank = found.results.findIndex((r) => r.number === episode && wanted.test(r.sentences.map((s) => s[2]).join(" ")));
  const hit = rank >= 0 && rank < 5;
  top5 += hit;
  top1 += rank === 0;
  if (hit) sentence += wanted.test(found.results[rank].sentences[found.results[rank].best][2]);
  if (!hit || process.argv.includes("--verbose")) {
    const r = found.results[hit ? rank : 0];
    console.log(`${hit ? "ok " + (rank + 1) : "MISS"}  ${question}\n      ep ${r.number}: ${r.sentences[r.best][2].slice(0, 110)}`);
  }
}
console.log(`top 5: ${top5}/${questions.length}, top 1: ${top1}, highlighted sentence has the phrase: ${sentence}/${top5}, ${Math.round((Date.now() - started) / questions.length)} ms per question`);
