// Search logic shared by the browser worker and scripts/test_search.mjs.
const QUERY_PREFIX = "Represent this sentence for searching relevant passages: ";
const DIMS = 384;
const KEYWORD_WEIGHT = 0.15;
const STOP = new Set(("a an and are as at be been but by can did do does for from had has have how i if in into is it " +
  "its me my of on or our should so that the their them they this to was we were what when where which who why " +
  "will with would you your about talk talked say said episode podcast").split(" "));

// BERT WordPiece, matching the tokenizer used by scripts/build_search.py.
export function makeTokenizer(vocabText) {
  const vocab = new Map(vocabText.split("\n").map((token, i) => [token, i]));
  return (text) => {
    const clean = text.toLowerCase().normalize("NFD").replace(/\p{Mn}/gu, "");
    const words = clean.match(/[^\s\p{P}$+<=>^`|~]+|[\p{P}$+<=>^`|~]/gu) || [];
    const ids = [vocab.get("[CLS]")];
    for (const word of words) {
      const pieces = [];
      let start = 0;
      while (start < word.length) {
        let end = word.length, id;
        for (; end > start; end--) {
          id = vocab.get((start ? "##" : "") + word.slice(start, end));
          if (id !== undefined) break;
        }
        if (id === undefined) break;
        pieces.push(id);
        start = end;
      }
      ids.push(...(start < word.length ? [vocab.get("[UNK]")] : pieces));
    }
    return [...ids.slice(0, 511), vocab.get("[SEP]")];
  };
}

export function makeEmbedder(ort, session, tokenize) {
  return async (text) => {
    const ids = tokenize(text);
    const tensor = (values) => new ort.Tensor("int64", BigInt64Array.from(values, BigInt), [1, ids.length]);
    const output = await session.run({
      input_ids: tensor(ids), attention_mask: tensor(ids.map(() => 1)), token_type_ids: tensor(ids.map(() => 0)),
    });
    const vector = Float32Array.from(Object.values(output)[0].data.subarray(0, DIMS));  // the [CLS] token
    const length = Math.hypot(...vector);
    return vector.map((x) => x / length);
  };
}

const terms = (text) => (text.toLowerCase().replace(/['’]/g, "").match(/[a-z0-9]+/g) || [])
  .filter((w) => !STOP.has(w))
  .map((w) => w.length > 4 ? w.replace(/(ing|ed|es|s)$/, "") : w);

// episodes: [{number, title, page, passages: [[[anchor, seconds, text], ...]], vectors: Int8Array}]
export function makeSearch(episodes, embed) {
  const docs = [];
  for (const episode of episodes) {
    episode.passages.forEach((sentences, i) => {
      const words = terms(sentences.map((s) => s[2]).join(" "));
      const counts = new Map();
      for (const w of words) counts.set(w, (counts.get(w) || 0) + 1);
      docs.push({ episode, i, sentences, counts, length: words.length,
                  vector: episode.vectors.subarray(i * DIMS, (i + 1) * DIMS) });
    });
  }
  const average = docs.reduce((sum, d) => sum + d.length, 0) / docs.length;
  const found = new Map();
  for (const d of docs) for (const w of d.counts.keys()) found.set(w, (found.get(w) || 0) + 1);
  const idf = (w) => Math.log(1 + (docs.length - (found.get(w) || 0) + 0.5) / ((found.get(w) || 0) + 0.5));
  const similarity = (query, vector) => vector.reduce((sum, x, k) => sum + x * query[k], 0) / 127;

  async function search(text, limit = 8) {
    const query = await embed(QUERY_PREFIX + text);
    const wanted = [...new Set(terms(text))];
    for (const d of docs) {
      d.keyword = wanted.reduce((sum, w) => {
        const n = d.counts.get(w) || 0;
        return sum + idf(w) * (n * 2.2) / (n + 1.2 * (0.25 + 0.75 * d.length / average));
      }, 0);
    }
    const top = Math.max(1e-9, ...docs.map((d) => d.keyword));
    for (const d of docs) d.score = similarity(query, d.vector) + KEYWORD_WEIGHT * d.keyword / top;
    const chosen = [];
    for (const d of [...docs].sort((a, b) => b.score - a.score)) {
      // Neighbouring passages share a sentence; show only the better one.
      if (chosen.some((c) => c.episode === d.episode && Math.abs(c.i - d.i) <= 1)) continue;
      chosen.push(d);
      if (chosen.length === limit) break;
    }
    const best = (d, scores) => scores.indexOf(Math.max(...scores));
    const results = chosen.map((d) => ({
      number: d.episode.number, title: d.episode.title, page: d.episode.page, sentences: d.sentences,
      best: best(d, d.sentences.map((s) => terms(s[2]).filter((w) => wanted.includes(w))
        .reduce((sum, w) => sum + idf(w), 0))),
    }));
    return { query, wanted, results };
  }

  // Slower second pass: pick the sentence in each passage closest in meaning.
  async function refine({ query, wanted, results }, cancelled = () => false) {
    for (const result of results) {
      const scores = [];
      for (const [, , text] of result.sentences) {
        if (cancelled()) return false;
        const shared = new Set(terms(text).filter((w) => wanted.includes(w))).size;
        scores.push(text.split(" ").length < 5 ? -1
          : similarity(query, (await embed(text)).map((x) => x * 127)) + 0.2 * shared / (wanted.length || 1));
      }
      result.best = scores.indexOf(Math.max(...scores));
    }
    return true;
  }
  return { search, refine };
}

export async function loadEpisodes(manifest, getJson) {
  return Promise.all(manifest.map(async (episode) => {
    const data = await getJson(`${episode.file}?v=${episode.hash}`);
    const bytes = Uint8Array.from(atob(data.vectors), (c) => c.charCodeAt(0));
    return { ...episode, passages: data.passages, vectors: new Int8Array(bytes.buffer) };
  }));
}
