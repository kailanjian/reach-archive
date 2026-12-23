// Click a word or highlight text in a transcript to suggest a fix.
// It opens a pre-filled GitHub issue; the reader presses Submit there.
(() => {
  const main = document.querySelector("main");
  if (!main) return;
  const ISSUES = "https://github.com/kailanjian/reach-archive/issues/new";

  const style = document.createElement("style");
  style.textContent = `
    .suggest-pill, .suggest-box { position: fixed; left: 50%; transform: translateX(-50%); bottom: 1rem;
      background: Canvas; color: CanvasText; border: 1px solid var(--line); box-shadow: 0 4px 18px #0004; z-index: 10; }
    .suggest-pill { font: inherit; padding: .5rem 1.1rem; border-radius: 2rem; cursor: pointer; white-space: nowrap; }
    .suggest-box { box-sizing: border-box; width: min(34rem, calc(100% - 1.5rem)); border-radius: .8rem; padding: .9rem; }
    .suggest-box blockquote { margin: 0 0 .6rem; color: var(--muted); max-height: 5rem; overflow: auto; }
    .suggest-box textarea { box-sizing: border-box; width: 100%; font: inherit; }
    .suggest-box button { font: inherit; margin: .5rem .5rem 0 0; padding: .3rem .9rem; }
    .suggest-box small { display: block; color: var(--muted); margin-top: .4rem; }`;
  document.head.append(style);

  const make = (tag, props = {}) => Object.assign(document.createElement(tag), props);
  const pill = make("button", { type: "button", className: "suggest-pill", textContent: "Suggest a fix", hidden: true });
  const box = make("form", { className: "suggest-box", hidden: true });
  const quote = make("blockquote");
  const input = make("textarea", { rows: 3, required: true, placeholder: "What should it say?" });
  input.setAttribute("aria-label", "Your suggestion");
  const cancel = make("button", { type: "button", textContent: "Cancel" });
  box.append(quote, input, make("button", { textContent: "Open on GitHub" }), cancel,
    make("small", { textContent: "You'll need a GitHub account, and press Submit on the next page." }));
  document.body.append(pill, box);

  let picked = null; // { text, sentence }

  const sentenceOf = (node) => (node.nodeType === 1 ? node : node.parentElement)?.closest("main .s");

  // The word under a click, for readers who tap rather than highlight.
  function wordAt(x, y) {
    let node, offset;
    if (document.caretPositionFromPoint) {
      const p = document.caretPositionFromPoint(x, y);
      if (p) ({ offsetNode: node, offset } = p);
    } else if (document.caretRangeFromPoint) {
      const r = document.caretRangeFromPoint(x, y);
      if (r) ({ startContainer: node, startOffset: offset } = r);
    }
    if (!node || node.nodeType !== 3 || !sentenceOf(node)) return null;
    const text = node.textContent;
    let start = offset, end = offset;
    while (start > 0 && /\S/.test(text[start - 1])) start--;
    while (end < text.length && /\S/.test(text[end])) end++;
    const word = text.slice(start, end).replace(/^[^\p{L}\p{N}]+|[^\p{L}\p{N}]+$/gu, "");
    return word ? { text: word, sentence: sentenceOf(node) } : null;
  }

  function highlighted() {
    const selection = getSelection();
    const text = selection.toString().replace(/\s+/g, " ").trim();
    if (!text || !selection.rangeCount) return null;
    const range = selection.getRangeAt(0);
    if (!main.contains(range.commonAncestorContainer)) return null;
    const sentence = sentenceOf(range.startContainer) || [...main.querySelectorAll(".s")].find((s) => range.intersectsNode(s));
    return sentence ? { text, sentence } : null;
  }

  function offer(choice) {
    if (!box.hidden) return; // don't change the text under someone who is typing
    picked = choice;
    pill.hidden = !choice;
  }

  let timer;
  document.addEventListener("selectionchange", () => {
    clearTimeout(timer);
    timer = setTimeout(() => { const h = highlighted(); if (h) offer(h); else if (!getSelection().isCollapsed) offer(null); }, 200);
  });
  document.addEventListener("click", (event) => {
    if (pill.contains(event.target) || box.contains(event.target) || highlighted()) return;
    offer(event.target.closest("a") ? null : wordAt(event.clientX, event.clientY));
  });

  pill.addEventListener("pointerdown", (event) => event.preventDefault()); // keep the selection
  pill.addEventListener("click", () => {
    if (!picked) return;
    quote.textContent = `“${picked.text}”`;
    pill.hidden = true;
    box.hidden = false;
    input.value = "";
    input.focus();
  });

  const close = () => { box.hidden = true; picked = null; };
  cancel.addEventListener("click", close);
  document.addEventListener("keydown", (event) => { if (event.key === "Escape") { close(); pill.hidden = true; } });

  box.addEventListener("submit", (event) => {
    event.preventDefault();
    if (!input.value.trim()) return;
    const heading = document.querySelector("h1").textContent;
    const number = heading.split(".")[0];
    const paragraph = picked.sentence.closest("p");
    const time = paragraph?.querySelector(".time")?.textContent || "";
    const quoted = (s) => s.slice(0, 700).replace(/^/gm, "> ");
    const body = [
      `Page: ${location.origin}${location.pathname}#${picked.sentence.id}`,
      `Episode: ${heading}`,
      `Paragraph time: ${time}`,
      "", "**Selected text**", quoted(picked.text),
      "", "**In the sentence**", quoted(picked.sentence.textContent),
      "", "**Suggestion**", input.value.trim().slice(0, 2000),
    ].join("\n");
    const url = `${ISSUES}?${new URLSearchParams({ title: `Episode ${number}: suggestion at ${time}`, body })}`;
    window.open(url, "_blank", "noopener");
    close();
  });
})();
