// Home page search box. The page is readable before any of this loads.
(() => {
  const input = document.getElementById("search");
  const status = document.getElementById("status");
  const list = document.getElementById("results");
  const episodes = document.querySelector("ol.episodes");
  let worker, latest = 0, timer;

  const clock = (s) => `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
  const element = (tag, text, className) => {
    const node = document.createElement(tag);
    node.textContent = text;
    if (className) node.className = className;
    return node;
  };

  function unavailable(reason) {
    console.error("Search unavailable:", reason);
    input.disabled = true;
    input.value = "";
    input.placeholder = "Search unavailable";
    status.textContent = "";
    list.replaceChildren();
    episodes.hidden = false;
  }

  function show(results) {
    status.textContent = results.length ? "" : "No results";
    list.replaceChildren(...results.map(({ number, title, page, sentences, best }) => {
      const [anchor, seconds] = sentences[best];
      const link = document.createElement("a");
      link.href = `${page}#${anchor}`;
      const text = document.createElement("div");
      sentences.forEach((s, i) => text.append(i === best ? element("mark", s[2]) : s[2], " "));
      link.append(element("strong", `${number}. ${title}`), element("div", clock(seconds), "meta"), text);
      const item = document.createElement("li");
      item.append(link);
      return item;
    }));
  }

  function ask() {
    const text = input.value.trim();
    latest += 1;
    episodes.hidden = Boolean(text);
    history.replaceState(null, "", text ? `?q=${encodeURIComponent(text)}` : location.pathname);
    if (!text) {
      status.textContent = "";
      list.replaceChildren();
      return;
    }
    status.textContent = "Searching...";
    worker.postMessage({ id: latest, text });
  }

  function start() {
    try {
      worker = new Worker("search-worker.js", { type: "module" });
    } catch (error) {
      return unavailable(error);
    }
    worker.onerror = (event) => unavailable(event.message);
    worker.onmessage = ({ data }) => {
      if (data.type === "error") unavailable(data.message);
      else if (data.type === "ready") {
        input.disabled = false;
        input.placeholder = "Search the episodes";
        const saved = new URLSearchParams(location.search).get("q");  // coming back from a result
        if (saved) {
          input.value = saved;
          ask();
        }
      } else if (data.id === latest) {
        if (data.type === "results") show(data.results);
        else status.textContent = "Something went wrong. Try again.";
      }
    };
    input.addEventListener("input", () => {
      clearTimeout(timer);
      timer = setTimeout(ask, 300);
    });
  }

  if (document.readyState === "complete") start();
  else addEventListener("load", start);
})();
