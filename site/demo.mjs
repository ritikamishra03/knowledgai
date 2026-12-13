import {respond} from "./search.mjs";

const el = id => document.getElementById(id);
const node = (tag, text) => {
  const element = document.createElement(tag);
  element.textContent = text;
  return element;
};
let library = [], examples = [];

function ask() {
  const start = performance.now();
  const {hits,type,answer,corrected,notice} = respond(library, el("q").value);
  el("correction").textContent = corrected ? "Interpreted as “" + corrected + "”" : "";
  el("notice").textContent = notice || "";
  el("explanation").hidden = type === "conversation";
  el("speed").textContent = type === "conversation" ? "" : (performance.now() - start).toFixed(1) + " ms · BM25";
  el("ranked").replaceChildren(...hits.map(h => node("li", h.name + " · " + h.score.toFixed(2))));
  const top = hits[0];
  el("source").hidden = !top;
  el("passage").replaceChildren();
  el("answer").textContent = answer;
  el("answer").classList.toggle("partial", type === "partial");
  if (!top) return;
  el("filename").textContent = top.name;
  el("score").textContent = "BM25 " + top.score.toFixed(2);
  const index = top.chunk.indexOf(top.quote);
  el("passage").append(top.chunk.slice(0,index), node("mark",top.quote), top.chunk.slice(index + top.quote.length));
}

function refresh() {
  el("count").textContent = library.length + " files";
  el("list").replaceChildren(...library.map(doc => {
    const line = document.createElement("div");
    line.className = "row";
    const remove = node("button", "×");
    remove.setAttribute("aria-label","Remove " + doc.name);
    remove.onclick = () => {library = library.filter(d => d !== doc); refresh();};
    line.append(node("span",doc.name), remove);
    return line;
  }));
  ask();
}

el("ask").onsubmit = event => {event.preventDefault(); ask();};
el("examples").onclick = e => {
  if (e.target.tagName === "BUTTON") {el("q").value = e.target.textContent; ask();}
};
el("files").onchange = async event => {
  const files = [...event.target.files];
  event.target.value = "";
  if (files.length + library.length > 20 || files.some(f => !/\.txt$/i.test(f.name) || f.size > 102400)) {
    el("status").textContent = "Use TXT files up to 100 KB each, 20 files total.";
    return;
  }
  el("status").textContent = "";
  for (const file of files) library.unshift({name:file.name, text:await file.text()});
  refresh();
};
el("reset").onclick = () => {library = [...examples]; el("status").textContent = ""; refresh();};
try {
  const res = await fetch("./examples.json");
  examples = await res.json();
  library = [...library, ...examples];
  el("submit").disabled = false;
  refresh();
} catch {
  el("submit").disabled = false;
  el("answer").textContent = "Examples unavailable. Add a TXT file to try search.";
}
