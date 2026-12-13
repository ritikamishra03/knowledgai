const skip = new Set("what many who when where why which how is are does do for of the a an after to in at its it can".split(" "));
function words(s) {
  return (s.toLowerCase().match(/[\p{L}\p{N}]+/gu) || [])
    .filter(w => !skip.has(w)).map(w => w.replace(/^(.{4,}e)d$/, "$1").replace(/(ch|sh|ss|x)es$/, "$1").replace(/([^s])s$/, "$1"));
}

export function search(docs, question, topic = null) {
  const terms = [...new Set(words(question))];
  const rows = docs.flatMap(({name, text}) => (text.match(/[\s\S]{1,900}/gu) || [])
    .map(chunk => ({name, chunk, tokens: words(chunk), score: 0})));
  if (!terms.length || !rows.length) return [];
  const mean = rows.reduce((a,r) => a + r.tokens.length, 0) / rows.length || 1;
  for (const term of terms) {
    const df = rows.filter(r => r.tokens.includes(term)).length;
    const idf = Math.log(1 + (rows.length - df + .5) / (df + .5));
    for (const row of rows) {
      const tf = row.tokens.filter(w => w === term).length;
      row.score += idf * tf * 2.5 / (tf + 1.5 * (.25 + .75 * row.tokens.length / mean));
    }
  }
  if (topic) {
    return rows.map(row => procedureExcerpt(row,topic)).filter(Boolean)
      .sort((a,b) => Number(a.partial) - Number(b.partial) || b.score - a.score).slice(0,3);
  }
  for (const row of rows) {
    let best = 0;
    for (const sentence of row.chunk.split(/(?<=[.!?])\s+|\n+/)) {
      const tokens = new Set(words(sentence));
      const count = terms.filter(term => tokens.has(term)).length;
      if (count > best && count >= Math.min(terms.length, 2)) {
        best = count;
        row.quote = sentence.trim();
      }
    }
  }
  return rows.filter(r => r.quote).sort((a,b) => b.score - a.score).slice(0,3);
}

function conversation(question) {
  const message = question.toLowerCase().match(/[\p{L}\p{N}_]+/gu)?.join(" ") || "";
  if (/^(hi+|hello+|hey+|good (morning|afternoon|evening))( there)?$/.test(message))
    return "Hello! What would you like to know about your documents?";
  if (/^(thanks|thank you|thx)( so much| a lot)?$/.test(message))
    return "You're welcome! Feel free to ask another question.";
  if (["help", "who are you", "what can you do", "how can you help", "what do you do"].includes(message))
    return "I'm KnowledgAI. I search your TXT files and the example library, quote matching passages and show where they came from. Try asking about the deployment process.";
}

function oneEdit(a, b) {
  if (a.replace(/s+$/, "") === b.replace(/s+$/, "") ||
      (a.slice(0,-1) === b.slice(0,-1) && /e[ds]$/.test(a) && /e[ds]$/.test(b))) return false;
  if (a.length > b.length) [a,b] = [b,a];
  if (b.length - a.length > 1) return false;
  let i = 0;
  while (i < a.length && a[i] === b[i]) i++;
  if (a.length !== b.length) return a.slice(i) === b.slice(i+1);
  return a.slice(i+1) === b.slice(i+1) ||
    (a[i] === b[i+1] && a[i+1] === b[i] && a.slice(i+2) === b.slice(i+2));
}

function correct(docs, question) {
  const vocab = new Set(docs.flatMap(d => d.text.toLowerCase().match(/\b[a-z]{5,}\b/g) || []));
  return question.replace(/\b[a-zA-Z]{6,}\b/g, raw => {
    const word = raw.toLowerCase();
    if (vocab.has(word) || ["process","procedure","overview","explain","summarize"].includes(word)) return raw;
    let match;
    for (const v of vocab) {
      if (!oneEdit(word, v)) continue;
      if (match) return raw;
      match = v;
    }
    return match || raw;
  });
}

function procedureTopic(question) {
  if (!/\b(process|procedure|steps|workflow)\b/i.test(question) ||
      /\b(who|when|where|how many|how much|how long)\b/i.test(question)) return null;
  const generic = new Set("process procedure step workflow please explain describe outline show our through walk involved full complete me you tell about".split(" "));
  return words(question).filter(w => !generic.has(w));
}

function procedureExcerpt(row, topic) {
  for (const paragraph of row.chunk.split(/\n\s*\n/)) {
    const tokens = new Set(words(paragraph));
    if (!topic.length || !topic.every(t => tokens.has(t))) continue;
    const sequence = /\b(?:step\s*1|first)\b.*\b(?:step\s*2|then|next|finally)\b/is.test(paragraph) ||
      /(?:^|\n)\s*1[.)] .+\n\s*2[.)] /s.test(paragraph);
    if (sequence) return {...row,quote:paragraph.trim(),partial:false};
    const sentences = paragraph.split(/(?<=[.!?])\s+|\n+/).map(s => s.trim()).filter(Boolean);
    const match = sentences.find(s => words(s).some(w => topic.includes(w)));
    if (match) {
      const short = sentences.length <= 3 && paragraph.length <= 400;
      return {...row,quote:short ? paragraph.trim() : match, bullets:short ? sentences : [match],partial:true};
    }
  }
}

export function respond(docs, question) {
  const greeting = conversation(question);
  if (greeting) return {type:"conversation", answer:greeting, hits:[]};
  const query = correct(docs, question);
  const topic = procedureTopic(query);
  const hits = search(docs, query, topic);
  const top = hits[0];
  const corrected = query !== question ? query : null;
  if (!top) return {type:"insufficient", answer:"No matching evidence. Try a different question.",hits,corrected};
  if (top.partial) return {type:"partial", answer:top.bullets.map(s => "• " + s).join("\n"),
    notice:"I found related details, but no step-by-step procedure in the matching passages.",hits,corrected};
  return {type:"complete",answer:top.quote,hits,corrected};
}
