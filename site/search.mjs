const skip = new Set("what many who when where why which how is are does do for of the a an after to in at its it can".split(" "));
function words(s) {
  return (s.toLowerCase().match(/[\p{L}\p{N}]+/gu) || [])
    .filter(w => !skip.has(w)).map(w => w.replace(/(ch|sh|ss|x)es$/, "$1").replace(/([^s])s$/, "$1"));
}

export function search(docs, question) {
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
