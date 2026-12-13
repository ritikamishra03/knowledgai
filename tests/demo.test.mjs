import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {search} from "../site/search.mjs";

const docs = JSON.parse(readFileSync("site/examples.json","utf8"));
for (const [query,expected] of [
  ["What prevents duplicate charges?", "idempotency key"],
  ["Where are release notes?", "changelog"],
  ["When does Orion launch?", "June"],
  ["When does the museum open?", "ten"],
]) {
  const hit = search(docs,query)[0];
  assert.ok(hit.quote.includes(expected));
  assert.ok(hit.chunk.includes(hit.quote));
}
assert.deepEqual(search(docs,"What is the capital of France?"),[]);
assert.deepEqual(search([],"Who?"),[]);
