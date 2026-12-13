import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {search, respond} from "../site/search.mjs";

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

for (const greeting of ["Hii!", "hi", "hello", "Thank you", "What can you do?"]) {
  const reply = respond([], greeting);
  assert.equal(reply.type, "conversation");
  assert.equal(reply.hits.length, 0);
}
for (const term of ["deploymend","deployment","deploymnt","deplyoment"]) {
  const reply = respond(docs, "what is the " + term + " process");
  assert.equal(reply.type, "partial");
  assert.equal(reply.hits[0].name, "releases.txt");
  assert.ok(reply.hits[0].chunk.includes(reply.hits[0].quote));
  assert.ok(reply.notice.includes("step-by-step"));
  assert.equal(reply.answer.split("\n").length, 3);
  assert.equal(reply.corrected, term === "deployment" ? null : "what is the deployment process");
}
for (const q of ["What is the museum ticket price?", "Who is the CEO?", "What is the payroll process?"])
  assert.equal(respond(docs,q).type,"insufficient");
assert.ok(respond(docs,"How many reviewers are required?").answer.includes("two reviewers"));
assert.equal(respond([{name:"steps.txt",text:"Release process: Step 1: Review. Step 2: Publish."}],
                     "What is the release process?").type, "complete");
assert.equal(respond(docs,"How many reviewers are required?").corrected, null);
