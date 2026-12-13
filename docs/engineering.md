# Engineering walkthrough

## Demo in 90 seconds

1. Start the Python app using the [quick start](../README.md#quick-start). Choose **Load sample library** on an empty library.
2. Ask “When does Orion launch?” then “What is its budget?” Open the citation to see why the budget belongs to Orion. Inspect **Retrieval details** to see how the previous question affects the second search.
3. Ask “What is the museum ticket price?” The source contains opening hours. The app should decline a question about price.
4. Start a new conversation, then try “Which month is the liftoff of Vega?” Compare local hashed retrieval and MiniLM. The correct document can be retrieved even when the answer selector fails.
5. Use **Manage documents** to remove an example. The backend deletes the active vectors and the saved turns citing that file.

## Using KnowledgAI from Rails

Copy [the client](../integrations/rails/knowledg_ai_client.rb) to `app/services/knowledg_ai_client.rb`. It uses the Ruby standard library. Set `KNOWLEDGAI_URL` to the API origin and configure `LIBRARY_TOKEN` on both sides when using the shared token.

```ruby
client = KnowledgAiClient.new
turn = client.ask("What prevents duplicate charges?", session_id: conversation.uuid)
turn.fetch("answer")
turn.fetch("citations").map { |source| source.slice("filename", "page", "quote") }
```

The Rails app owns the conversation record and decides who can read it. Use a persistent UUID for each conversation. The Python library is shared, so this example assumes one trusted workspace.

For a real request across the language boundary, run `ruby integrations/rails/smoke.rb` against an isolated local API with the default extractive provider. It uploads a synthetic file and checks both an initial answer and a follow-up. CI runs this against Docker Compose.

## What can fail?

| Decision | Why it helps | Cost or failure mode |
| --- | --- | --- |
| Page-local chunks | Preserve exact PDF page citations | Information across page boundaries may be split |
| SQLite as source of truth | Chroma can be rebuilt after a crash | Writes across stores are not one transaction. Startup reconciles missing and stale IDs for the selected encoder |
| Weighted sentence and passage overlap | Prefer uncommon terms and adjacent attributes | Keyword coverage can miss paraphrases |
| Quote verification | Reject invented source IDs and quotes | An accurate quote can still support a misleading conclusion |
| One-turn query expansion | Bounded cost and predictable behavior | Ambiguous pronouns and long conversation chains can fail |
| Single API worker | Serializes SQLite and Chroma writes with an in-process lock | Model inference and indexing can block concurrent work |
| No automatic retries for chat writes | Avoid duplicate turns and extra inference charges | A timeout can leave the client unsure whether a turn was saved |

## Evaluation lesson

The development cases distinguish retrieving a document from answering its question. In an early run “Who manages Redis?” matched “Redis stores the shopping cart.” The sentence had cosine similarity 0.66 and passed the original 0.50 threshold. Raising the fallback cutoff to 0.70 rejected it and retained the Vega paraphrase at 0.75. Different domains and encoders need separate calibration. The next evaluation should use unseen questions, long documents and multiple relevant passages per query.

## Before multi-user deployment

Partition stored documents, vectors and sessions by authenticated workspace. Check ownership on every read and deletion. Bound requests at ingress, isolate parsers, and add per-user usage budgets. Move large indexing jobs to a queue with idempotent work records. Track provider errors, retrieval misses and tail latency independently.
