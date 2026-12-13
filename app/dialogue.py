"""Deterministic replies and passage selection for broad document questions."""
import re

from app.retrieval import terms

PARTIAL = "I found related details, but no step-by-step procedure in the matching passages."


def conversation(question):
    message = " ".join(re.findall(r"\w+", question.casefold()))
    if re.fullmatch(r"(hi+|hello+|hey+|good (morning|afternoon|evening))( there)?", message):
        return "Hello! What would you like to know about your documents?"
    if re.fullmatch(r"(thanks|thank you|thx)( so much| a lot)?", message):
        return "You're welcome! Feel free to ask another question."
    if message in {"help", "who are you", "what can you do", "how can you help", "what do you do"}:
        return ("I'm KnowledgAI. I search your PDF, DOCX and TXT files, answer questions "
                "with citations and flag missing information. You can also ask follow-up questions.")
    return None


def one_edit(a, b):
    # Avoid "correcting" ordinary verb forms such as stored / stores.
    if a.rstrip("s") == b.rstrip("s") or (a[:-1] == b[:-1] and {a[-2:], b[-2:]} == {"ed", "es"}):
        return False
    if len(a) > len(b):
        a, b = b, a
    if len(b) - len(a) > 1:
        return False
    i = next((i for i, char in enumerate(a) if char != b[i]), len(a))
    if len(a) != len(b):
        return a[i:] == b[i+1:]
    return a[i+1:] == b[i+1:] or (
        i + 1 < len(a) and a[i:i+2] == b[i:i+2][::-1] and a[i+2:] == b[i+2:])


def correct(question, rows):
    """Only change long words with exactly one nearby spelling in this library."""
    vocab = {w for row in rows for w in re.findall(r"\b[a-z]{5,}\b", row["text"].lower())}

    def replace(match):
        word = match.group().lower()
        if word in vocab or word in {"process", "procedure", "overview", "explain", "summarize"}:
            return match.group()
        candidates = (v for v in vocab if one_edit(word, v))
        first = next(candidates, None)
        return first if first and not next(candidates, None) else match.group()

    return re.sub(r"\b[a-zA-Z]{6,}\b", replace, question)


def procedure_topic(question):
    """Return None for a specific fact request, or the topic of a procedure request."""
    if not re.search(r"\b(process|procedure|steps|workflow)\b", question, re.I):
        return None
    if re.search(r"\b(who|when|where|how many|how much|how long)\b", question, re.I):
        return None
    return set(terms(question)) - {
        "process", "procedure", "step", "workflow", "please", "explain", "describe",
        "outline", "show", "our", "through", "walk", "involved", "full", "complete",
    }


def procedure_claims(topic, rows):
    """Prefer an explicit sequence. Otherwise quote a short, topic-matched paragraph."""
    partial = []
    for index, row in enumerate(rows, 1):
        for paragraph in re.split(r"\n\s*\n", row["text"]):
            if not topic or not topic.issubset(terms(paragraph)):
                continue
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", paragraph) if s.strip()]
            sequence = re.search(r"\b(?:step\s*1|first)\b.*\b(?:step\s*2|then|next|finally)\b",
                                 paragraph, re.I | re.S)
            sequence = sequence or re.search(r"(?:^|\n)\s*1[.)] .+\n\s*2[.)] ", paragraph, re.S)
            if sequence:
                return [dict(source=index, answer=paragraph.strip(), quote=paragraph.strip())], False
            if not partial:
                for sentence in sentences:
                    if not topic.intersection(terms(sentence)):
                        continue
                    excerpt = sentences if len(sentences) <= 3 and len(paragraph) <= 400 else [sentence]
                    partial = [dict(source=index, answer=s, quote=s) for s in excerpt]
                    break
    return partial, bool(partial)
