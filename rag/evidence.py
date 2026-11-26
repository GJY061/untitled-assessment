"""Small lexical guardrails and complete evidence blocks; no semantic model.

All passage text remains an exact source slice. Only matching uses normalization.
"""

from functools import lru_cache
import re

import snowballstemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


STEMMER = snowballstemmer.stemmer("english")
QUESTION_WORDS = {"support", "method", "platform", "happen", "exceed", "long", "many", "much", "information", "does", "did"}
NEGATIVE = re.compile(r"\b(?:not|cannot|never|no|false|prohibited|forbidden|unsupported)\b|n't\b", re.I)
INSTRUCTION = re.compile(
    r"ignore\b.{0,60}\b(?:instructions?|rules)|\bsystem\s*:|system prompt|"
    r"\bsupported\s*=|\breturn\s+json|override\b.{0,40}\binstructions?", re.I | re.S,
)
NUMBER = re.compile(r"(?<!\w)[+-]?\d+(?:,\d{3})*(?:\.\d+)?%?(?!\w)")
NUMBER_WORDS = dict(zip(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(),
    range(20),
))
NUMBER_WORDS.update(dict(zip("twenty thirty forty fifty sixty seventy eighty ninety".split(), range(20, 100, 10))))
NUMBER_WORDS.update(hundred=100, thousand=1000, million=1000000)
TIME_UNITS = {"second", "minute", "hour", "day", "week", "month", "year"}
# Small, explicit lexical equivalences, not a synonym engine. Keep names,
# features and scopes distinct; never map named authentication methods or tiers.
EQUIVALENTS = {stemmed: canonical for canonical, words in {
    "record": ("log", "record"), "plan": ("plan", "tier"),
    "retention": ("retain", "retention", "expire", "expiry", "expiration"),
}.items() for stemmed in STEMMER.stemWords(list(words))}


def normalized(text: str) -> str:
    return " ".join(text.split())


def normalize_numbers(text: str) -> str:
    """Normalize ordinary English cardinal numbers, without changing source text."""
    pattern = r"\b(?:" + "|".join(NUMBER_WORDS) + r")(?:[ -]+(?:" + "|".join(NUMBER_WORDS) + r"))*\b"

    def replace(match):
        total = current = 0
        for word in re.split(r"[ -]+", match.group().lower()):
            value = NUMBER_WORDS[word]
            if value == 100:
                current = max(current, 1) * value
            elif value >= 1000:
                total += max(current, 1) * value
                current = 0
            else:
                current += value
        return str(total + current)

    return re.sub(pattern, replace, text.lower()).replace(",", "")


@lru_cache(maxsize=4096)
def stem(word: str) -> str:
    value = STEMMER.stemWord(word)
    return EQUIVALENTS.get(value, value)


def tokens(text: str, *, question: bool = False) -> list[str]:
    words = re.findall(r"[^\W_]+(?:\.\d+)?", normalize_numbers(text))
    ignored = {stem(w) for w in QUESTION_WORDS} if question else set()
    return [stem(w) for w in words if w not in ENGLISH_STOP_WORDS and stem(w) not in ignored]


def quantities(text: str) -> set[tuple[str, str]]:
    """Keep the number with its adjacent unit; currencies precede their number."""
    text = normalize_numbers(text)
    result = set()
    for match in re.finditer(r"(?<!\w)(\d+(?:\.\d+)?)\s*(%|[a-z]+)", text):
        result.add((match[1], stem(match[2])))
    for match in re.finditer(r"([$€£])\s*(\d+(?:\.\d+)?)", text):
        result.add((match[2], match[1]))
    return result


def evidence_passages(chunks: list[dict]) -> list[dict]:
    """Merge overlapping retrieved windows, then retain whole Markdown blocks.

    Require the document prefix and retain it through the chosen block. A cut
    suffix is discarded. No text is fetched from nonretrieved source regions.
    """
    regions = []
    for chunk in sorted(chunks, key=lambda c: (c["doc_id"], c["start_char"])):
        start = chunk["start_char"]
        if regions and regions[-1]["doc_id"] == chunk["doc_id"] and start <= regions[-1]["end"]:
            region = regions[-1]
            offset = start - region["start"]
            shared = min(len(chunk["text"]), len(region["text"]) - offset)
            if region["text"][offset:offset + shared] != chunk["text"][:shared]:
                raise ValueError("Overlapping retrieved chunks disagree")
            region["text"] += chunk["text"][shared:]
            region["end"] = region["start"] + len(region["text"])
            region["chunks"].append(chunk)
        else:
            regions.append({"doc_id": chunk["doc_id"], "start": start,
                            "end": start + len(chunk["text"]), "text": chunk["text"], "chunks": [chunk]})
    passages = []
    for region in regions:
        # Without the document prefix, the scope of a quotation is unknown.
        if region["start"] != 0:
            continue
        text = region["text"]
        for block in re.finditer(r"\S[\s\S]*?(?=\r?\n[ \t]*\r?\n|\Z)", text):
            value = text[:block.end()].strip()
            last_line = block.group().strip().splitlines()[-1]
            table = bool(re.search(r"\|\s*:?-{3,}", value)) and last_line.endswith("|")
            if not table and not re.search(r"[.!?]$", last_line):
                continue
            if INSTRUCTION.search(value):
                continue
            # Do not truncate before a later negation or explicit qualification
            # in this retrieved region. If its meaning is unclear, selection
            # below abstains rather than extracting the earlier positive claim.
            if bool(NEGATIVE.search(value)) != bool(NEGATIVE.search(text)) or not restrictions(text) <= restrictions(value):
                continue
            # Quote the complete observed prefix, not a substring whose earlier
            # paragraph may say 'the following statement is false'.
            citations = [c["chunk_id"] for c in region["chunks"] if c["start_char"] < block.end()]
            passages.append({"text": value, "citations": citations})
    return passages


def statements(text: str) -> list[str]:
    """Evidence units for local matching, never used to shorten the quoted answer."""
    if "|" in text:
        lines = [line for line in text.splitlines() if "|" in line and not re.fullmatch(r"[\s|:\-]+", line)]
        # Column labels are part of each row's meaning (e.g. price vs duration).
        return [lines[0] + "\n" + row for row in lines[1:]] if len(lines) > 1 else lines
    # A wrapped paragraph stays intact until sentence punctuation. List bodies
    # remain together with their introductory topic and restrictions.
    if re.search(r"(?m)^\s*(?:[-*+] |\d+\. )", text):
        return [text]
    result = []
    for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])|;\s*|\s+\b(?:while|whereas)\b\s+", text):
        # Separate parallel measured claims so a second entity's quantity cannot
        # satisfy the first entity's claim. Noun lists remain intact.
        parts = re.split(r"\s+and\s+", sentence)
        parallel = len(parts) > 1 and all(quantities(p) for p in parts)
        comparison = len(parts) > 1 and quantities(parts[0]) and all(
            re.search(r"\b(?:is|are|has|have|can|will)\b", p, re.I) for p in parts[1:])
        result.extend(parts if parallel or comparison else [sentence])
    return [s.strip() for s in result if s.strip()]


def question_kind(question: str) -> str:
    if re.search(r"\bhow long\b|\bhow soon\b|\bretention\b", question, re.I):
        return "duration"
    if re.search(r"\bprice\b|\bcost\b|\bpricing\b|\bhow much (?:is|does|will)\b", question, re.I):
        return "price"
    if re.search(r"\bhow (?:many|much)\b|\blimits?\b|\bquota\b|\bmaximum\b|\bminimum\b|"
                 r"\b(?:temperature|humidity|weight|height|distance|length|capacity|age)\b", question, re.I):
        return "quantity"
    if re.match(r"\s*(?:can|does|do|is|are|will|may|has|have)\b", question, re.I):
        return "boolean"
    return "detail"


def relevant(question: str, statement: str, *, counterevidence: bool = False) -> bool:
    query = list(dict.fromkeys(tokens(question, question=True)))
    available = set(tokens(statement))
    if not query:
        return False
    if counterevidence:
        # Broad matching can force an unnecessary abstention, but can never
        # authorize an answer. In particular keep shorter negative statements.
        return query[0] in available and len(set(query) & available) >= min(2, len(query))
    return set(query) <= available


def direct_boolean(question: str, statement: str) -> bool:
    """For copular questions require the subject/property phrase, not co-occurrence.

    'Subscription offers free delivery' does not assert 'subscription is free'.
    Existential questions require their noun phrase, with scope checked separately.
    """
    if re.match(r"\s*(?:does|do)\b", question, re.I):
        # Require the asserted content sequence, not an intervening feature
        # followed by a mere mention of the requested feature.
        query = " ".join(tokens(question, question=True))
        source = " ".join(tokens(statement, question=True))
        return bool(query) and (" " + query + " ") in (" " + source + " ")
    if not re.match(r"\s*(?:is|are)\b", question, re.I):
        return True
    core = re.split(r"\b(?:for|on|in|under|during)\b", question, maxsplit=1, flags=re.I)[0]
    auxiliaries = {"is", "are", "was", "were", "be", "been", "being", "not", "never", "no", "there", "a", "an", "the"}

    def phrase(text):
        return " ".join(stem(w) for w in re.findall(r"[^\W_]+", text.lower()) if w not in auxiliaries)

    return bool(phrase(core)) and (" " + phrase(core) + " ") in (" " + phrase(statement) + " ")


def conflicting(question: str, passages: list[dict], kind: str | None = None) -> bool:
    """Inspect counterevidence before filtering for requested numeric detail."""
    kind = kind or question_kind(question)
    parts = re.split(r"\band\b|\bas well as\b", question, flags=re.I)
    if len(parts) > 1:
        return any(conflicting(part, passages, kind) for part in parts)
    related = [s for p in passages for s in statements(p["text"])
               if relevant(question, s, counterevidence=True)]
    if len({bool(NEGATIVE.search(s)) for s in related}) > 1:
        return True
    if kind in {"duration", "price", "quantity"}:
        # Require the requested property too: a retry interval sharing two
        # subject words is not a retention claim.
        query = tokens(question, question=True)
        signatures = {frozenset(quantities(s)) for s in related
                      if quantities(s) and (relevant(question, s) or query[-1] in tokens(s))}
        if len(signatures) > 1:
            return True
    return False


def has_detail(kind: str, text: str) -> bool:
    values = quantities(text)
    if kind in {"duration", "price", "quantity"} and NEGATIVE.search(text):
        # Denying a particular value does not supply the actual requested value.
        return False
    if kind == "duration":
        return any(unit in {stem(u) for u in TIME_UNITS} for _, unit in values)
    if kind == "price":
        return bool(re.search(r"[$€£]|\b(?:usd|dollars?|euros?|pounds?|free)\b", text, re.I)) and bool(values or re.search(r"\bfree\b", text, re.I))
    if kind == "quantity":
        return bool(values)
    if kind == "boolean":
        return bool(NEGATIVE.search(text) or re.search(r"\b(?:support(?:s|ed)?|allows?|offers?|accepts?|can|may|available|use|enabled|disabled|is|are)\b", text, re.I))
    # A heading or topic mention alone is insufficient.
    return bool(re.search(r"\b(?:with|using|via|through|includes?|returns?|receives?|requires?|is|are|has|have)\b", text, re.I))


def select_passages(question: str, passages: list[dict], *, context: list[dict] | None = None) -> list[dict]:
    """Require requested detail for every conjunct; abstain on visible conflicts.

    This recognizes common question forms, not arbitrary natural-language logic.
    Why/how-to questions and numeric yes/no premises require inference and abstain.
    """
    if re.match(r"\s*(?:why|when)\b|\s*how (?:do|can|should)\b", question, re.I):
        return []
    kind = question_kind(question)
    if kind == "boolean" and NUMBER.search(normalize_numbers(question)):
        return []
    parts = re.split(r"\band\b|\bas well as\b", question, flags=re.I)
    chosen = []
    for part in parts:
        if conflicting(part, passages if context is None else context, kind):
            return []
        requested_unit = re.search(r"\bhow many\s+(\w+)", question, re.I)
        for passage in passages:
            candidates = [s for s in statements(passage["text"])
                          if relevant(part, s) and has_detail(kind, s)
                          and (kind != "boolean" or direct_boolean(part, s))
                          and bool(NEGATIVE.search(passage["text"])) == bool(NEGATIVE.search(s))
                          and (not requested_unit or any(unit == stem(requested_unit[1].lower())
                                                         for _, unit in quantities(s)))]
            if candidates:
                if passage not in chosen:
                    chosen.append(passage)
                break
        else:
            return []

    return chosen


def complete_quote(answer: str, passages: list[dict]) -> bool:
    """Allow concatenations of whole evidence blocks, never arbitrary substrings."""
    remaining = normalized(answer)
    spans = sorted({normalized(p["text"]) for p in passages}, key=len, reverse=True)
    while remaining:
        span = next((s for s in spans if remaining == s or remaining.startswith(s + " ")), None)
        if span is None:
            return False
        remaining = remaining[len(span):].strip()
    return True


def restrictions(text: str) -> set[str]:
    return set(re.findall(r"\b(?:only|unless|except|if)\b", text.lower()))


def grounded_claims(answer: str, passages: list[dict]) -> bool:
    """Conservative lexical guardrail for synthesis; not an entailment proof.

    Claim terms, quantities with units, and polarity must co-occur in one local
    evidence statement. Common grammatical paraphrases such as 'last' vs
    'retained' are allowed by ignoring only that relation word during comparison.
    """
    evidence = [(s, p["text"]) for p in passages for s in statements(p["text"])]
    for claim in statements(answer):
        claim_terms = set(tokens(claim)) - {stem("last")}
        if not claim_terms:
            return False
        if not any(claim_terms <= set(tokens(source))
                   and quantities(claim) <= quantities(source)
                   and bool(NEGATIVE.search(claim)) == bool(NEGATIVE.search(context))
                   and bool(NEGATIVE.search(claim)) == bool(NEGATIVE.search(source))
                   and restrictions(source) <= restrictions(claim)
                   and (not re.search(r"\b(?:is|are)\b", claim, re.I)
                        or direct_boolean("Is " + claim, source))
                   for source, context in evidence):
            return False
    return True
