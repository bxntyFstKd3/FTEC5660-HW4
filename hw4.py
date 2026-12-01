"""FTEC5660 Homework 4: the retrieval half of a RAG assistant over company reports.

Fill in the five functions marked ### YOUR CODE HERE. You may add imports, constants and helper
functions above them, but do not change the provided code below them (the models, the generator,
the loaders, the runner and the scoring).

    python3 hw4.py --data-folder public_test
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import threading
import time
import traceback
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_deepseek import ChatDeepSeek

load_dotenv()


# =============================================================================
# Your code: add imports, constants and helper functions here.
# =============================================================================


from collections import defaultdict

from bs4 import BeautifulSoup, NavigableString, Tag
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi


# B0 -> tables -> structural chunks -> metadata -> comparison -> abstention
# -> lexical reranking. The grader uses the default, V6.
HW_VARIANTS = {"B0": 0, **{f"V{i}": i for i in range(1, 7)}}
HW_VARIANT = os.environ.get("HW4_VARIANT", "V6").upper()
if HW_VARIANT not in HW_VARIANTS:
    raise ValueError(f"Unknown HW4_VARIANT: {HW_VARIANT}")

_LEVEL = HW_VARIANTS[HW_VARIANT]
_COMPANIES = {}
_BROKERS = set()
_SPLITTER = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)

_STOP = set("""what which who how much many was were is are did does do had has have
the a an of for from to at in on and or its their by with as than more higher
company companies fiscal year fy end ended december usd million millions billion
percent report reported hold held generate generated earn earned spend spent
value large size amount total approximately about financial statement statements
fourth quarter q4 full earnings conference call management guide guided forecast
research review result results share shares give set investment city firm announce
""".split())

_ALIASES = {
    "cfo": "chief financial officer",
    "ceo": "chief executive officer",
    "headcount": "employees",
    "staff": "employees",
    "personnel": "employees",
    "buyback": "share repurchase",
    "buybacks": "share repurchase",
    "audited": "auditor",
    "auditing": "auditor",
    "audit": "auditor",
    "headquartered": "headquarters",
    "headquarter": "headquarters",
    "inventories": "inventory",
    "receivables": "receivable",
    "borrowing": "borrowings",
    "repaid": "repayment",
}


def _text(node):
    return re.sub(r"\s+", " ", node.get_text(" ", strip=True)).strip()


def _years(text):
    return {
        int(x)
        for x in re.findall(r"(?<!\d)((?:19|20)\d{2})(?!\d)", text)
    }


def _terms(text):
    words = re.findall(
        r"[a-z]+",
        unicodedata.normalize("NFKC", text).lower(),
    )
    result = []
    for word in words:
        for token in _ALIASES.get(word, word).split():
            if token not in _STOP and len(token) > 1:
                if token.endswith("ies"):
                    token = token[:-3] + "y"
                elif token.endswith("s") and not token.endswith("ss"):
                    token = token[:-1]
                result.append(token)
    return set(result)


def _focus(question, parsed):
    text = question
    for name in [*parsed["companies"], *_BROKERS]:
        text = re.sub(re.escape(name), " ", text, flags=re.I)
    text = re.sub(r"\b(?:FY)?\d{4}[AE]?\b", " ", text, flags=re.I)
    return _terms(text)


def _metadata(file_name, soup):
    heading = soup.find("h1")
    if heading is None:
        raise ValueError(f"Missing company heading: {file_name}")

    company = re.sub(
        r"\s*\([^)]*\)\s*$", "", _text(heading)
    ).strip()

    opening = " ".join(
        _text(t)
        for t in soup.find_all(["title", "h1", "h2", "p"], limit=12)
    )
    patterns = [
        ("annual_report", r"Annual\s+Report\s+(\d{4})"),
        ("earnings_call", r"Full\s+Year\s+(\d{4})\s+Earnings"),
        ("research_report", r"FY\s*(\d{4})\s+results\s+review"),
    ]
    for kind, pattern in patterns:
        match = re.search(pattern, opening, re.I)
        if match:
            year = int(match.group(1))
            break
    else:
        raise ValueError(
            f"Cannot identify document type/year: {file_name}"
        )

    # The official runner scores parse_query BEFORE build_index.
    _COMPANIES[company_key(company)] = company

    broker = soup.select_one(".broker")
    if broker:
        _BROKERS.add(
            re.split(r"\s*[|—]\s*", _text(broker))[0]
        )

    # Read actual table-column years rather than assuming query year
    # must equal the report's fiscal year.
    covered = {year}
    for header in soup.select("thead th"):
        covered.update(_years(_text(header)))
    if kind == "earnings_call":
        covered.update(_years(_text(soup.body or soup)))

    return {
        "source": file_name,
        "company": company,
        "fiscal_year": year,
        "doc_type": kind,
        "data_years": sorted(covered),
    }


def _blocks(node):
    """Yield leaf blocks in reading order without parent/child duplication."""
    for child in node.children:
        if isinstance(child, NavigableString):
            text = re.sub(r"\s+", " ", str(child)).strip()
            if text:
                yield "text", text
        elif isinstance(child, Tag):
            if child.name in {"script", "style", "nav", "head"}:
                continue
            if child.name == "table":
                yield "table", child
            elif child.name in {"h1", "h2", "h3", "h4", "h5", "h6"}:
                yield "heading", _text(child)
            elif (
                child.name in {"p", "li"}
                and not child.find(["p", "li", "table"])
            ):
                yield "text", _text(child)
            else:
                yield from _blocks(child)


def _table_grid(table):
    grid, occupied, header_rows = [], {}, set()
    rows = [
        r for r in table.find_all("tr")
        if r.find_parent("table") is table
    ]

    for r, tr in enumerate(rows):
        cells = tr.find_all(["th", "td"], recursive=False)
        if tr.find_parent("thead") or (
            r == 0
            and cells
            and all(c.name == "th" for c in cells)
            and not any(c.get("scope") == "row" for c in cells)
        ):
            header_rows.add(r)

        col = 0
        for cell in cells:
            while (r, col) in occupied:
                col += 1
            rs = max(1, int(cell.get("rowspan", 1)))
            cs = max(1, int(cell.get("colspan", 1)))
            for dr in range(rs):
                for dc in range(cs):
                    occupied[r + dr, col + dc] = _text(cell)
            col += cs

        width = max(
            (c for rr, c in occupied if rr == r),
            default=-1,
        ) + 1
        grid.append([
            occupied.get((r, c), "") for c in range(width)
        ])

    width = max(map(len, grid), default=0)
    headers = [
        " / ".join(dict.fromkeys(
            grid[r][c]
            for r in sorted(header_rows)
            if c < len(grid[r]) and grid[r][c]
        ))
        for c in range(width)
    ]
    return grid, headers, header_rows


def _eligible(chunk, parsed, question):
    meta = chunk.metadata
    year = parsed["fiscal_year"]

    if meta["doc_type"] != parsed["doc_type"]:
        return False
    if year is None:
        return True

    # Personnel/auditor questions concern a specific reporting date.
    if re.search(r"chief|\bCFO\b|\bCEO\b|audit", question, re.I):
        return meta["fiscal_year"] == year

    return year in meta.get(
        "data_years", [meta["fiscal_year"]]
    )


def table_to_text(table_html: str) -> str:
    """Keep each cell with its original row label and column header."""
    table = BeautifulSoup(table_html, "html.parser").find("table")
    if table is None:
        return ""

    grid, headers, header_rows = _table_grid(table)
    caption = table.find("caption")
    lines = [_text(caption)] if caption else []

    for r, row in enumerate(grid):
        if r in header_rows or not row:
            continue

        # A colspan section heading, not an ordinary data row.
        if len(set(row)) == 1:
            lines.append(row[0])
            continue

        label = row[0]
        line = label
        for c, value in enumerate(row[1:], 1):
            item = f"{headers[c]}: {value}" if headers[c] else value
            if len(line + " | " + item) > 400 and line != label:
                lines.append(line)
                line = label
            line += " | " + item
        lines.append(line)

    return "\n".join(lines)


def chunk_document(file_name: str, html: str) -> list[Document]:
    soup = BeautifulSoup(html, "html.parser")
    meta = _metadata(file_name, soup)

    # B0: plain get_text; V1: only change the table representation.
    if _LEVEL < 2:
        if _LEVEL == 1:
            for table in soup.find_all("table"):
                table.replace_with(
                    NavigableString(table_to_text(str(table)))
                )
        return [
            Document(page_content=t, metadata=dict(meta))
            for t in _SPLITTER.split_text(
                soup.get_text("\n", strip=True)
            )
        ]

    chunks, pending, section = [], [], ""

    def emit(text, kind):
        if text.strip():
            chunks.append(Document(
                page_content=text.strip(),
                metadata={
                    **meta,
                    "kind": kind,
                    "section": section,
                },
            ))

    def flush():
        if pending:
            emit("\n".join(pending), "text")
            pending.clear()

    for kind, value in _blocks(soup.body or soup):
        if kind == "heading":
            flush()
            section = value
            pending.extend(_SPLITTER.split_text(value))

        elif kind == "table":
            flush()
            lines = table_to_text(str(value)).splitlines()
            caption_tag = value.find("caption")
            caption = _text(caption_tag) if caption_tag else ""

            if caption and lines and lines[0] == caption:
                lines = lines[1:]

            # Reserve caption space; split rather than discard overflow.
            if len(caption) > 400:
                for part in _SPLITTER.split_text(caption):
                    emit(part, "table")
                caption = ""

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000 - len(caption) - 1,
                chunk_overlap=0,
            )
            buffer = caption
            for line in lines:
                for part in splitter.split_text(line):
                    if len(buffer) + len(part) + 1 > 1000:
                        emit(buffer, "table")
                        buffer = caption
                    buffer = (buffer + "\n" + part).strip()
            emit(buffer, "table")

        else:
            for part in _SPLITTER.split_text(value):
                if (
                    sum(map(len, pending))
                    + len(pending)
                    + len(part)
                    > 1000
                ):
                    flush()
                pending.append(part)

    flush()
    return chunks


def parse_query(question: str) -> dict:
    q = question.replace("’", "'").replace("‘", "'")
    year = re.search(
        r"\b(?:FY\s*)?((?:19|20)\d{2})(?:[AE])?\b",
        q,
        re.I,
    )

    if re.search(
        r"\b(?:earnings(?: conference)? call|conference call)\b",
        q,
        re.I,
    ):
        kind = "earnings_call"
    elif re.search(
        r"\b(?:ratings?|target price|forecasts?|estimates?|"
        r"results review|broker)\b",
        q,
        re.I,
    ):
        kind = "research_report"
    else:
        kind = "annual_report"

    names = []
    if re.search(r"which company", q, re.I) and ":" in q:
        names = re.split(
            r"\s+(?:or|versus|vs\.?|and)\s+",
            q.split(":", 1)[1].strip().rstrip("?"),
            flags=re.I,
        )

    proper = r"[A-Z][\w&.-]*(?:\s+(?:[A-Z][\w&.-]*|of|and|the))*"

    if not names:
        names = re.findall(rf"({proper})'(?:s\b)?", q)

    if not names:
        for pattern in [
            rf"\bdid\s+({proper})\s+"
            rf"(?:hold|report|generate|earn|spend|announce)\b",
            rf"\bis\s+({proper})\s+headquartered\b",
            rf"\baudited\s+({proper})'?(?:s)?\s+financial\b",
            rf"\bfor\s+({proper})(?=,|\?|\s+in\b)",
            rf"\bgive\s+({proper})\s+in\b",
        ]:
            match = re.search(pattern, q)
            if match:
                names = [match.group(1)]
                break

    if not names:
        # Complete capitalised spans prevent prefix matching
        # an unknown company to a shorter known company.
        spans = [
            re.sub(
                r"^(?:What|Which|Who|How|Does|Did|Is|For|The)\s+",
                "",
                m.group(0),
            )
            for m in re.finditer(proper, q)
        ]
        excluded = {company_key(b) for b in _BROKERS}
        names = [
            _COMPANIES.get(company_key(s), s)
            for s in spans
            if (len(s.split()) >= 2 or company_key(s) in _COMPANIES)
            and company_key(s) not in excluded
            and not re.search(
                r"Chief|Officer|December|USD|Fiscal Year", s
            )
        ]

    names = list(dict.fromkeys(
        n.strip(" ?.,") for n in names if n.strip(" ?.,")
    ))

    return {
        "companies": names,
        "fiscal_year": int(year.group(1)) if year else None,
        "doc_type": kind,
    }


def build_index(chunks: list[Document]) -> Any:
    groups = defaultdict(list)
    for i, c in enumerate(chunks):
        groups[company_key(c.metadata["company"])].append(i)

    return {
        "chunks": chunks,
        "groups": dict(groups),
        "bm25": BM25Okapi([
            c.page_content.lower().split() or [""]
            for c in chunks
        ]) if chunks else None,
        "terms": [_terms(c.page_content) for c in chunks],
    }


def retrieve(index: Any, question: str) -> list[Document]:
    chunks = index["chunks"]
    if not chunks:
        return []

    scores = index["bm25"].get_scores(question.lower().split())

    # B0/V1/V2 retrieval: global BM25, no query parsing or abstention.
    if _LEVEL < 3:
        return [
            chunks[i]
            for i in sorted(
                range(len(chunks)),
                key=lambda i: (-scores[i], i),
            )[:5]
        ]

    parsed = parse_query(question)
    keys = list(dict.fromkeys(
        company_key(n) for n in parsed["companies"]
    ))

    if (
        _LEVEL >= 5
        and keys
        and any(k not in index["groups"] for k in keys)
    ):
        return []

    pools = [
        [
            i for i in index["groups"].get(k, [])
            if _eligible(chunks[i], parsed, question)
        ]
        for k in keys
    ]

    # Parsing uncertainty is not proof of an absent company.
    if not pools:
        pools = [[
            i for i, c in enumerate(chunks)
            if _eligible(c, parsed, question)
        ]]

    focus = _focus(question, parsed)

    def coverage(i):
        return (
            len(focus & index["terms"][i])
            / max(1, len(focus))
        )

    def rank(i):
        if _LEVEL < 6:
            return float(scores[i])

        c = chunks[i]
        matched = coverage(i)
        table_bonus = (
            3.0
            if c.metadata.get("kind") == "table" and matched >= 0.6
            else 0.0
        )
        year_bonus = (
            1.0
            if c.metadata["fiscal_year"] == parsed["fiscal_year"]
            else 0.0
        )
        return (
            float(scores[i])
            + 12.0 * matched
            + table_bonus
            + year_bonus
        )

    pools = [
        sorted(ids, key=lambda i: (-rank(i), i))
        for ids in pools
    ]

    if _LEVEL >= 5:
        for ids in pools:
            if not ids:
                return []
            available = set().union(*(
                index["terms"][i] for i in ids
            ))
            # Inspect actual query-term coverage across all eligible
            # candidates; do not blacklist specific missing metrics.
            if (
                focus
                and len(focus & available) / len(focus) < 0.8
            ):
                return []

    if _LEVEL < 4:
        selected = sorted(
            set(i for ids in pools for i in ids),
            key=lambda i: (-rank(i), i),
        )[:5]
    else:
        # Reserve one result per requested company before filling
        # the remaining slots by relevance.
        selected = [ids[0] for ids in pools if ids]
        rest = sorted(
            set(i for ids in pools for i in ids) - set(selected),
            key=lambda i: (-rank(i), i),
        )
        selected = (selected + rest)[:5]

    if _LEVEL >= 5 and focus:
        for ids in pools:
            chosen = set(ids) & set(selected)
            if (
                not chosen
                or max(coverage(i) for i in chosen) < 0.5
            ):
                return []

    # Return the original Document instances, without rewriting content.
    return [
        chunks[i]
        for i in sorted(
            set(selected),
            key=lambda i: (-rank(i), i),
        )
    ]


# =============================================================================
# Provided code below. Do not change it.
# =============================================================================

LLM_MODEL = "deepseek-v4-flash"
DOC_TYPES = ("annual_report", "earnings_call", "research_report")

MAX_CHUNK_CHARS = 1500  # characters per chunk
MAX_RETRIEVED = 5       # chunks per question
TIME_LIMIT_SECONDS = 30 * 60

# USD per 1M tokens, only for the cost estimate that the runner prints.
PRICE_LLM_INPUT, PRICE_LLM_OUTPUT = 0.15, 0.60

# Points (Section 2 of the handout).
POINTS = {"1.1": 8, "1.2": 7, "2.1": 5, "2.2": 10, "2.3": 15, "3": 10, "4": 20}
RECALL_ZERO, RECALL_FULL = 0.50, 0.90  # Task 2.3: 0 points at or below RECALL_ZERO, full points from RECALL_FULL
MAX_LINE_CHARS = 400                   # Task 1.1
MIN_PROBES_FOUND = 0.9                 # Task 1.2


class UsageTracker(BaseCallbackHandler):
    """Counts LLM tokens, for the cost estimate. There is no budget."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.llm_calls = self.llm_input_tokens = self.llm_output_tokens = 0

    def on_llm_end(self, response, **kwargs) -> None:
        tokens_in = tokens_out = 0
        for generations in response.generations:
            for generation in generations:
                usage = getattr(getattr(generation, "message", None), "usage_metadata", None) or {}
                tokens_in += usage.get("input_tokens", 0)
                tokens_out += usage.get("output_tokens", 0)
        with self._lock:
            self.llm_calls += 1
            self.llm_input_tokens += tokens_in
            self.llm_output_tokens += tokens_out

    def cost(self) -> float:
        return (self.llm_input_tokens * PRICE_LLM_INPUT + self.llm_output_tokens * PRICE_LLM_OUTPUT) / 1e6

    def summary(self) -> dict:
        return {"llm_calls": self.llm_calls, "llm_input_tokens": self.llm_input_tokens,
                "llm_output_tokens": self.llm_output_tokens, "cost_usd": round(self.cost(), 4)}


USAGE = UsageTracker()            # your calls
GENERATOR_USAGE = UsageTracker()  # the generator's calls


def _chat(usage: UsageTracker, temperature: float, thinking: bool, max_tokens: int | None) -> ChatDeepSeek:
    return ChatDeepSeek(
        model=LLM_MODEL,
        api_key=os.environ["DEEPSEEK_API_KEY"],
        temperature=temperature,
        max_tokens=max_tokens,
        max_retries=3,
        # Thinking mode ignores `temperature` and its tokens count as output.
        extra_body={"thinking": {"type": "enabled" if thinking else "disabled"}},
        callbacks=[usage],
    )


def make_llm(temperature: float = 0.0, thinking: bool = False, max_tokens: int | None = None) -> ChatDeepSeek:
    """deepseek-v4-flash. Use it for every LLM call you make (only in parse_query, build_index and retrieve)."""
    return _chat(USAGE, temperature, thinking, max_tokens)


# ----------------------------------------------------------------------------- the generator

GENERATOR_PROMPT = """You answer questions about company reports, using only the context below.

Context:
{context}

Question: {question}

Rules:
- Use only the context. The header of each passage says which document it comes from.
- Check that the passage you use is about the company and the fiscal year that the question asks about.
- If the context does not contain the answer, reply exactly NOT_FOUND.
- For a number, reply with that one number only, in the unit the question asks for, without units, words or other numbers (for example: 1913.4).
- For a name (a person, a company, a city, an audit firm or a rating), reply with the name only.

Answer:"""

_generator: ChatDeepSeek | None = None


def format_context(chunks: list[Document]) -> str:
    """The retrieved chunks as the generator sees them: a header from the metadata, then the text."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        meta = chunk.metadata or {}
        header = " | ".join(f"{key}: {str(meta[key])[:100]}"
                            for key in ("source", "company", "fiscal_year", "doc_type") if meta.get(key) not in (None, ""))
        parts.append(f"[{i}] {header}\n{chunk.page_content}")
    return "\n\n".join(parts)


def generate(question: str, chunks: list[Document]) -> str:
    """The fixed generator: deepseek-v4-flash answers from the retrieved chunks only."""
    global _generator
    if not chunks:
        return "NOT_FOUND"
    if _generator is None:
        _generator = _chat(GENERATOR_USAGE, 0.0, False, 64)
    prompt = GENERATOR_PROMPT.format(context=format_context(chunks), question=question)
    return str(_generator.invoke(prompt).content).strip()


# ----------------------------------------------------------------------------- loaders

def load_corpus(folder: str | Path) -> dict[str, str]:
    """{file name: raw HTML} for every .html file in the folder."""
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(Path(folder).glob("*.html"))}


def load_json(path: str | Path) -> Any:
    """The parsed file, or None if it does not exist (the private set has no answers)."""
    path = Path(path)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ----------------------------------------------------------------------------- scoring

# One number: optional minus sign, optional thousands separators, optional decimals.
NUMBER_RE = re.compile(r"(?<![\d.,])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
TITLES = {"mr", "mrs", "ms", "dr", "prof", "professor", "sir"}
LEGAL_SUFFIXES = {"inc", "corp", "corporation", "ltd", "limited", "plc", "llc", "co"}


def parse_number(text: str) -> float | None:
    """The single number in the text, or None if there is not exactly one."""
    found = NUMBER_RE.findall(text.replace("\u2212", "-"))
    if len(found) != 1:
        return None
    return float(found[0].replace(",", ""))


def normalize(text: str) -> str:
    """Lower case, no punctuation, no titles, padded with spaces for whole-word matching."""
    text = unicodedata.normalize("NFKC", str(text)).lower().replace("_", " ")
    words = [w for w in re.sub(r"[^a-z0-9]+", " ", text).split() if w not in TITLES]
    return " " + " ".join(words) + " "


def company_key(name: Any) -> str:
    """A company name without case, punctuation or legal suffix: 'Northgate Robotics Inc.' -> 'northgate robotics'."""
    return " ".join(w for w in normalize(name).split() if w not in LEGAL_SUFFIXES)


def squash(text: Any) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(text))).strip().casefold()


def as_year(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def answer_correct(answer: str, gold: dict) -> bool:
    answer = str(answer or "")
    said_not_found = " not found " in normalize(answer)
    if gold["type"] == "not_found":
        return said_not_found
    if said_not_found:
        return False
    if gold["type"] == "number":
        value = parse_number(answer)
        if value is None:
            return False
        return abs(value - gold["answer"]) <= max(0.01 * abs(gold["answer"]), 0.05)
    names = [gold["answer"], *gold.get("aliases", [])]
    if not any(normalize(name) in normalize(answer) for name in names):
        return False
    return not any(normalize(other) in normalize(answer) for other in gold.get("reject", []))


def table_score(output: Any, table: dict) -> float:
    """Task 1.1, one table: the share of cells found on a line with their row and column labels and
    without the label of another row, halved if the caption is missing."""
    if not isinstance(output, str) or not table["cells"]:
        return 0.0
    lines = [squash(line) for line in output.splitlines()]
    lines = [line for line in lines if line and len(line) <= MAX_LINE_CHARS]
    labels = {squash(row) for row, _, _ in table["cells"]}

    def kept(row: str, col: str, value: str) -> bool:
        row, col, value = squash(row), squash(col), squash(value)
        others = [o for o in labels if o not in row]  # e.g. "total liabilities" may be in "total liabilities and equity"
        return any(row in line and col in line and value in line and not any(o in line for o in others)
                   for line in lines)

    share = sum(kept(*cell) for cell in table["cells"]) / len(table["cells"])
    return share if squash(table["caption"]) in squash(output) else share / 2


def document_problems(chunks: Any, error: str | None, meta: dict, file_name: str) -> list[str]:
    """Task 1.2, one document: why its chunks fail the checks (an empty list means they pass)."""
    if error:
        return [f"error: {error}"]
    if not isinstance(chunks, list) or not chunks:
        return ["no chunks"]
    if not all(isinstance(c, Document) for c in chunks):
        return ["not a list of Document"]
    problems = []
    longest = max(len(c.page_content) for c in chunks)
    if longest > MAX_CHUNK_CHARS:
        problems.append(f"a chunk has {longest} characters")
    for key, ok in (("source", lambda v: v == file_name),
                    ("company", lambda v: company_key(v) == company_key(meta["company"])),
                    ("fiscal_year", lambda v: as_year(v) == meta["fiscal_year"]),
                    ("doc_type", lambda v: v == meta["doc_type"])):
        wrong = [c.metadata.get(key) for c in chunks if not ok(c.metadata.get(key))]
        if wrong:
            problems.append(f"{key} {wrong[0]!r} (expected {meta.get(key, file_name)!r}) on {len(wrong)} chunk(s)")
    text = squash("\n".join(c.page_content for c in chunks))
    missing = [p for p in meta["probes"] if squash(p) not in text]
    if len(missing) > (1 - MIN_PROBES_FOUND) * len(meta["probes"]):
        problems.append(f"text missing from the chunks: {missing[:3]}")
    return problems


def parse_score(parsed: Any, gold: dict) -> float:
    """Task 2.2, one question: the share of the three fields that are right."""
    if not isinstance(parsed, dict):
        return 0.0
    expected = gold["query"]
    companies = parsed.get("companies")
    if isinstance(companies, str):
        companies = [companies]
    right = 0
    if isinstance(companies, (list, tuple)) and {company_key(c) for c in companies} == {company_key(c) for c in expected["companies"]}:
        right += 1
    if "fiscal_year" in parsed and as_year(parsed["fiscal_year"]) == expected["fiscal_year"] and \
            (parsed["fiscal_year"] is None) == (expected["fiscal_year"] is None):
        right += 1
    if parsed.get("doc_type") == expected["doc_type"]:
        right += 1
    return right / 3


def contains(chunk_text: str, printed: str) -> bool:
    """The fact as printed in the document is in the chunk (a number only as a whole number)."""
    text, printed = squash(chunk_text), squash(printed)
    if re.fullmatch(r"[\d,.%-]+", printed):
        return re.search(rf"(?<![\d.,]){re.escape(printed)}(?![\d]|[.,]\d)", text) is not None
    return printed in text


def retrieval_hit(chunks: list[Document], gold: dict) -> bool:
    """For every fact the question needs, a retrieved chunk of a document that states it contains it."""
    return bool(gold["evidence"]) and all(
        any(c.metadata.get("source") == file and contains(c.page_content, printed)
            for c in chunks for file, printed in group)
        for group in gold["evidence"])


def clip(x: float) -> float:
    return max(0.0, min(1.0, x))


# ----------------------------------------------------------------------------- runner

def main() -> None:
    parser = argparse.ArgumentParser(description="FTEC5660 HW4: retrieval for RAG over company reports")
    parser.add_argument("--data-folder", default="public_test",
                        help="folder with corpus/, questions.json and (optionally) the answer files")
    parser.add_argument("--output", default="results.csv")
    args = parser.parse_args()

    folder = Path(args.data_folder)
    corpus = load_corpus(folder / "corpus")
    questions = load_json(folder / "questions.json")
    ground_truth = load_json(folder / "ground_truth.json")
    docs_meta = load_json(folder / "docs.json")
    tables = load_json(folder / "tables.json")
    print(f"{len(corpus)} documents, {len(questions)} questions")
    start = time.perf_counter()
    points: dict[str, float] = {}

    # Task 1.1: tables (no model calls allowed)
    if tables:
        before = USAGE.llm_calls
        scores = []
        for table in tables:
            try:
                scores.append(table_score(table_to_text(table["html"]), table))
            except Exception as e:
                print(f"table_to_text failed on a table of {table['source']}: {e!r}")
                scores.append(0.0)
        if USAGE.llm_calls != before:
            print("WARNING: table_to_text called the LLM, which is not allowed (Task 1.1 = 0).")
            scores = [0.0]
        points["1.1"] = POINTS["1.1"] * sum(scores) / len(scores)
        print(f"\nTask 1.1 table_to_text: {sum(scores) / len(scores):.1%} of the table cells kept with their labels")

    # Task 1.2: chunks (no model calls allowed)
    before = USAGE.llm_calls
    chunks_by_file: dict[str, list] = {}
    errors: dict[str, str] = {}
    for file_name, html in corpus.items():
        try:
            chunks_by_file[file_name] = list(chunk_document(file_name, html) or [])
        except Exception as e:
            traceback.print_exc()
            chunks_by_file[file_name], errors[file_name] = [], repr(e)
    called_models = USAGE.llm_calls != before
    if called_models:
        print("WARNING: chunk_document called the LLM, which is not allowed (Task 1.2 = 0).")
    if docs_meta:
        problems = {f: document_problems(chunks_by_file.get(f), errors.get(f), m, f) for f, m in docs_meta.items()}
        passed = sum(not p for p in problems.values()) / len(problems)
        points["1.2"] = 0.0 if called_models else POINTS["1.2"] * passed
        print(f"Task 1.2 chunk_document: {passed:.1%} of the documents pass")
        for f, p in [(f, p) for f, p in problems.items() if p][:5]:
            print(f"  {f}: {'; '.join(p)}")

    # the chunks that retrieve() may return
    all_chunks = [c for f in sorted(chunks_by_file) for c in chunks_by_file[f]
                  if isinstance(c, Document) and len(c.page_content) <= MAX_CHUNK_CHARS]
    by_text: dict[str, list[Document]] = {}
    for c in all_chunks:
        by_text.setdefault(c.page_content, []).append(c)
    print(f"{len(all_chunks)} chunks to index")

    # Task 2.2: query parsing
    parsed: dict[str, Any] = {}
    for qid, question in questions.items():
        try:
            parsed[qid] = parse_query(question)
        except Exception as e:
            parsed[qid] = f"error: {e!r}"

    # Tasks 2.1, 2.3 and 3: retrieval
    index = build_index(all_chunks)
    index_seconds = time.perf_counter() - start
    print(f"Index built in {index_seconds:.1f}s | {USAGE.summary()}")
    retrieved: dict[str, list[Document]] = {}
    valid: dict[str, bool] = {}
    for qid, question in questions.items():
        try:
            result = retrieve(index, question)
            ok = isinstance(result, (list, tuple)) and len(result) <= MAX_RETRIEVED
            kept = []
            for chunk in list(result or []) if isinstance(result, (list, tuple)) else []:
                matches = by_text.get(getattr(chunk, "page_content", None), [])
                if not matches:
                    ok = False
                    continue
                source = (getattr(chunk, "metadata", None) or {}).get("source")
                kept.append(next((m for m in matches if m.metadata.get("source") == source), matches[0]))
            retrieved[qid], valid[qid] = kept[:MAX_RETRIEVED], ok
        except Exception:
            traceback.print_exc()
            retrieved[qid], valid[qid] = [], False
    retrieval_seconds = time.perf_counter() - start - index_seconds

    # Task 4: the fixed generator
    def answer(qid: str) -> str:
        try:
            return generate(questions[qid], retrieved[qid])
        except Exception as e:
            print(f"Generator failed on {qid}: {e!r}")
            return ""

    with ThreadPoolExecutor(max_workers=8) as pool:
        answers = dict(zip(questions, pool.map(answer, questions)))
    total_seconds = time.perf_counter() - start

    rows = []
    for qid, question in questions.items():
        sources = sorted({c.metadata.get("source", "") for c in retrieved[qid]})
        row = {"id": qid, "category": "", "question": question, "parsed": json.dumps(parsed[qid], default=str),
               "parse_score": "", "retrieved": ";".join(sources), "valid": valid[qid], "retrieval_hit": "",
               "answer": answers[qid], "correct": "", "expected": ""}
        if ground_truth and qid in ground_truth:
            gold = ground_truth[qid]
            row["category"] = gold["category"]
            row["parse_score"] = round(parse_score(parsed[qid], gold), 3)
            row["retrieval_hit"] = retrieval_hit(retrieved[qid], gold) if gold["evidence"] else ""
            row["correct"] = answer_correct(answers[qid], gold)
            if not row["correct"]:
                row["expected"] = gold["answer"]
        rows.append(row)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {args.output}")

    if ground_truth:
        graded = [r for r in rows if r["id"] in ground_truth]
        answerable = [r for r in graded if ground_truth[r["id"]]["evidence"]]
        unanswerable = [r for r in graded if not ground_truth[r["id"]]["evidence"]]
        parse_mean = sum(r["parse_score"] for r in graded) / len(graded)
        non_empty = sum(r["valid"] and bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        recall = sum(r["retrieval_hit"] for r in answerable) / max(len(answerable), 1)
        kept = sum(bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        rejected = sum(not r["retrieved"] for r in unanswerable) / max(len(unanswerable), 1)
        accuracy = sum(r["correct"] for r in graded) / len(graded)
        points["2.1"] = POINTS["2.1"] * non_empty
        points["2.2"] = POINTS["2.2"] * parse_mean
        points["2.3"] = POINTS["2.3"] * clip((recall - RECALL_ZERO) / (RECALL_FULL - RECALL_ZERO))
        points["3"] = POINTS["3"] * clip(kept + rejected - 1)
        points["4"] = POINTS["4"] * accuracy
        print(f"Task 2.1 valid, non-empty retrieval on answerable questions: {non_empty:.1%}")
        print(f"Task 2.2 parse_query fields right: {parse_mean:.1%}")
        print(f"Task 2.3 retrieval recall@{MAX_RETRIEVED} on answerable questions: {recall:.1%}")
        print(f"Task 3   answerable questions with chunks: {kept:.1%} | unanswerable questions with []: {rejected:.1%}")
        print(f"Task 4   answer accuracy: {accuracy:.1%}")
        by_category: dict[str, list[tuple]] = {}
        for r in graded:
            by_category.setdefault(r["category"], []).append((r["correct"], r["retrieval_hit"]))
        print("\nBy category       accuracy   recall")
        for category, results in sorted(by_category.items()):
            hits = [h for _, h in results if h != ""]
            recall_text = f"{sum(hits) / len(hits):.1%}" if hits else "-"
            print(f"  {category:<14}{sum(c for c, _ in results) / len(results):>9.1%}{recall_text:>9}")

    if points:
        print("\nEstimated points (the grade uses the private set):")
        for task in POINTS:
            if task in points:
                print(f"  Task {task:<4}{points[task]:6.2f} / {POINTS[task]}")
        print(f"  Total    {sum(points.values()):6.2f} / {sum(POINTS[t] for t in points)}")

    print(f"\nYour usage: {USAGE.summary()}")
    print(f"Generator usage: {GENERATOR_USAGE.summary()}")
    print(f"Time: {total_seconds:.1f}s (index {index_seconds:.1f}s, retrieval {retrieval_seconds:.1f}s)")
    if total_seconds > TIME_LIMIT_SECONDS:
        print(f"WARNING: the run took longer than the {TIME_LIMIT_SECONDS // 60}-minute limit.")


if __name__ == "__main__":
    main()
