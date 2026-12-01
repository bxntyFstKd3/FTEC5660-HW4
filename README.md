# FTEC5660 Homework 4

A lexical retrieval-augmented generation system for financial HTML documents.

The implementation covers table conversion, document chunking, query parsing, lexical indexing, retrieval, and abstention. Answers are produced by the provided fixed generator.

## Setup and execution

Python 3.10 or newer is required.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Create a `.env` file in the repository root:

```dotenv
DEEPSEEK_API_KEY=your_actual_api_key
```

Run the final system:

```bash
HW4_VARIANT=V6 python hw4.py --data-folder public_test
```

The runner writes `results.csv`. V6 is the default configuration when `HW4_VARIANT` is unset.

Run offline diagnostics:

```bash
python run_ablation.py --offline --data-folder public_test
```

Run the complete ablation study:

```bash
python run_ablation.py --data-folder public_test
```

Run selected configurations:

```bash
python run_ablation.py --variants B0 V6 --data-folder public_test
```

Each configuration runs in a separate process and rebuilds its chunks and index.

| Location | Contents |
|---|---|
| `results.csv` | Output from the standard homework runner |
| `experiments/offline/` | Parsing, chunking, retrieval, and abstention diagnostics |
| `experiments/full/` | Complete experiments with generated answers |
| Per-variant directory | CSV output, `run.log`, and `summary.json` |
| Experiment-group directory | Aggregate `summary.csv` and `summary.json` |

Offline mode does not call the generator, so its Accuracy field is empty.

## Homework 4 solution

### Pipeline

```mermaid
flowchart TD
    A[HTML documents] --> B[Extract document metadata]
    B --> C[Convert tables to labeled text]
    C --> D[Split paragraphs and tables into chunks]
    D --> E[Build BM25 index and company groups]

    Q[Question] --> P[Parse companies, year and document type]
    P --> F[Filter candidates by metadata and year coverage]
    E --> F

    F --> R[Rank with BM25 and lexical coverage]
    R --> S[Reserve evidence for each requested company]
    S --> K[Select at most five original chunks]
    K --> J{Abstention checks pass?}

    J -->|Yes| G[Fixed provided generator]
    J -->|No| N[Return empty list]
    N --> NF[NOT_FOUND]
    G --> O[Final answer]
```

The system combines document structure, metadata filtering, and lexical ranking to select evidence. BeautifulSoup extracts company names, document types, reporting years, and table headers. Tables are converted into text that preserves row labels, column headers, and values, then split separately from narrative passages. BM25 indexes the resulting chunks using lowercase whitespace tokens. Rule-based query parsing identifies the requested companies, year, and document type. Candidate filtering distinguishes the report's fiscal year from the years covered by its tables and forecasts. The final configuration adds normalized query-term coverage and table/year bonuses to BM25 ranking. Comparison questions reserve evidence for each company, and abstention checks assess whether the selected evidence sufficiently covers the query. The retriever returns at most five original chunks to the fixed generator.

### Implementation

#### Table conversion

`table_to_text()` expands `rowspan` and `colspan` into a logical grid and combines multi-level column headers. Each data row explicitly associates its original label with column-value pairs:

```text
Revenue | 2025: 2,710.4 | 2024: 2,629.1
```

The conversion preserves captions, units, numeric precision, commas, negative-number parentheses, and names. Long multi-column rows are split between cells while repeating the row label.

#### Chunking and metadata

`chunk_document()` extracts the four required metadata fields:

- `source`
- `company`
- `fiscal_year`
- `doc_type`

Additional metadata records document year coverage and, for structural chunks, the section and content type.

The structural chunker traverses HTML in reading order, excludes navigation and style/script content, and avoids duplicate extraction through parent and child elements. Headings and table boundaries separate passages. Long tables are split by rows, with captions repeated across fragments.

The target chunk limit is 1,000 characters. Long passages are split rather than truncated. The recursive splitter uses a 100-character overlap for baseline text and oversized narrative passages; table fragments use zero overlap.

Company information is collected during chunking because the official runner evaluates `parse_query()` before calling `build_index()`.

#### Query parsing and year handling

`parse_query()` uses regular expressions, question patterns, and company and broker information extracted from the current corpus. It preserves unknown target companies rather than substituting similarly named known companies.

The requested year is handled separately from the report's fiscal year:

| Query | Candidate-selection rule |
|---|---|
| Historical financial data | Include annual reports whose table headers cover the requested year |
| Broker forecasts | Include research reports covering the estimate year |
| Earnings-call guidance | Include calls mentioning the requested year |
| CFO, CEO, or auditor | Select the corresponding reporting year |
| No specified year | Apply no year restriction |

This allows retrieval of prior-year table columns and future forecasts while maintaining the original document metadata.

#### Indexing and ranking

`build_index()` stores the original chunks, a BM25 index, company-to-chunk mappings, and normalized lexical term sets.

All configurations use lowercase whitespace tokens for BM25. V6 adds a separate lexical reranker that removes company names, broker names, years, and common question words from the query focus. A small synonym dictionary and simple plural normalization improve matching.

For chunk `c`, the ranking score is:

```text
score(c) = BM25(c)
         + 12 × query_term_coverage(c)
         + table_bonus(c)
         + fiscal_year_bonus(c)
```

The table bonus is 3 when the chunk is a table and query-term coverage is at least 0.6. The fiscal-year bonus is 1 when the report's fiscal year matches the requested year.

For comparisons, the retriever reserves one candidate per company and fills the remaining positions by relevance. The final output contains at most five original `Document` objects. Fiscal-year matching is a ranking preference, so valid prior-year columns and forecasts remain eligible.

#### Abstention

The final configuration returns an empty list when:

1. A required parsed company is absent from the corpus.
2. A required company's eligible candidate pool is empty.
3. The eligible pool covers less than 80% of the normalized query-focus terms.
4. No selected chunk for a required company covers at least 50% of those terms.

The pool-level check examines all eligible candidates before the final selected-evidence check. Empty retrieval results produce `NOT_FOUND` without calling the generator.

### Ablation study

The public dataset contains 40 HTML documents from 10 companies and 60 questions:

| Category | Questions |
|---|---:|
| Fact | 12 |
| Table | 22 |
| Comparison | 12 |
| Unanswerable | 14 |
| Total | 60 |

There are 46 answerable questions. Each ablation adds one component to the preceding configuration while retaining the same answer generator and BM25 tokenizer.

| Variant | Component added relative to the preceding row |
|---|---|
| B0 | Plain BeautifulSoup text, recursive splitting, and global BM25 top-five |
| V1 | Table-to-text conversion |
| V2 | Structural chunking |
| V3 | Query parsing and metadata filtering |
| V4 | Per-company selection for comparisons |
| V5 | Explicit evidence-based abstention |
| V6 | Lexical coverage reranking with table and fiscal-year bonuses |

B0 retrieval does not use query parsing and never intentionally returns an empty list.

#### Results

The following table uses `experiments/full/summary.json` and the corresponding per-variant `results.csv` files.

| Variant | Recall@5 | Accuracy | Kept | Rejected | Runtime (s) |
|---|---:|---:|---:|---:|---:|
| B0 | 23.91% | 40.00% | 100.00% | 0.00% | 6.81 |
| V1 | 26.09% | 43.33% | 100.00% | 0.00% | 140.68 |
| V2 | 23.91% | 40.00% | 100.00% | 0.00% | 7.08 |
| V3 | 78.26% | 83.33% | 100.00% | 71.43% | 5.86 |
| V4 | 78.26% | 83.33% | 100.00% | 71.43% | 6.20 |
| V5 | 78.26% | 83.33% | 86.96% | 100.00% | 5.65 |
| V6 | 100.00% | 98.33% | 100.00% | 100.00% | 6.34 |

- **Recall@5:** proportion of answerable questions for which every required evidence group is covered.
- **Accuracy:** proportion of all questions answered correctly.
- **Kept:** proportion of answerable questions receiving non-empty retrieval results.
- **Rejected:** proportion of unanswerable questions receiving an empty list.

Standalone table-conversion and query-parsing scores are 100% in every configuration, and all 40 documents pass the document checks. The runner evaluates these functions independently of the retrieval pipeline.

Runtimes are recorded wall-clock measurements, including generator/API time.

#### Component analysis

**B0 → V1: table conversion provides a small improvement.**  
Recall increases from 11/46 to 12/46, and accuracy rises from 24/60 to 26/60. Explicit column labels improve table representation, but global retrieval still frequently selects irrelevant companies or passages.

**V1 → V2: structural chunking alone does not improve retrieval.**  
Recall returns to 11/46 and accuracy to 24/60. Changing chunk boundaries and BM25 statistics does not resolve company or metric selection. Generator input tokens decrease from 86,456 to 49,500, showing that more compact contexts reduce input volume even when retrieval quality does not improve.

**V2 → V3: metadata filtering produces the largest early improvement.**  
Recall rises from 11/46 to 36/46, while accuracy increases from 24/60 to 50/60. Company, document-type, and year constraints remove many misleading candidates. Filtering also produces empty results for 10 of the 14 unanswerable questions, accounting for the improvement in Rejected before explicit abstention is introduced.

**V3 → V4: per-company selection leaves aggregate performance unchanged.**  
Recall, accuracy, Kept, and Rejected remain the same. Reserving a passage for each company does not ensure that the passage contains the requested metric. The remaining comparison failures therefore require better evidence ranking rather than company coverage alone.

**V4 → V5: stronger abstention improves rejection but creates false rejections.**  
All 14 unanswerable questions are rejected, but six answerable questions also receive empty results, reducing Kept to 40/46. Recall and accuracy remain unchanged because those six questions were already retrieval misses and incorrect answers in V4. Generator calls decrease from 50 to 40.

**V5 → V6: lexical reranking improves evidence selection and removes false rejections.**  
Coverage-based ranking promotes passages containing the requested metric, with additional preferences for relevant tables and matching fiscal years. Recall rises from 36/46 to 46/46, and all six false rejections disappear without changing the abstention thresholds. Accuracy reaches 59/60. Better selected evidence improves both retrieval recall and the behavior of the final abstention check.

### Final-system performance

The V6 ablation run produces 1,166 chunks.

| Check | Result |
|---|---:|
| Table-conversion score | 100% across 12 tables |
| Documents passing metadata, length, and coverage checks | 40/40 |
| Query-parsing field accuracy | 100% |
| Valid, non-empty retrieval on answerable questions | 46/46 |
| Recall@5 | 46/46 |
| Correct rejection of unanswerable questions | 14/14 |
| End-to-end accuracy | 59/60 |

| Category | Correct answers | Evidence hits |
|---|---:|---:|
| Fact | 12/12 | 12/12 |
| Table | 21/22 | 22/22 |
| Comparison | 12/12 | 12/12 |
| Unanswerable | 14/14 | Not applicable |

Retrieval makes zero LLM calls. The fixed generator makes 46 calls, consuming 50,497 input tokens and 159 output tokens. The 14 rejected questions bypass the generator.

### Error analysis

#### Correct company, missing evidence

In V4, `q012` asks for Northgate Robotics' long-term borrowing at the end of FY2024. Retrieval returns files belonging to the correct company, but `retrieval_hit` is false and the generator returns `NOT_FOUND`. The expected value is 838.4.

The failure shows that document-level relevance does not guarantee chunk-level evidence coverage. V6's lexical coverage reranking resolves this question in the recorded experiment.

#### False rejection after weak retrieval

V5 rejects six answerable questions:

```text
q003, q004, q012, q013, q031, q037
```

Five are comparisons and one is a borrowing question. V4 returned non-empty results for these questions, but none were evidence hits. V5 converts weak retrieval into explicit rejection without improving their answer correctness.

V6 retains the same abstention thresholds while changing ranking. All six questions receive sufficient retrieved evidence and are answered correctly.

#### Correct evidence, wrong financial metric

The only incorrect answer in the V6 ablation run is `q016`:

> What was Corvane Pharma's gross profit in FY2024, in USD millions?

| Item | Value |
|---|---|
| Expected answer | 1,805.4 |
| Generated answer | 2,649.8 |
| Retrieval hit | True |

The generated value is FY2024 revenue rather than gross profit. Both figures appear in the financial statements. Retrieval supplies the correct evidence, but the generator selects the wrong metric.

This case explains the gap between 100% Recall@5 and 98.33% Accuracy.

### Reproducibility

Each experiment saves its configuration, code SHA-256, runtime, token usage, and per-question output. All seven full experiments record the same code hash, matching the current `hw4.py`:

```text
cc9e1960778fb3683c57b72aa9b422ec1774d780c6d73e273ea0e2124b6d06b8
```

The result files used in this report are:

```text
experiments/full/summary.json
experiments/full/summary.csv
experiments/full/B0/results.csv
experiments/full/V1/results.csv
experiments/full/V2/results.csv
experiments/full/V3/results.csv
experiments/full/V4/results.csv
experiments/full/V5/results.csv
experiments/full/V6/results.csv
```

## Reflection — Task 6

In a world where powerful personal AI agents are available to everyone, I would want to be someone who can define problems, exercise judgment, and take responsibility for decisions. When AI can produce answers quickly, deciding what deserves to be asked becomes more important. I would want to understand a situation, identify what matters to the people involved, and establish a meaningful goal before asking an agent to help.

Learning technical skills and building useful things would remain meaningful ambitions for me. However, I would measure success less by how much work I could produce and more by whether that work addressed the right problem. Understanding programming, research, and analysis would help me evaluate an agent's suggestions and recognize when a technically correct solution serves the wrong purpose.

Beyond productivity and professional achievement, I would want to be known as someone who can define problems independently. I do not want to simply follow the way AI frames a situation or accept its proposed goals without reflection. I want to contribute a human perspective: noticing needs through lived experience, questioning assumptions, deciding which trade-offs are acceptable, and explaining why a problem is worth solving. AI could help me explore and refine that understanding, but I would remain responsible for choosing the direction. For me, this is an important way to play an active human role in a world of capable agents.

I would still be willing to struggle with difficult learning, unfamiliar experiences, and conversations with people whose views differ from mine. These experiences help me discover questions that I might otherwise never think to ask. Even if an agent could summarize a subject or recommend a decision, working through uncertainty myself would help me develop the judgment needed to define problems well.

The qualities that would continue to make me valuable include curiosity, independent thinking, empathy, and the willingness to revise my assumptions. Defining a problem should not mean insisting that my first interpretation is correct. It requires listening to others, examining evidence, and recognizing whose needs may have been overlooked. My identity would depend on the concerns I choose to take seriously and the responsibility I accept for my choices.

Starting tomorrow, I would write down my own understanding of a problem before asking AI for a solution: What is happening? Who is affected? Why does it matter? What would a worthwhile outcome look like? I would then use AI to challenge my framing, explore alternatives, and test assumptions. This would help me remain an active participant in deciding what to pursue, while using AI's capabilities to carry that work further.