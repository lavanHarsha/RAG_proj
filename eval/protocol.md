# Local evaluation

Copy the header-only templates to `eval/questions.csv` and `eval/claims.csv`, then fill them with your own annotations. Save as UTF-8 CSV. A spreadsheet can handle commas, quotes and newlines inside cells when it exports the file. Use a held-out set once you settle the settings on your development examples.

## Questions

| Column | What to enter |
| --- | --- |
| `question` | The exact question you want to ask. Repeat it verbatim on another row for every additional relevant quote. |
| `relevant_document` | The exact filename, including extension, in `eval/documents`. |
| `page` | The 1-based PDF page in the file, as shown by a PDF viewer's page count. Leave blank for DOCX and TXT. |
| `quoted_evidence` | A short, continuous quote you consider relevant. Use one quote per row. For evidence across PDF pages, put a quote from each page on its own row. Use a longer quote if the same words occur repeatedly in the document or on the named page. |
| `answerable` | `true` if the corpus answers the question. For `false`, use one row with the document, page and quote blank. |

Quote matching preserves case and punctuation and allows changes in whitespace, including PDF line breaks. The runner resolves each quote against the original extracted text before judging ranked chunks. A missing or ambiguous quote stops the run so you can correct the annotation. A chunk earns credit only if its stored offsets contain the entire quote. The gold data stays usable when you change chunk size or overlap.

## Claims

| Column | What to enter |
| --- | --- |
| `claim` | One factual statement to check. |
| `evidence` | The exact passage used to judge it, ideally one to three sentences. |
| `true_label` | `SUPPORTED` when the passage establishes the claim, `CONTRADICTED` when it opposes the claim, or `INSUFFICIENT` when it leaves the claim unestablished. |

Use one row per claim–evidence pair. When two passages take different positions, give each pair its own label. The runner sends the evidence as the NLI premise and the claim as the hypothesis. A pair over the model token limit stops the run with its CSV line number. This measures pair classification against your labels. The source-disagreement flag needs its own separately labelled evaluation.

## Run in PowerShell

Put at least 100 distinct, readable source files directly in `eval/documents`. Use the corpus you actually want searched, including distractors. The quality run uses the whole folder. The 10-, 50- and 100-document benchmarks use nested subsets in filename order. Each workload starts with a fresh index in an isolated process. Existing app collections are independent of these runs.

Use the project's virtual environment and pinned `requirements.txt`. Keep the downloaded CPU model files in the configured data folder. Start local Ollama if you are evaluating refusals and the answer pipeline might need to generate an answer.

```powershell
Set-Location 'C:\Users\lavan\Desktop\RAG_project'
& .\.venv\Scripts\python.exe -m eval.run
```

Use `--questions`, `--claims`, `--documents` or `--output` for alternate paths. The default output is a timestamped directory under `eval/results`, containing `report.md`, CSVs, charts and `settings.json`. Keep the same output root and inputs for a second run. The command compares each answerable question's retrieval scores to the first run for that input and settings fingerprint and fails on a mismatch. Latency, peak memory and Ollama outputs can vary. The default labels, documents and results are git-ignored.

## How to read the results

- Precision@5 counts chunks that cover at least one previously uncovered quote, divided by five. Recall@5 counts distinct covered quotes, divided by the number you labelled. nDCG@5 uses binary gains at the same ranks and an ideal order with up to five distinct gold quotes. MRR uses the first relevant rank among up to twenty results. Retrieval quality is averaged across answerable questions. Mean latency includes every query.
- The NLI confusion matrix uses hand labels for rows and predictions for columns. Precision and recall with a zero denominator are undefined. The same applies to the refusal rate when you supply no unanswerable questions. Blank CSV metric cells mean undefined.
- Refusal is the app's normal abstention result on an unanswerable question. Model or indexing errors stop the run. The per-question outputs use the first CSV record's line number as the question ID. For multiline records this is the line where the record ends.
- Capacity indexing time covers extraction, chunking and index writes through ready status. Search time covers the local retrieval and source lookup after one warmup per mode and corpus size. Peak memory is the OS working-set high-water mark of that fresh process through indexing and search. It includes native model allocations and excludes the separate Ollama process and the later NLI evaluation.

## Conflict detection

Copy [conflicts.example.csv](conflicts.example.csv) to `eval/conflicts.csv`. Use one row per aspect and pair of source passages.

| Column | What to enter |
| --- | --- |
| `aspect` | What both passages are about. |
| `left_evidence`, `right_evidence` | The exact passage you used from each document. |
| `left_context`, `right_context` | Optional source text such as an effective date, version heading or conditions outside the quote. Leave blank if none applies. |
| `true_conflict` | `true` if the statements conflict under the same applicable conditions and `false` otherwise. Include revisions and different covered groups among your negatives where available. |

```powershell
& .\.venv\Scripts\python.exe -m eval.conflicts
```

This runs the same applicability check and NLI decision as the comparison table, using the evidence you chose. It measures the flag given the two passages. Retrieval of those passages is a separate measurement. The scorer writes per-pair results, precision, recall, F1 and confusion counts under `eval/results/conflicts`. An undefined metric has a zero denominator. Missing or empty annotations stop the run.
