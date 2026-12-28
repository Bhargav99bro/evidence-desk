# EvidenceDesk
**Evidence-first local document intelligence** · Portfolio project 03 (AI 01)

A lightweight knowledge assistant for teams who need to locate evidence in internal policy documents without sending them to a cloud service. Ask a question, inspect exact cited paragraphs, upload your own documents, or compare retrieval methods on a reproducible evaluation set.

## Why this exists

Standard keyword search makes people read entire files; unrestricted language models can produce plausible but unsupported statements. EvidenceDesk combines ranked retrieval and a conservative relevance gate, and returns only source passages. Optional local model selection is constrained to existing passage IDs rather than arbitrary generated answers.

## Demo in 2 minutes

Requires Python 3.10–3.12. No API key or model download is required for the default mode.

**Windows PowerShell**
```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m evidencedesk.server
```
Or run `run-windows.bat`, which creates the environment, installs requirements, and opens the local page.

**macOS/Linux**
```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python -m evidencedesk.server
```

Open **http://127.0.0.1:8766**.

1. Click **Hotel cap** — the source should show INR 3,500/night for domestic travel.
2. Click **Test abstention** — no cafeteria menu exists in the documents.
3. Upload a small TXT, Markdown, or text-based PDF (2 MB each, up to three at once). The first upload replaces the sample corpus; later uploads replace same-name documents.
4. Ask something about your own documents. Click **Restore demo** to discard the private corpus and restore the fictional samples.
5. Expand the evaluation table to inspect all examples, including failures.

## Architecture

```mermaid
flowchart LR
    A[PDF / TXT / Markdown] --> B[Bounded passages + stable source IDs]
    B --> C[Local BM25 + TF-IDF + truncated SVD]
    Q[Question] --> C
    C --> D[Relevance & coverage gate]
    D -->|Insufficient| E[Abstain]
    D -->|Relevant| F[Optional local Ollama selector]
    D -->|Model off| G[Exact cited passages]
    F --> H[Validate returned passage IDs]
    H --> G
```

- **Retrieval:** BM25 term relevance; TF-IDF cosine; a lightweight latent semantic analysis index using truncated SVD. The alias map supports common policy-domain terminology. No external vector database needed.
- **Evidence gate:** ranking score plus term coverage; scores are **not calibrated probabilities**. An optional local model can select evidence or abstain. The app reconstructs all displayed citations from stored passages, never from invented model text.
- **Privacy:** input files are processed in memory; the service binds to loopback; no telemetry or cloud model. Closing the process clears private uploads. The app blocks foreign Host and Origin values; this is a single-user local prototype, not a production authentication scheme.
- **Sources:** every quote has a stable hashed passage identifier, filename and paragraph/segment locator (page number for PDFs).
- **UI:** responsive browser-based workbench with file upload, example questions, ranked evidence, demo reset and transparent evaluation.

### Optional local model
Install Ollama via its official distribution and ensure its local service is running. For a small laptop, select an installed compact model. The default is `qwen2.5:3b`, which is **not downloaded automatically**. If you already have a model, set its exact name:
```powershell
$env:EVIDENCEDESK_MODEL = "qwen2.5:3b"
.\.venv\Scripts\python.exe -m evidencedesk.server
```
Toggle **Use local Ollama model**. Model requests go only to the loopback endpoint. A missing model, service outage, malformed JSON or unknown ID causes a visible fallback to retrieval. The selector is contract-tested with mocks; a live installed model has not been verified in the build environment.

## Evaluation: reproducible, not a marketing accuracy claim

![Test-results summary graphic using synthetic policies](docs/verification-evidence.png)

The graphic summarizes actual evaluation and example retrieval results, and is not a UI screenshot.

All documents and questions are authored synthetic examples, not actual employer policies.

| Metric | Development set (22) | Challenge v1 (9) | Challenge after tuning (9) | Fresh regression (8) |
|---|---:|---:|---:|---:|
| Correct evidence on answerable questions | 17/17 | 5/5 | 5/5 | 3/4 |
| Correct refusal on unanswerable questions | 5/5 | 2/4 | 4/4 | 3/4 |
| Overall checks passed | 22/22 | 7/9 | 9/9 | 6/8 |

The development set and challenge set were used to test and tune retrieval; neither is independent validation. The initial challenge exposed two false evidence matches: a question about who approves database access and a question about maternity leave. The revised gate refuses unknown substantive qualifiers and requires explicit role evidence for "who" questions. Re-running those nine cases passed all nine. A further eight-case fresh regression still revealed a false refusal ("how often" about review cadence) and a false evidence match (number of remote employees). These failures are intentionally retained. Exact related passages do not prove an answer; retrieval scores are not calibrated confidence. A stronger entailment classifier and independent human-reviewed evaluation are future improvements. The hybrid method did not improve recall@3 over BM25 on these small examples.

```bash
python -m evidencedesk.evaluate
python -m evidencedesk.evaluate --challenge
python -m evidencedesk.evaluate --regression
python -m unittest discover -s tests -v
```

Detailed results are in `docs/development-evaluation.json`, `docs/challenge-evaluation-v1.json`, `docs/challenge-evaluation.json`, `docs/regression-evaluation.json` and `docs/test-results.txt`. Tests cover stable IDs, exact citations, abstention, local-model failure and malformed selection, private upload, API endpoints, request-origin guards, size limits, and failure handling. The HTTP entry point has been tested with a real loopback HTTP server. JavaScript syntax was checked. The build environment did not have a working browser binary for visual end-to-end testing; verify the UI on your own laptop using the demo steps.

## Limitations and roadmap

- PDF OCR and table extraction are not built in. Current indexing is for text-extractable documents.
- In-memory corpus is intentionally ephemeral; there is no user authentication, database persistence, enterprise deployment configuration, access control or version history.
- The model does not synthesize a prose answer; the conservative default is exact quoted evidence. Selection is not a guarantee of answerability.
- Keep the loopback service private. Do not expose it on a public interface.
- Build provenance: developed with AI assistance; the owner should run the demo, review the code and understand the retrieval, gate, and failure cases before presenting the project.

## Files

- `evidencedesk/engine.py`: indexing, retrieval, evidence gate, optional Ollama adapter
- `evidencedesk/server.py`: local web application / file upload API
- `evidencedesk/evaluate.py`: reproducible benchmark
- `web/`: frontend
- `demo/`: synthetic corpus and labeled cases
- `tests/`: automated API and retrieval tests
- `docs/`: test and benchmark reports
