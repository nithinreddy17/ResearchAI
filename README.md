# ResearchAI | Find the passage behind a paper question

A local paper reader with Flask and React. The question path searches normalized text by word overlap, shows the selected excerpt and can decline when overlap is weak. The summary path is separate. The full service loads FLAN-T5-base. Run the experiment first with **only Python**.

```powershell
cd backend-project
py -3.12 evaluate_retrieval.py
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-test.txt
.\.venv\Scripts\python -m unittest discover -s tests -v
```

[evaluate_retrieval.py](backend-project/evaluate_retrieval.py) compares a 5,000-character prefix with one selected passage. Inspect the late fact, synonym miss and wrong-context match. The seven artificial cases measure passage selection only. Tests use Flask with substitutes for databases, model and native file tooling.

```mermaid
flowchart TD
 A[Signed session] --> B{Owner check}
 B -->|Rejected| C[Stop]
 B -->|New upload| D[Extract and normalize]
 D --> E[(Chroma text)]
 D --> F[(MongoDB history)]
 B -->|Question| G[Verify document in history]
 F --> G
 G --> H[Rank text windows]
 E --> H
 H -->|Weak match| I[Abstain]
 H -->|Match| J[FLAN-T5 and excerpt]
```

## Full local setup to verify

Use a **separate** Python 3.11 environment for the native stack. Start local MongoDB on 27017. Add Tesseract and Poppler to PATH for scanned PDFs. First model and Chroma embedding downloads need network and disk space. Use one document at a time on a 16 GB CPU machine. From `backend-project` run the following. This integration has not been verified with real models or databases.

```powershell
py -3.11 -m venv .full
.\.full\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.full\Scripts\python -m pip install -r requirements.txt
.\.full\Scripts\python -m pip check
$env:APP_SECRET = (& .\.full\Scripts\python -c "import secrets; print(secrets.token_hex(32))")
.\.full\Scripts\python app.py
```

Run `app.py` directly. The parallel `app/` package and older requirements lists represent other paths. In a new terminal from the project root use Node 24.

```powershell
cd frontend-project
npm ci --ignore-scripts
$env:CI="true"
npm test -- --watchAll=false --runInBand
$env:GENERATE_SOURCEMAP="false"
npm run build
npm start
```

Open [localhost:3000](http://localhost:3000). The client uses localhost:5000. Change `WEB_ORIGIN` and `REACT_APP_API_URL` together if needed. Sign in again after one hour or a password change.

| Route | Contract |
|---|---|
| `POST /signup` or `/login` | JSON email and password, plus name for signup. Send `Authorization: Bearer <token>` thereafter. |
| `POST /summarize` | Multipart file → doc_id. Whole request limited to 10 MiB. TXT, DOCX or PDF. PDF up to first 50 pages, normalized text retained up to 100,000 characters. |
| `POST /generate_summary` | JSON doc_id → generated summary. Treat all generated pros and cons as drafts. |
| `POST /ask` | JSON doc_id and question up to 400 characters → answer, evidence and abstained. Evidence positions refer to normalized text with an exclusive end offset. |
| `GET /history` | Current account history. Document reads require matching ownership. |

Use [the synthetic example](examples/optics.txt) and ask “Where was the helium spectrum?” Check the excerpt for Orion. A word match can still be irrelevant, tokenizer truncation can hide evidence, and a fluent answer can be false. Keep use local with non-sensitive documents. Two stores can diverge on crashes.

![Local Chromium home screen](docs/home.png)

Reviewed [fork snapshot](https://github.com/nithinreddy17/ResearchAI/tree/833e10129dc87f303a56b628b180835b5c129a5a) of [ResearchAI-2.0](https://github.com/parthivvan/ResearchAI-2.0).
