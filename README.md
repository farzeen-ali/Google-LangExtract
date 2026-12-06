# Enterprise Document Audit & Structured Extractor

Structured extraction from **clinical discharge summaries** and **corporate legal contracts** using Google's [LangExtract](https://github.com/google/langextract) with OpenAI **gpt-4o-mini**. Every extracted value is traced to its exact character position in the source document, and anything the model invented is flagged.

## How it prevents hallucinations

- **Schema-driven:** each domain has five fixed extraction classes with defined attributes.
- **Few-shot grounded:** curated `ExampleData` teaches the model to quote verbatim spans.
- **Source-verified:** LangExtract aligns every value to `start`/`end` offsets. The app then re-slices the original text and checks it matches.

## Project structure

```
app.py                      Streamlit dashboard
extractor/config.py         .env loading + fixed model settings
extractor/schemas.py        prompts + few-shot examples (both domains)
extractor/loaders.py        .txt / .pdf / .docx text extraction
extractor/pipeline.py       lx.extract(...) with gpt-4o-mini
extractor/audit.py          grounding verification + JSON export
extractor/visual.py         lx.visualize(...) embed + hover inspector
samples/                    built-in sample documents (fictional)
samples/test_uploads/       .pdf and .docx copies for upload testing
scripts/generate_test_files.py
```

## 1. Activate the virtual environment

- Open a terminal in the project folder.
- **Windows (PowerShell):** `.\venv\Scripts\Activate.ps1`
- **Windows (cmd):** `venv\Scripts\activate.bat`
- **macOS / Linux:** `source venv/bin/activate`
- If PowerShell blocks the script, run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`
- Packages are already installed. To reinstall: `pip install -r requirements.txt`

## 2. Configure the OpenAI API key

- Open the `.env` file in the project root. If it is missing, copy `.env.example` and name the copy `.env`.
- Replace the placeholder with your real key:
  ```
  OPENAI_API_KEY=sk-...your-key...
  ```
- Save the file and restart the app if it is running.
- The key is never entered in, or shown in, the browser.
- `.env` is listed in `.gitignore`, so never commit it.

## 3. Run the app

```
streamlit run app.py
```

- The browser opens at **http://localhost:8501**.
- The sidebar shows a green **"OpenAI key loaded from .env"** badge when the key is configured.

## 4. Test it in the browser

**Built-in sample (quickest)**
- Sidebar → **1 · Document domain** → pick *Clinical Discharge Summary*.
- **2 · Input document** → *Sample* → choose a sample → **Extract & Audit**.
- Repeat with *Corporate Legal Contract*.

**File upload**
- Choose *Upload* and drag in a file from `samples/test_uploads/`:
  - `.pdf`: `clinical_heart_failure_discharge.pdf`, `legal_saas_subscription_agreement.pdf`
  - `.docx`: `clinical_hip_arthroplasty_discharge.docx`, `legal_commercial_lease.docx`
- Expand **Source document** to confirm the text was read correctly.
- Click **Extract & Audit**.
- Regenerate the test files any time with: `python scripts/generate_test_files.py`

**Paste text**
- Choose *Paste*, paste any discharge summary or contract, then click **Extract & Audit**.

## 5. Verify the outputs

- **Metrics row:** total extractions, % grounded, verbatim matches, flagged count.
- **Green banner:** every value was found verbatim in the source. An **amber** banner lists values that need review.
- **Structured Output tab**
  - Cards grouped by class (entities, diagnoses or clauses, medications or financial obligations, dates, risks).
  - Each card shows its attributes, `chars start–end`, and a verdict.
  - Expand **Raw JSON** to see the full report, or download it.
- **Source Grounding Proof tab**
  - Table of value, `Start`, `End`, and the **verbatim source snippet** (`text[start:end]`).
  - **Verdict:** ✅ Verbatim / 🟡 Approximate / ⛔ Ungrounded.
  - **Context inspector:** pick a row to see the match highlighted in its surrounding text.
  - Download the table as CSV.
- **Visual Document Highlight tab**
  - LangExtract's built-in `lx.visualize()` output.
  - **Hover** a highlight to see its class, character offsets, and attributes.
  - **Click** a highlight, or use **Play / Next**, to step through extractions.

## Advanced settings (sidebar)

- **Extraction passes (1–3):** more passes find more values on long documents, at extra cost.
- **Chunk size:** characters sent per model call (default 1,500).
- **Strict mode:** turns off fuzzy alignment. Any reworded value becomes ⛔ Ungrounded.

## Model configuration (fixed)

```python
lx.extract(..., model_id="gpt-4o-mini", fence_output=True, use_schema_constraints=False)
```

## Troubleshooting

- **"No .env file found" / red key badge:** create `.env` with `OPENAI_API_KEY`, then restart.
- **401 / invalid key:** check the key has no quotes or spaces.
- **Quota error:** add billing credit at platform.openai.com.
- **"No selectable text found in this PDF":** the PDF is a scanned image. Run OCR first or paste the text.
- **Documents over 60,000 characters** are blocked to limit cost. Split them first.
