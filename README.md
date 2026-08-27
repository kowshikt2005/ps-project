# Adaptive XAI MVP

This is a local, educational prototype that explains one credit-risk model
prediction with TreeSHAP evidence. It is a research demonstration, not a loan
approval tool, financial advice, or proof of real-world causation.

It has no LLM, no LLM API key, and no external model provider. The explanation
is generated from local templates and shown only after every structured claim
matches validated model evidence.

## What the user sees

1. Enter a benchmark applicant profile or use the prepared demo applicant.
2. Select novice, intermediate, or expert wording.
3. View the educational model result, TreeSHAP factor chart, and explanation.
4. See **Verified against model evidence** only if the explanation claims pass
   the deterministic fidelity check.

If the check fails, the application withholds the explanation text.

## Local setup

Use PowerShell from this project folder.

```powershell
python -m venv .venv
```

This creates an isolated Python environment inside `.venv`; it does not change
your system Python or any other project.

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

This downloads the declared application, ML, UI, and test packages into
`.venv`. Its normal output lists installed packages; it does not install them
globally.

```powershell
.\.venv\Scripts\python.exe scripts\fetch_german_credit.py
.\.venv\Scripts\python.exe scripts\train_model.py
```

The first command downloads the public UCI German Credit benchmark, validates
its 1,000 rows, and stores a normalized local CSV plus provenance metadata in
`data/raw`. The second command reads that CSV and writes the generated model
artifact and feature manifest in `models`.

## Run the demo

Start the API in one PowerShell window:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

This starts the local API at `http://127.0.0.1:8000`; it does not expose the
app to the internet.

Start the interface in a second PowerShell window:

```powershell
.\.venv\Scripts\python.exe -m streamlit run frontend\streamlit_app.py
```

Streamlit prints a local browser URL. The interface calls the API at
`http://127.0.0.1:8000` by default. Set `XAI_API_URL` before launching
Streamlit only if you intentionally run the API on another local address.

## Verification

```powershell
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m ruff format --check app scripts tests frontend
.\.venv\Scripts\python.exe -m ruff check app scripts tests frontend
.\.venv\Scripts\python.exe -m mypy app
```

The tests include a full request through the real trained Random Forest,
TreeSHAP, evidence validator, explanation generator, fidelity verifier, and
FastAPI endpoint. They use no LLM or API key.

## Dataset and limitations

The dataset source is the [UCI Statlog (German Credit Data) dataset](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data).
It is an old benchmark with historically encoded sensitive features. Keep this
MVP educational: do not use it to make real lending decisions or evaluate
people.
"# ps-project" 
