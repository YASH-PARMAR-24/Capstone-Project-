# VI Growth Monitor — Full Upload-Ready Project

This folder is the complete Streamlit project. It starts with the original workbook through **July 2026** so that you can upload the August and September TRAI PDFs yourself through the app's **Update Data** screen.

## Files in this project

- `app.py` — Streamlit interface (dark mode; overview, model selection, India map/circle analysis, and data update).
- `trai_pdf_extractor.py` — reads the TRAI monthly PDF tables.
- `trai_model_update.py` — validates month-to-month records and constructs the model input features.
- `vi_focused_dataset.xlsx` — original 54-month history from February 2022 to July 2026 (1,188 circle-month rows).
- `ANCP_model_bundle.joblib` — baseline M+1 models and feature definitions for the July 2026 workbook.
- `historical_test_predictions.csv` and `latest_month_demo_predictions.csv` — supporting evaluation/display data.
- `requirements.txt` — Python dependencies.
- `run_app.bat` — Windows launch helper.

The August and September source PDFs are intentionally **not preloaded**. Upload the copies from your computer in the app so the workflow demonstrates manual PDF ingestion.

## Setup (Windows / VS Code)

1. Extract this ZIP to a normal folder.
2. Open that folder in VS Code.
3. Open Terminal in that folder.
4. Run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Alternatively, double-click `run_app.bat` after installing the requirements.

## Upload August and September 2026 reports

1. In the app, open **Update Data**.
2. Select both PDFs together:
   - `PR_No125of2026_0.pdf` — August 2026 report.
   - `PR_No140of2026_0.pdf` — September 2026 report.
3. The app reads report months and sorts the PDFs chronologically, even if selected in the opposite order.
4. Review the extraction summary and month-to-month continuity checks.
5. Click **Validate and append** only after all checks pass.
6. The dataset will then run through September 2026 (22 circles × 2 added months = 44 new observations).
7. Go to **Model Selection & Evaluation**. Compare algorithms, select a classifier and regressor, then click **Train and deploy for M+1, M+2 and M+3**.
8. Return to the overview or map to inspect the resulting forecasts.

## Forecast month logic

The forecast month is derived from the latest accepted input month:

- July 2026 inputs → August 2026 (M+1)
- September 2026 inputs → October 2026 (M+1), November 2026 (M+2), and December 2026 (M+3), after the direct-horizon models have been trained.

M+2 and M+3 use separately trained direct-horizon models. Their performance is shown separately; they should not be assumed to be as reliable as M+1.

## Important safeguards

- Uploading PDFs only stages and validates data. It does not silently overwrite the workbook or automatically retrain models.
- The app will not fill missing subscriber months with invented values. If a month is missing, upload the report for that month before a later month.
- The TRAI MNP figure is an LSA-level total number of porting requests; it is not a VI-only port-out count.
- Map points are representative circle-selection markers, not official telecom-circle boundary polygons.
- Model predictions are analyst decision-support outputs, not guarantees or automatic budget allocations.
- Keep a copy of the project folder before making a major data update.
