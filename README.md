# NGX Pro Terminal — Final Build

This is a **single-page** Streamlit app (no `pages/` folder). This avoids the recurring Render error:

> Could not find page: pages/01_ngx_optimizer.py

## Local run

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Render start command

```bash
streamlit run app.py --server.port $PORT --server.address 0.0.0.0
```

## Notes
- TensorFlow is optional. The final build does not use LSTM (to keep deployments stable).
- The app supports multi-sheet XLSX, wide CSV/XLSX, and long format (Date + Ticker/Sector + Price).
