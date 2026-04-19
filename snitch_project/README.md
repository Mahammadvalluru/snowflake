# Snitch Forecast Project

## Run the statistics frontend

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Start the dashboard:
   ```bash
   streamlit run streamlit_app.py
   ```

The dashboard reads pre-generated CSV files from `outputs/`.  
If they are missing, run the pipeline first:

```bash
python run_all.py
```
