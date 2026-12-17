# Pakistan Food Composition RAG

Chat with the *Food Composition Table for Pakistan (Revised 2001)*.
Stack: Python, Groq, FAISS, fastembed, Gradio. Runs on Colab and Render free plans.

## How it works
1. The PDF is a scan, so Groq's vision model reads it once and saves `ocr_data.json`.
2. On every startup the app builds embeddings and a FAISS index from that file.
3. Highest/lowest questions are also sorted in Python.

## Step 1: Run in Google Colab (creates ocr_data.json)
Get a free key at https://console.groq.com/keys. In Colab, upload `app.py`,
`requirements.txt` and the PDF, then run:

```python
!pip install -q -r requirements.txt
import os
from getpass import getpass
os.environ["GROQ_API_KEY"] = getpass("Groq key: ")
!python app.py
```

The first run can take 30 minutes or more because of free-tier limits. If the daily
limit stops it, keep `ocr_data.json` and run again later; it resumes.
Open the `gradio.live` link to test. Then download the file:

```python
from google.colab import files
files.download("ocr_data.json")
```

**Check it:** the log should say 198 foods. Compare some values with the PDF, as OCR
can misread digits. You can correct `ocr_data.json` by hand.

## Step 2: Upload to GitHub (web UI)
New repository → **Add file → Upload files** → add `app.py`, `requirements.txt`,
`readme.md`, `ocr_data.json` and the PDF → **Commit changes**.
Never upload your API key.

## Step 3: Deploy on Render
**New → Web Service** → connect the repository.

| Setting | Value |
|---|---|
| Runtime | Python 3 |
| Build command | `pip install -r requirements.txt` |
| Start command | `python app.py` |
| Instance type | Free |
| Env var `GROQ_API_KEY` | your key |
| Env var `PYTHON_VERSION` | `3.11.11` |

## Notes
- A free Render service sleeps when idle, so the first visit afterwards is slow.
- If a Groq model is retired, set `CHAT_MODEL` or `VISION_MODEL` to a current one.
- Some printed values look unusual (for example, lady finger vitamin A). The app
  reports the table as printed. This is not medical advice.
