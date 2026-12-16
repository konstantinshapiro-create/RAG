# RAG Assistant

A small web app for asking questions about a PDF. Load a PDF, ask questions in a chat, then clear it and load the next one.

- **Scanned pages work too.** Pages with no text layer (scans, or text drawn as shapes) are turned into images and transcribed by an OpenAI vision model before indexing.
- **Answers cite their pages.** Each answer ends with the pages it was drawn from.
- **One PDF at a time.** Loading a new PDF or clicking **Clear** removes the previous one, so documents never mix.

Built with [Gradio](https://www.gradio.app/), [LangChain](https://www.langchain.com/), [Chroma](https://www.trychroma.com/) and OpenAI (`gpt-4o-mini` and OpenAI embeddings).

## Setup

Requires Python 3.12 and an OpenAI API key.

```bash
git clone https://github.com/konstantinshapiro-create/RAG
cd RAG
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

Create a file named `.env` in the `RAG` folder containing your key:

```
OPENAI_API_KEY=sk-...
```

`.env` is listed in `.gitignore`, so it won't be committed.

## Run

```bash
python RagAssistant.py
```

Then open the address it prints, usually http://127.0.0.1:7860. Press `Ctrl+C` to stop it.

## Deploy to Render

Create a **Web Service** from this repository with:

| Setting | Value |
|---|---|
| Build command | `pip install -r requirements.txt` |
| Start command | `python RagAssistant.py` |
| Environment variable | `OPENAI_API_KEY` = your key |

The app listens on `0.0.0.0` and the `PORT` Render provides whenever `PORT` is set. The `.python-version` file makes Render use Python 3.12.

Note that the app keeps the loaded PDF in memory and serves everyone from the same state: if two people use the deployed app at once, they share one loaded PDF. Render's smallest instance types have little memory, which may be tight for large PDFs.

## Use

1. Upload a PDF and click **Load PDF**. The status box shows the pages, characters and chunks it indexed, and how many pages needed OCR.
2. Ask questions in the chat.
3. Click **Clear (start next PDF)** to remove the PDF and the chat, then upload the next one.

## Cost and privacy

The PDF's text is sent to OpenAI to create embeddings and to answer questions. Pages without a text layer are also sent as images for OCR, each time the PDF is loaded. With `gpt-4o-mini`, a 40-page document with scanned pages costs a few cents to load.

## How it works

1. `pypdf` extracts the text of each page.
2. Pages with fewer than 50 characters are rendered with `pypdfium2` and transcribed by `gpt-4o-mini`.
3. The text is split into 1,000-character chunks and stored in an in-memory Chroma collection.
4. Each question retrieves the 8 most relevant chunks, and `gpt-4o-mini` answers from them.
