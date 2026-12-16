r"""
RagAssistant.py - PDF question-answering app (standalone version of RAGApp.ipynb).

Load one PDF, ask questions about it, click Clear, then load the next PDF.
Pages without a text layer (scans, or text drawn as shapes) are OCR'd with an OpenAI vision model.

Run from the agents folder:
    .venv\Scripts\python.exe MyProjects\RagAssistant.py
Needs OPENAI_API_KEY in agents\.env (or in the environment).
"""
import os
import io
import uuid
import base64
import pypdfium2 as pdfium
import gradio as ui
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.messages import HumanMessage

load_dotenv(override=True)   # reads OPENAI_API_KEY from the nearest .env

# Global state: the one PDF that is currently loaded
vector_store = None
rag_chain = None
current_file = None
embeddings = None   # created on first use, so the app can start even if the key is missing
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
MIN_PAGE_CHARS = 50   # pages with less text than this get OCR'd
OCR_CONCURRENCY = 5   # pages sent to the vision model at the same time (lower it if you hit OpenAI rate limits)

OCR_PROMPT = (
    "This is one page of a scanned document. Transcribe ALL text on the page exactly as written, "
    "including every number, date and dollar amount. Render tables as Markdown tables. "
    "Output only the transcription, with no comments."
)

def ocr_pages(pdf_path, page_numbers, progress=None):
    """Renders the given pages (0-based) to images and transcribes them with a vision model."""
    pdf = pdfium.PdfDocument(pdf_path)
    messages = []
    for n in page_numbers:
        image = pdf[n].render(scale=2).to_pil().convert("RGB")   # ~144 dpi
        image.thumbnail((2000, 2000))
        buf = io.BytesIO()
        image.save(buf, "JPEG", quality=85)
        b64 = base64.b64encode(buf.getvalue()).decode()
        messages.append([HumanMessage(content=[
            {"type": "text", "text": OCR_PROMPT},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "high"}},
        ])])
    pdf.close()
    if progress:
        progress(0.3, desc=f"Running OCR on {len(page_numbers)} pages...")
    vision_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    results = vision_llm.batch(messages, config={"max_concurrency": OCR_CONCURRENCY}, return_exceptions=True)
    errors = [r for r in results if isinstance(r, Exception)]
    if errors:
        raise RuntimeError(f"OCR failed on {len(errors)} of {len(results)} pages: {errors[0]}")
    texts = []
    for r in results:
        text = r.content.strip()
        text = text.removeprefix("```markdown").removeprefix("```").removesuffix("```").strip()
        if text.lower().startswith(("i'm sorry", "i can't", "i cannot")):
            text = ""   # model declined (e.g. page is just a logo/signature)
        texts.append(text)
    return texts

def load_pdf_with_ocr(pdf_path, progress=None):
    """Loads one PDF (one Document per page) and OCRs pages that have no real text layer."""
    file_name = os.path.basename(pdf_path)
    docs = PyPDFLoader(pdf_path).load()
    empty_pages = [i for i, d in enumerate(docs) if len(d.page_content.strip()) < MIN_PAGE_CHARS]
    ocr_count = 0
    if empty_pages:
        for i, text in zip(empty_pages, ocr_pages(pdf_path, empty_pages, progress)):
            if text:
                docs[i].page_content = text
                docs[i].metadata["ocr"] = True
                ocr_count += 1
    for d in docs:
        d.metadata["source_file"] = file_name
    return docs, ocr_count, len(empty_pages)

def build_rag_chain():
    """Builds the retrieval + answer chain over the currently loaded PDF."""
    retriever = vector_store.as_retriever(search_kwargs={"k": 8})
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    system_prompt = (
        "You are an assistant for question-answering tasks. "
        "Use the following pieces of retrieved context to answer the question. "
        "If you don't know the answer, say that you don't know.\n\n"
        "{context}"
    )
    prompt = ChatPromptTemplate.from_messages([("system", system_prompt), ("human", "{input}")])
    document_prompt = PromptTemplate.from_template("[page {page_label}]\n{page_content}")
    qa_chain = create_stuff_documents_chain(llm, prompt, document_prompt=document_prompt)
    return create_retrieval_chain(retriever, qa_chain)

def unload_pdf():
    """Forgets the currently loaded PDF."""
    global vector_store, rag_chain, current_file
    if vector_store is not None:
        vector_store.delete_collection()
    vector_store, rag_chain, current_file = None, None, None

def process_pdf(file, progress=ui.Progress()):
    """Loads one PDF (replacing any previous one) and prepares it for questions."""
    global vector_store, rag_chain, current_file, embeddings
    
    if file is None:
        return "⚠️ Please upload a PDF file first."
    if not os.getenv("OPENAI_API_KEY"):
        return "❌ OPENAI_API_KEY is not set. Add it to .env (locally) or to the service's environment variables (Render)."
    
    pdf_path = getattr(file, "name", file)
    file_name = os.path.basename(pdf_path)
    try:
        unload_pdf()
        progress(0.05, desc=f"Reading {file_name}...")
        docs, ocr_count, empty_count = load_pdf_with_ocr(pdf_path)
        splits = text_splitter.split_documents(docs)
        total_chars = sum(len(d.page_content.strip()) for d in docs)
        if not splits:
            return f"❌ No text could be extracted from '{file_name}' ({len(docs)} pages), even with OCR."
        
        progress(0.8, desc="Indexing...")
        if embeddings is None:
            embeddings = OpenAIEmbeddings()
        vector_store = Chroma.from_documents(documents=splits, embedding=embeddings,
                                             collection_name=f"pdf_{uuid.uuid4().hex}")
        rag_chain = build_rag_chain()
        current_file = file_name
        
        ocr_note = f" (OCR on {ocr_count} of {empty_count} image-only pages)" if empty_count else ""
        return (f"✅ Loaded '{file_name}': {len(docs)} pages{ocr_note}, "
                f"{total_chars:,} characters, {len(splits)} chunks. You can now ask questions!")
    except Exception as e:
        unload_pdf()
        return f"❌ Error processing '{file_name}': {e}"

def clear_pdf():
    """Clears the loaded PDF, the upload box and the chat, ready for the next PDF."""
    unload_pdf()
    return None, "🗑️ Cleared. Upload the next PDF.", [], [], []

def answer_question(question, history):
    """Answers a question about the currently loaded PDF and lists the pages used."""
    if rag_chain is None:
        return "⚠️ Please upload and load a PDF first."
    if not question.strip():
        return "⚠️ Please enter a valid question."
    try:
        response = rag_chain.invoke({"input": question})
        pages = sorted({d.metadata.get("page", 0) + 1 for d in response["context"]})
        return f"{response['answer']}\n\n*Source: {current_file}, pages {', '.join(map(str, pages))}*"
    except Exception as e:
        return f"❌ Error generating answer: {str(e)}"

# Define the Gradio Interface
with ui.Blocks() as demo:
    ui.Markdown("# 📄 PDF RAG Assistant")
    ui.Markdown("Upload a PDF and load it, then ask questions about it. "
                "When you're done, click **Clear** and upload the next PDF.")
    
    with ui.Row():
        with ui.Column(scale=1):
            pdf_input = ui.File(label="Step 1: Upload PDF", file_types=[".pdf"])
            process_btn = ui.Button("Load PDF", variant="primary")
            clear_btn = ui.Button("Clear (start next PDF)", variant="stop")
            status_output = ui.Textbox(label="Status", interactive=False, lines=2)
            
        with ui.Column(scale=2):
            chat = ui.ChatInterface(
                fn=answer_question,
                multimodal=False,
                textbox=ui.Textbox(placeholder="Step 2: Ask something about the PDF...", container=False, scale=7)
            )

    process_btn.click(fn=process_pdf, inputs=[pdf_input], outputs=[status_output])
    clear_btn.click(fn=clear_pdf, inputs=None,
                    outputs=[pdf_input, status_output, chat.chatbot, chat.chatbot_state, chat.chatbot_value])

if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("WARNING: OPENAI_API_KEY is not set - the app will start, but loading a PDF will fail until it is.")
    # Hosting platforms such as Render set PORT and need the app reachable from outside (0.0.0.0).
    # Locally, PORT is unset, so the app stays private on 127.0.0.1:7860.
    port = os.getenv("PORT")
    demo.launch(
        server_name="0.0.0.0" if port else "127.0.0.1",
        server_port=int(port) if port else 7860,
        theme=ui.themes.Soft(),
    )
