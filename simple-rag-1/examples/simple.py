import sys
import os

# Ensure project root is in PYTHONPATH so "rag" imports work
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import fitz  # PyMuPDF

from rag.llm import OllamaLLM
from rag.pipeline import Answer, SimpleRAGPipeline
from rag.rerank import CrossEncoderRerank
from rag.retrieval import BM25Retrieval
from rag.text_utils import text2chunk


# ---------- PDF READER (PyMuPDF version) ----------
def read_pdf_pymupdf(pdf_path: str) -> str:
    """Reads a PDF and returns all extracted text using PyMuPDF."""
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    return text


# ---------- MAIN WORKFLOW ----------
sample_pdf = r"E:\Nov2025\Fundamentals-of-aerodynamics-6-Edition.pdf"

print("Reading PDF...")
text = read_pdf_pymupdf(sample_pdf)

chunks = text2chunk(text, chunk_size=200, overlap=50)
print(f"Number of chunks: {len(chunks)}")

retrieval = BM25Retrieval(documents=chunks)
llm = OllamaLLM(model_name="llama3")
rerank = CrossEncoderRerank(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")

pipeline = SimpleRAGPipeline(retrieval=retrieval, llm=llm, rerank=rerank)


def run(query: str) -> Answer:
    return pipeline.run(query)


if __name__ == "__main__":
    query = "What can Ollama do?"
    print("Sample query:", query)

    response: Answer = pipeline.run(query)
    print(response.answer)

    print("Now, please ask your own questions!")
    while True:
        query = input("Your question: ")
        response: Answer = run(query)
        print(response.answer)
        print()
