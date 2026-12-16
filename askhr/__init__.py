"""AskHR - Enterprise HR policy assistant built on hybrid RAG (BM25 + FAISS + Gemini)."""
import warnings

# langchain-community is being sunset upstream; the FAISS integration still works.
warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"langchain.*")
warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"ragas.*")

__version__ = "1.0.0"
