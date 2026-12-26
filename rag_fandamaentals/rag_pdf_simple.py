import streamlit as st
import chromadb
from chromadb.utils import embedding_functions
from openai import OpenAI
import os
from dotenv import load_dotenv
import PyPDF2
import uuid
from chromadb.api.types import EmbeddingFunction, Documents, Embeddings


load_dotenv()

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

class SimpleModelSelector:
    def __init__(self):
        # Available chat (LLM) models — all served through the OpenCode gateway
        default_llm = os.getenv("OPENCODE_MODEL", "deepseek-v4.1-flash")
        self.llm_models = {
            default_llm: default_llm,
        }

        # Available embedding models with their dimensions (OpenCode gateway)
        self.embedding_models = {
            "text-embedding-3-small": {
                "name": "OpenAI Embeddings (small)",
                "dimensions": 1536,
                "model_name": "text-embedding-3-small",
            },
            "qwen3-embedding-8b": {
                "name": "Qwen3 Embedding 8B",
                "dimensions": 4096,
                "model_name": "qwen3-embedding-8b",
            },
            "gemini-embedding-2": {
                "name": "Gemini Embedding 2",
                "dimensions": 3072,
                "model_name": "gemini-embedding-2",
            },
        }

    def select_models(self):
        llm_choice = st.sidebar.radio(
            "Choose LLM model:",
            options=list(self.llm_models.keys()),
        )

        embedding_choice = st.sidebar.radio(
            "Choose embedding model:",
            options=list(self.embedding_models.keys()),
            format_func=lambda key: (
                f"{self.embedding_models[key]['name']} "
                f"({self.embedding_models[key]['dimensions']} dims)"
            ),
        )

        return self.llm_models[llm_choice], embedding_choice


class SimplePDFProcessor:
    """Handle PDF processing and chunking"""

    def __init__(self, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def read_pdf(self, pdf_file):
        """Read PDF and extract text"""
        reader = PyPDF2.PdfReader(pdf_file)
        text = ""
        for page in reader.pages:
            text += (page.extract_text() or "") + "\n"
        return text

    def create_chunks(self, text, pdf_file):
        """Split text into chunks"""
        chunks = []
        start = 0

        while start < len(text):
            # Include overlap from the previous chunk (never go below 0)
            overlap_start = max(0, start - self.chunk_overlap) if start > 0 else 0
            end = min(len(text), start + self.chunk_size)

            # Get chunk
            chunk = text[overlap_start:end]

            # Try to break at sentence end (only if it moves forward)
            if end < len(text):
                last_period = chunk.rfind(".")
                if last_period != -1:
                    new_end = overlap_start + last_period + 1
                    if new_end > start:
                        chunk = chunk[: last_period + 1]
                        end = new_end

            # Safety: always advance so we can never loop forever
            if end <= start:
                end = start + 1

            chunks.append(
                {
                    "id": str(uuid.uuid4()),
                    "text": chunk,
                    "metadata": {"source": pdf_file.name},
                }
            )

            start = end

        return chunks


class OpenCodeEmbeddingFunction(EmbeddingFunction):
    """Embedding function backed by the OpenCode gateway."""

    def __init__(self, model_name="text-embedding-3-small"):
        self.model_name = model_name
        self.client = OpenAI(
            api_key=os.getenv("OPENCODE_API_KEY"),
            base_url=os.getenv("OPENCODE_BASE_URL"),
            default_headers={
                "x-opencode-session": os.getenv("OPENCODE_SESSION") or str(uuid.uuid4()),
                "User-Agent": "llm-course/1.0",
            },
        )

    def __call__(self, input: Documents) -> Embeddings:
        response = self.client.embeddings.create(
            model=self.model_name,
            input=list(input),
        )
        return [item.embedding for item in response.data]


class SimpleRAGSystem:
    """Simple RAG implementation (OpenCode Gateway + Chroma)"""

    def __init__(self, embedding_model="text-embedding-3-small", llm_model=None):
        # Accept either the selector key (str) or the selector dict
        if isinstance(embedding_model, dict):
            embedding_model = embedding_model["model_name"]

        self.embedding_model = embedding_model
        self.llm_model = llm_model or os.getenv("OPENCODE_MODEL", "deepseek-v4.1-flash")

        # Initialize ChromaDB (persistent on disk)
        self.db = chromadb.PersistentClient(path="./chroma_db")

        # Setup embedding function based on model
        self.setup_embedding_function()

        # Setup LLM
        self.llm = OpenAI(
            api_key=os.getenv("OPENCODE_API_KEY"),
            base_url=os.getenv("OPENCODE_BASE_URL"),
            default_headers={
                "x-opencode-session": os.getenv("OPENCODE_SESSION") or str(uuid.uuid4()),
                "User-Agent": "llm-course/1.0",
            },
        )

        # Setup collection
        self.collection = self.setup_collection()

    def setup_embedding_function(self):
        """Setup the appropriate embedding function"""
        try:
            self.embedding_fn = OpenCodeEmbeddingFunction(self.embedding_model)
        except Exception as e:
            st.error(f"Error setting up embedding function: {str(e)}")
            raise e

    def setup_collection(self):
        """Setup collection with proper dimension handling"""
        collection_name = f"documents_{self.embedding_model}"

        try:
            return self.db.get_or_create_collection(
                name=collection_name,
                embedding_function=self.embedding_fn,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as e:
            st.error(f"Error setting up collection: {str(e)}")
            raise e

    def add_documents(self, documents):
        """Add document chunks to the collection"""
        try:
            if not documents:
                raise ValueError("No documents to add")

            self.collection.add(
                ids=[doc["id"] for doc in documents],
                documents=[doc["text"] for doc in documents],
                metadatas=[doc["metadata"] for doc in documents],
            )
            return len(documents)
        except Exception as e:
            st.error(f"Error adding documents: {str(e)}")
            return 0

    def query_documents(self, query, n_results=3):
        """Query the vector store for relevant document chunks"""
        try:
            # Ensure collection exists
            if not self.collection:
                raise ValueError("No collection available")

            results = self.collection.query(
                query_texts=[query],
                n_results=n_results,
            )
            return results
        except Exception as e:
            st.error(f"Error querying documents: {str(e)}")
            return None

    def generate_response(self, query, context):
        """Generate response using LLM"""
        try:
            prompt = f"""
Based on the following context, please answer the question.
If you can't find the answer in the context, say so.

Context: {context}

Question: {query}

Answer:
"""

            response = self.llm.chat.completions.create(
                model=self.llm_model,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": prompt},
                ],
            )

            return response.choices[0].message.content or ""
        except Exception as e:
            st.error(f"Error generating response: {str(e)}")
            return None

    def get_embedding_info(self):
        """Get information about current embedding model"""
        model_selector = SimpleModelSelector()
        model_info = model_selector.embedding_models[self.embedding_model]
        return {
            "name": model_info["name"],
            "dimensions": model_info["dimensions"],
            "model": self.embedding_model,
        }


def main():
    st.set_page_config(page_title="Simple PDF RAG", page_icon="📚")

    # ---------------- Sidebar: model selection ----------------
    st.sidebar.title("📚 Model Selection")

    selector = SimpleModelSelector()
    llm_model, embedding_model = selector.select_models()

    # Track state across Streamlit reruns
    if "current_embedding_model" not in st.session_state:
        st.session_state.current_embedding_model = None
    if "rag_system" not in st.session_state:
        st.session_state.rag_system = None
    if "processed_file_key" not in st.session_state:
        st.session_state.processed_file_key = None

    # Detect embedding model change
    embedding_changed = (
        st.session_state.current_embedding_model is not None
        and st.session_state.current_embedding_model != embedding_model
    )

    if embedding_changed:
        st.warning("Embedding model changed. Please re-upload your documents.")
        st.session_state.rag_system = None
        st.session_state.processed_file_key = None

    st.session_state.current_embedding_model = embedding_model

    # Create the RAG system (once per embedding model)
    if st.session_state.rag_system is None:
        st.session_state.rag_system = SimpleRAGSystem(
            embedding_model=embedding_model,
            llm_model=llm_model,
        )
        st.success(f"Created new collection for {embedding_model} embeddings")
    else:
        # keep the LLM choice up to date without rebuilding the collection
        st.session_state.rag_system.llm_model = llm_model

    rag = st.session_state.rag_system

    # Sidebar: current embedding model info
    st.sidebar.markdown("### Current Embedding Model:")
    info = rag.get_embedding_info()
    st.sidebar.markdown(
        f"- **Name:** {info['name']}\n"
        f"- **Dimensions:** {info['dimensions']}\n"
        f"- **Model:** {info['model']}"
    )

    # ---------------- Upload PDF ----------------
    st.subheader("Upload PDF")
    uploaded_file = st.file_uploader(
        "Upload PDF",
        type=["pdf"],
        label_visibility="collapsed",
        key=f"uploader_{embedding_model}",
    )

    if uploaded_file is None:
        st.info("👆 Please upload a PDF document to get started!")
        return

    processor = SimplePDFProcessor()

    # Process the file only once (not on every Streamlit rerun)
    file_key = (embedding_model, uploaded_file.name, uploaded_file.size)
    if st.session_state.processed_file_key != file_key:
        with st.spinner("Processing PDF..."):
            text = processor.read_pdf(uploaded_file)

            if not text.strip():
                st.error("No text extracted from this PDF (it may be a scanned PDF).")
                return

            chunks = processor.create_chunks(text, uploaded_file)
            added = rag.add_documents(chunks)
            st.session_state.processed_file_key = file_key

        st.success(f"Processed '{uploaded_file.name}' into {added} chunks ✅")

    # ---------------- Query documents ----------------
    st.subheader("Query Your Documents")
    query = st.text_input("Ask a question about your document...")

    if query:
        with st.spinner("Searching and generating answer..."):
            results = rag.query_documents(query, n_results=3)

            if results and results.get("documents") and results["documents"][0]:
                context = "\n\n".join(results["documents"][0])

                with st.expander("Show retrieved context"):
                    for i, doc in enumerate(results["documents"][0], start=1):
                        st.markdown(f"**Chunk {i}:** {doc}")

                answer = rag.generate_response(query, context)
                st.markdown("### Answer:")
                st.write(answer)
            else:
                st.error("No relevant documents found.")


if __name__ == "__main__":
    main()