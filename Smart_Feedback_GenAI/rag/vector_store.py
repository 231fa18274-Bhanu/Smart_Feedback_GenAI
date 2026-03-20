from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
import tempfile

# Load embedding model only once
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

def create_vector_store(uploaded_file):

    # Save uploaded PDF temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        file_path = tmp.name

    # Extract text from PDF
    loader = PyPDFLoader(file_path)
    docs = loader.load()

    # Limit pages for faster processing
    docs = docs[:5]

    # Create vector database
    vector_db = FAISS.from_documents(docs, embedding_model)

    return vector_db