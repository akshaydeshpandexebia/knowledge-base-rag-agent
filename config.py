# Import Path to manage file and folder paths
# in a platform-independent manner.
from pathlib import Path

# Import os to read environment variables.
import os

# Import load_dotenv to load variables
# from our .env file.
from dotenv import load_dotenv


# -------------------------------------------------
# STEP 1: Load environment variables
# -------------------------------------------------

# This loads GROQ_API_KEY and GROQ_MODEL
# from the project's .env file.
load_dotenv()


# -------------------------------------------------
# STEP 2: Define project directory
# -------------------------------------------------

# __file__ represents the current config.py file.
# resolve() provides its absolute path.
# parent gives the project root directory.

BASE_DIR = Path(__file__).resolve().parent


# -------------------------------------------------
# STEP 3: Define document folder
# -------------------------------------------------

# This is where the original PDF, TXT and MD
# documents will be stored.

DOCUMENTS_DIR = BASE_DIR / "documents"


# -------------------------------------------------
# STEP 4: Define vector database location
# -------------------------------------------------

# ChromaDB will persist all embeddings and
# document metadata inside this folder.

VECTOR_STORE_DIR = BASE_DIR / "vector_store"


# -------------------------------------------------
# STEP 5: Define ChromaDB collection name
# -------------------------------------------------

# A collection is similar to a table in a traditional relational database.

COLLECTION_NAME = "knowledge_base"


# -------------------------------------------------
# STEP 6: Configure embedding model
# -------------------------------------------------

# This Hugging Face model converts text into
# numerical vectors.

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# -------------------------------------------------
# STEP 7: Configure document chunking
# -------------------------------------------------

# Maximum size of each document chunk.

CHUNK_SIZE = 900

# Number of overlapping characters between
# consecutive chunks.

CHUNK_OVERLAP = 150


# -------------------------------------------------
# STEP 8: Configure retrieval
# -------------------------------------------------

# Number of relevant chunks retrieved
# for each user question.

TOP_K = 4       #Retrieve the 4 most relevant chunks from ChromaDB.

# Initial relevance threshold.
# This must be calibrated using actual documents
# and representative questions.

MIN_RELEVANCE_SCORE = 0.35


# -------------------------------------------------
# STEP 9: Configure Groq
# -------------------------------------------------

# Read the Groq API key from environment variables.
# The key is optional during application startup
# because ingestion does not require Groq.
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Retrieve configured Groq model.

GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-120b"
)

#print(f"Currently configured Groq model: {GROQ_MODEL}")

# -------------------------------------------------
# STEP 10: Validate essential configuration
# -------------------------------------------------

# Stop application startup if API key is missing.

# if not GROQ_API_KEY:
#     raise ValueError(
#         "GROQ_API_KEY is missing. "
#         "Please configure it in the .env file."
#     )


# -------------------------------------------------
# STEP 11: Create required folders
# -------------------------------------------------

# Create document and vector database folders
# if they don't already exist.

DOCUMENTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

VECTOR_STORE_DIR.mkdir(
    parents=True,
    exist_ok=True
)
