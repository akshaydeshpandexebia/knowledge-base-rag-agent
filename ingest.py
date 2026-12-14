# -------------------------------------------------
# IMPORT REQUIRED LIBRARIES
# -------------------------------------------------

# Used to generate deterministic chunk IDs.
import hashlib

# Used to process PDF, TXT and Markdown files.
from pathlib import Path

# Used to extract text from PDF files.
from langchain_community.document_loaders import PyPDFLoader

# Used to create LangChain Document objects from text files.
from langchain_core.documents import Document

# Used to split large documents into smaller chunks.
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Used to generate local embeddings.
from langchain_huggingface import HuggingFaceEmbeddings

# Used as our persistent vector database.
from langchain_chroma import Chroma

# Import centralized application configuration.
from config import (
    DOCUMENTS_DIR,
    VECTOR_STORE_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP
)


# -------------------------------------------------
# STEP 1: INITIALIZE EMBEDDING MODEL
# -------------------------------------------------

# Hugging Face downloads this model during its first initialization if it is not already present.
# It runs locally and converts text into vectors.
# The same embedding model MUST be used during ingestion and question retrieval.

# Load the HuggingFace embedding model specified in config.py.
# This model converts text into numerical vectors (embeddings) so that ChromaDB can perform semantic similarity searches.
# model_kwargs:
# Specifies that the embedding model should run on CPU.
# encode_kwargs:
# normalize_embeddings=True converts vectors into unit-length
# vectors, which helps maintain consistent similarity calculations.

embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL,
    model_kwargs={
        "device": "cpu"
    },
    encode_kwargs={
        "normalize_embeddings": True
    }
)


# -------------------------------------------------
# STEP 2: INITIALIZE CHROMADB
# -------------------------------------------------

# Connect to our local persistent ChromaDB.
# If the database already exists, it is reopened. Otherwise, a new collection is created.

vector_store = Chroma(                  #Chroma class provided by LangChain's Chroma integration
    collection_name=COLLECTION_NAME,    #specific collection(like DB table) containing document embeddings.
    embedding_function=embeddings,  # Connects ChromaDB with our HuggingFace embedding model, Whenever documents are added, their text is converted into numerical vectors using this model.
    persist_directory=str(VECTOR_STORE_DIR),    #local folder where ChromaDB stores its data.

    # Use cosine distance for semantic similarity.
    collection_metadata={
        "hnsw:space": "cosine"      # Configures the vector similarity calculation to use cosine distance.
    },

    # Convert cosine distance into similarity score.
    # Cosine distance = 1 - cosine similarity.
    relevance_score_fn=lambda distance: 1 - distance
)


# -------------------------------------------------
# STEP 3: LOAD DOCUMENTS
# -------------------------------------------------

def load_documents():

    """
    Reads supported files from the documents folder.

    Supported formats:
    - PDF
    - TXT
    - Markdown

    Returns a list of LangChain Document objects.
    """

    # Store all successfully extracted documents.
    documents = []

    # Store the filenames of documents that failed to load.
    failed_sources = set()

    # Recursively find files in the documents folder.
    for file_path in sorted(DOCUMENTS_DIR.rglob("*")):  #iterates over each returned path

        # Ignore folders as rglob("*") returns both files and folders.
        if not file_path.is_file():
            continue

        # Identify file extension using suffix.
        extension = file_path.suffix.lower()

        # Store relative path for readable citations.
        source_name = file_path.relative_to(    #Relative path from DOCUMENTS_DIR- leave_policy.pdf
            DOCUMENTS_DIR
        ).as_posix()        #convert to POSIX-style path using forward slashes

        # -----------------------------------------
        # Handle PDF files
        # -----------------------------------------

        if extension == ".pdf":

            # PyPDFLoader extracts PDF text page by page.
            # loader = PyPDFLoader(str(file_path))
            # loaded_docs = loader.load()
            try:

                # Initialize the PDF loader.
                loader = PyPDFLoader(str(file_path))

                # Extract text from the PDF.
                loaded_docs = loader.load()

                # Check whether any text was extracted.
                if not loaded_docs or not any(
                    document.page_content.strip()
                    for document in loaded_docs
                ):

                    print(
                        f"WARNING: No extractable text found: {source_name}"
                    )

                    failed_sources.add(source_name)

                    continue

            except Exception as error:

                # Record the failed document.
                failed_sources.add(source_name)

                # Display a readable error in the terminal.
                print(
                    f"WARNING: Unable to process PDF: {source_name}"
                )

                # Display the actual error for debugging.
                print(f"Reason: {error}")

                # Continue processing the remaining files.
                continue

        # -----------------------------------------
        # Handle TXT and Markdown files
        # -----------------------------------------

        elif extension in [".txt", ".md"]:

            # Read text files using UTF-8 encoding.
            # errors="replace" avoids crashing on
            # occasional invalid characters.
            text = file_path.read_text(
                encoding="utf-8",
                errors="replace"    #replaces invalid character sequences with the Unicode replacement character rather than stopping execution.
            )

            # Convert extracted text into a
            # LangChain Document object.
            loaded_docs = [
                Document(page_content=text)
            ]
            #loaded_docs = [
            #Document(page_content="Entire TXT file content")
            #]

        # -----------------------------------------
        # Ignore unsupported file formats
        # -----------------------------------------

        else:
            print(
                f"Skipping unsupported file: {source_name}"
            )
            continue

        # -----------------------------------------
        # Add source metadata
        # -----------------------------------------

        for document in loaded_docs:

            # Store the original filename.
            document.metadata["source"] = source_name

            # Preserve PDF page information.
            # PyPDFLoader normally uses zero-based pages.
            if "page" in document.metadata:
                document.metadata["page"] += 1

        # Add extracted documents to master list.
        documents.extend(loaded_docs)

        print(f"Loaded: {source_name}")

    return documents, failed_sources


# -------------------------------------------------
# STEP 4: SPLIT DOCUMENTS INTO CHUNKS
# -------------------------------------------------

def split_documents(documents):

    """
    Splits large documents into smaller chunks.

    Chunk size: 900 characters
    Chunk overlap: 150 characters

    Original metadata is preserved in each chunk.
    """

    # Initialize the text splitter that breaks large documents into smaller, manageable text chunks.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,   # Maximum chunk length.

        # Preserve contextual overlap/ how many characters from the previous chunk should be repeated in the next chunk.
        chunk_overlap=CHUNK_OVERLAP,

        # Split using paragraphs, lines and sentences before falling back to smaller separators.
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ]
    )

    # Split all loaded documents.
    chunks = splitter.split_documents(documents)

    print(f"\nTotal chunks created: {len(chunks)}")

    return chunks


# -------------------------------------------------
# STEP 5: GENERATE DETERMINISTIC CHUNK IDS
# -------------------------------------------------

def generate_chunk_id(document, chunk_index):

    """
    Creates a unique and repeatable ID for a chunk.

    ID is based on:
    - Source filename
    - Chunk index
    - Chunk content

    This helps identify chunks consistently across multiple ingestion executions.
    """

    # Extract the original source filename from document metadata.
    # This helps uniquely identify which document the chunk belongs to.
    source = document.metadata["source"]

    # Extract the actual text content of the current chunk.
    # This content will be included in the hash calculation to distinguish chunks containing different information.
    content = document.page_content

    # Create a unique string using source, chunk position and actual content.
    unique_value = (
        f"{source}|{chunk_index}|{content}"
    )

    # Generate a SHA-256 hash of the unique chunk identifier.
    # SHA-256 produces a fixed-length hexadecimal string.
    # The same input always generates the same hash.
    # This provides deterministic IDs that ChromaDB can use to identify individual document chunks.
    return hashlib.sha256(
        unique_value.encode("utf-8")    #SHA-256 operates on bytes, not directly on Python strings.
    ).hexdigest()       #converts the resulting SHA-256 hash into a hexadecimal string


# -------------------------------------------------
# STEP 6: INGEST DOCUMENTS INTO CHROMADB
# -------------------------------------------------

def ingest_documents():

    """
    Main ingestion function.

    Performs:
    1. Document loading.
    2. Chunking.
    3. Existing vector cleanup.
    4. Embedding generation.
    5. ChromaDB storage.
    """

    print("\nStarting document ingestion...")

    # Load original documents.
    documents, failed_sources = load_documents()

    if not documents:

        print("No supported documents found.")

        # Do not accidentally clear an existing database
        # when the document folder is empty.
        return

    # Split documents into chunks.
    chunks = split_documents(documents)

    # -------------------------------------------------
    # DEBUG: DISPLAY GENERATED CHUNKS
    # -------------------------------------------------

    print("\n========== GENERATED CHUNKS ==========")

    for index, chunk in enumerate(chunks, start=1):

        print(f"\nChunk Number: {index}")

        # Display original document filename.
        print(f"Source: {chunk.metadata.get('source')}")

        # Display PDF page number, if available.
        print(f"Page: {chunk.metadata.get('page', 'N/A')}")

        # Display actual chunk content.
        print(f"Content: {chunk.page_content}")

        print("--------------------------------------")

    # Group chunks by their original source file.
    # Create an empty dictionary to organize chunks by source filename.
    # This grouping allows us to independently manage each document.
    # For example, we can delete and replace chunks belonging to
    # one PDF without affecting chunks belonging to other documents.
    chunks_by_source = {}

    # Iterate through all generated chunks and identify
    # the original document from which each chunk originated.
    # Store each chunk under its corresponding source filename.    
    for chunk in chunks:

        source = chunk.metadata["source"]

        chunks_by_source.setdefault(
            source, []
        ).append(chunk)

    # ---------------------------------------------
    # STEP 6A: IDENTIFY EXISTING SOURCES
    # ---------------------------------------------

    # Fetch existing vector IDs and metadata.
    # Retrieve the existing records from ChromaDB.
    # include=["metadatas"]:
    # Requests the metadata associated with each stored vector.
    # The metadata contains the original source filename,
    # which helps us identify previously indexed documents.
    # This information is required to detect deleted documents
    # and replace outdated chunks during subsequent ingestion runs.    
    existing_data = vector_store.get(
        include=["metadatas"]       #requests metadata to identify which chunks belong to which document.
    )

    # Extract the unique IDs of all previously stored chunks.
    # These IDs will be used to identify and delete outdated vectors from ChromaDB.
    existing_ids = existing_data["ids"]

    # Extract metadata associated with each existing vector ID.
    # The metadata and IDs maintain corresponding positions,
    # allowing us to identify the source document for each vector.
    existing_metadatas = existing_data["metadatas"]

    # Identify all previously indexed source files.
    existing_sources = {
        metadata["source"]
        for metadata in existing_metadatas
    }

    # Identify all source documents currently present in the
    # documents folder and successfully processed during ingestion.
    # Comparing current_sources with existing_sources helps
    # identify documents that have been added, modified or deleted.
    current_sources = set(chunks_by_source.keys())

    # Also include documents that failed to load.
    # This prevents their previously indexed vectors from being incorrectly treated as deleted.
    current_sources.update(failed_sources)

    # ---------------------------------------------
    # STEP 6B: REMOVE DELETED DOCUMENTS
    # ---------------------------------------------

    # If a document was removed from the documents
    # folder, remove its old vectors as well.

    deleted_sources = existing_sources - current_sources

# Process each document identified as deleted. 
# Find all its associated vector IDs so that every chunk belonging to that document can be removed.
    for source in deleted_sources:

    # Build a list containing the vector IDs associated with
    # the current deleted source document.
    # zip() combines existing IDs and their corresponding metadata
    # so that we can identify which IDs belong to this source.
        ids_to_delete = [
            doc_id
            for doc_id, metadata in zip(
                existing_ids,
                existing_metadatas
            )
            if metadata["source"] == source
        ]

        if ids_to_delete:

            vector_store.delete(
                ids=ids_to_delete
            )

            print(
                f"Removed deleted document: {source}"
            )

    # ---------------------------------------------
    # STEP 6C: REPLACE EXISTING SOURCE CHUNKS
    # ---------------------------------------------

    # Delete old chunks for each source before inserting its latest chunks.
    # This prevents duplicate chunks when ingest.py is executed repeatedly.

    # Process each currently available source document individually.
    # source: Original filename of the document.
    # source_chunks: All newly generated chunks belonging to that document.
    # Processing documents individually allows us to replace their existing vectors independently.
    for source, source_chunks in chunks_by_source.items():

        # Find previously stored chunks for this source.
        existing_source_ids = [
            doc_id
            for doc_id, metadata in zip(    #combines two or more iterables element by element.
                existing_ids,       #["id_001","id_002","id_003"....]
                existing_metadatas  #[{"source":"employee_policy.pdf","page":1},{"source":"leave_policy.pdf","page":2}]
            )
            #zip function gives- [("id_001", {"source": "employee_policy.pdf", "page": 1})]
            if metadata["source"] == source
        ]

        # Remove old vectors.
        if existing_source_ids:

            vector_store.delete(
                ids=existing_source_ids
            )

        # Generate stable IDs for current chunks.
        chunk_ids = [
            generate_chunk_id(chunk, index)
            for index, chunk in enumerate(source_chunks)
        ]

        # -------------------------------------------------
        # DEBUG: DISPLAY GENERATED CHUNK IDS
        # -------------------------------------------------

        print("\n========== GENERATED CHUNK IDS ==========")

        for index, chunk_id in enumerate(chunk_ids, start=1):

            print(f"Chunk Number: {index}")

            print(f"Chunk ID: {chunk_id}")

            print("-----------------------------------------")

        # Generate embeddings and store chunks.
        # Insert the newly processed chunks into ChromaDB.
        # documents:
        # Contains the actual text chunks along with their metadata.
        #
        # ids:
        # Contains the corresponding unique IDs generated for each chunk.
        #
        # Internally, ChromaDB uses the configured embedding function
        # to convert each chunk into a numerical vector before storage.
        #
        # ChromaDB stores the vectors, original text and metadata
        # in the persistent vector database.
        vector_store.add_documents(
            documents=source_chunks,
            ids=chunk_ids
        )

        print(
            f"Indexed {len(source_chunks)} chunks: {source}"
        )

    # ---------------------------------------------
    # STEP 7: DISPLAY INGESTION SUMMARY
    # ---------------------------------------------

    final_data = vector_store.get()

    print("\n--------------------------------")
    print("DOCUMENT INGESTION COMPLETED")
    print("--------------------------------")

    # Count successfully indexed documents.
    print(
        f"Documents indexed successfully: {len(chunks_by_source)}"
    )

    # Display the number of failed documents.
    print(
        f"Documents failed: {len(failed_sources)}"
    )

    # List the documents that could not be processed.
    if failed_sources:

        print("\nDocuments requiring attention:")

        for source in sorted(failed_sources):
            print(f"- {source}")

    print(
        f"Total chunks in database: {len(final_data['ids'])}"
    )

    print(
        f"Vector database location: {VECTOR_STORE_DIR}"
    )


# -------------------------------------------------
# STEP 8: APPLICATION ENTRY POINT
# -------------------------------------------------

# This ensures ingestion runs only when this file
# is executed directly.
#
# Importing this file from another Python module
# will not automatically start ingestion.

if __name__ == "__main__":

    ingest_documents()
