# ==========================================
# STEP 1 - Import Required Libraries
# ==========================================

# Used to access environment variables
import os

# Read PDF files
from pypdf import PdfReader

# Load variables from the .env file
from dotenv import load_dotenv

# OpenAI SDK (Groq)
from openai import OpenAI

# Embedding Model
from sentence_transformers import SentenceTransformer

# Vector Database
from chromadb import PersistentClient


from tkinter import Tk
from tkinter.filedialog import askopenfilename



# ==========================================
# STEP 2 - Load Environment Variables
# ==========================================

load_dotenv()


# ==========================================
# STEP 3 - Create the LLM Client
# ==========================================

llm = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)


# ==========================================
# STEP 4 - Load Embedding Model
# ==========================================

print("Loading embedding model...")

# Load the pretrained embedding model.
# This model converts text into vectors (embeddings).
embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

print("✓ Embedding model loaded!")


# ==========================================
# STEP 5 - Create Vector Database
# ==========================================

print("Creating vector database...")

# Create (or open) a persistent vector database.
# Everything stored here remains even after
# the program closes.
vector_db = PersistentClient(
    path="db"
)

# Create a collection to store our
# document chunks and embeddings.
collection = vector_db.get_or_create_collection(
    name="research_paper"
)

print("✓ Vector database ready!")


# ==========================================
# STEP 6 - Select a PDF
# ==========================================

print("Opening file picker...")

# Hide the empty Tkinter window.
Tk().withdraw()

# Let the user choose a PDF.
pdf_path = askopenfilename(
    title="Select a PDF File",
    filetypes=[("PDF Files", "*.pdf")]
)

# User clicked Cancel.
if not pdf_path:
    print("No PDF selected.")
    exit()

print("Reading PDF...")

reader = PdfReader(pdf_path)

print("✓ PDF loaded successfully!")

total_pages = len(reader.pages)

print(f"Total Pages : {total_pages}")


# ==========================================
# STEP 7 - Extract Text
# ==========================================

document_text = ""

# Read every page of the PDF.
for page in reader.pages:

    page_text = page.extract_text()

    # Ignore pages that contain
    # no extractable text.
    if page_text:

        document_text += page_text + "\n"

print("✓ Text extracted successfully!")

print(f"Total Characters : {len(document_text)}")



"""
==============================================
Current RAG Pipeline
==============================================

PDF
 │
 ▼
Read PDF
 │
 ▼
Extract Text
 │
 ▼
One Large String (document_text)
 │
 ▼
Split into Chunks
 │
 ▼
Chunk 1
Chunk 2
Chunk 3
...

In the next step,
each chunk will be converted
into an embedding (vector).
"""

# ==========================================
# STEP 8 - Split the Document into Chunks
# ==========================================

# Number of characters in each chunk.
CHUNK_SIZE = 500

# Number of overlapping characters.
OVERLAP = 100

# Store all chunks.
chunks = []

# Split the document into overlapping chunks.
for i in range(0, len(document_text), CHUNK_SIZE - OVERLAP):

    chunk = document_text[i:i + CHUNK_SIZE]

    chunks.append(chunk)

print(f"\n✓ Total Chunks Created : {len(chunks)}")

# Display the first chunk for verification.
print("\nFirst Chunk Preview\n")

print(chunks[0][:300])

# ==========================================
# STEP 8.1 - Generate Embeddings and Store in ChromaDB
# ==========================================

print("\nGenerating embeddings for each chunk...")

# Since this program may be run multiple times,
# delete the old collection (if it exists)
# to avoid storing duplicate chunks.
try:
    vector_db.delete_collection("research_paper")
except Exception:
    pass

# Create a fresh collection.
collection = vector_db.get_or_create_collection(
    name="research_paper"
)

# Process every chunk one by one.
for index, chunk in enumerate(chunks):

    # Convert the text chunk into an embedding (vector).
    embedding = embedding_model.encode(chunk)

    # Store the chunk and its embedding together.
    collection.add(

        # Every document needs a unique ID.
        ids=[str(index)],

        # Store the original text.
        documents=[chunk],

        # Store the embedding vector.
        embeddings=[embedding.tolist()]
    )

print(f"\n✓ Successfully stored {collection.count()} chunks in ChromaDB.")


# ==========================================
# STEP 9 - Start the Chat Loop
# ==========================================

print("\nYour RAG system is ready!")

EXIT_COMMANDS = ["exit", "quit", "bye"]

while True:

    # Ask the user a question.
    user_question = input("\nAsk a question about the PDF: ")

    # Ignore empty input.
    if not user_question.strip():
        continue

    # Exit the chatbot.
    if user_question.lower() in EXIT_COMMANDS:
        print("\nGoodbye! 👋")
        break

    # ==========================================
    # STEP 10 - Convert the Question into an Embedding
    # ==========================================

    # Convert the user's question into a vector.
    question_embedding = embedding_model.encode(
        user_question
    )

    # ==========================================
    # STEP 11 - Search ChromaDB
    # ==========================================

    # Search for the three most similar chunks.
    results = collection.query(

        query_embeddings=[
            question_embedding.tolist()
        ],

        n_results=3
    )

    # ==========================================
    # STEP 12 - Display Retrieved Chunks
    # ==========================================

    retrieved_chunks = results["documents"][0]

    print("\nRetrieved Chunks\n")

    for i, chunk in enumerate(retrieved_chunks, start=1):

        print(f"\nChunk {i}")
        print("-" * 60)

        print(chunk[:300])

        print("...")
    # ==========================================
    # STEP 13 - Build the Context
    # ==========================================

    # Combine all retrieved chunks into one string.
    #
    # Instead of sending all retrieved chunks separately,
    # we join them together to create the context
    # that will be given to the LLM.
    context = "\n\n".join(retrieved_chunks)

    # ==========================================
    # STEP 14 - Create the Prompt
    # ==========================================

    SYSTEM_PROMPT = """
    You are an AI Research Assistant.

    Answer ONLY using the retrieved context.

    If the answer is not present in the context,
    reply:

    'I couldn't find that information in the document.'
    """

    prompt = f"""
    Context

    {context}

    ----------------------------------------

    Question

    {user_question}
    """

    # ==========================================
    # STEP 15 - Ask the LLM
    # ==========================================

    response = llm.chat.completions.create(

        model="llama-3.3-70b-versatile",

        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": prompt
            }
        ],

        stream=True
    )

    # ==========================================
    # STEP 16 - Stream the Answer
    # ==========================================

    assistant_reply = ""

    print("\nAssistant: ", end="", flush=True)

    for chunk in response:

        token = chunk.choices[0].delta.content

        if token:

            print(token, end="", flush=True)

            assistant_reply += token

    print()

    