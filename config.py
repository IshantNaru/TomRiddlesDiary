import os
from dotenv import load_dotenv

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

DOCUMENT_PATH = "documents/"

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150
TOP_K = 10
PSEUDO_CHAPTER_PAGE_SPAN = 30

EMBEDDING_MODEL = "BAAI/bge-large-en-v1.5"
EMBEDDING_DIMENSIONS = 1024

PINECONE_INDEX_NAME = "langchainvec"
PINECONE_CLOUD = "aws"
PINECONE_REGION = "us-east-1"
PINECONE_METRIC = "cosine"

LLM_MODEL = "llama-3.3-70b-versatile"
LLM_TEMPERATURE = 0.3
