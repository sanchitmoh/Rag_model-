"""
Configuration for Sign Language RAG Model
"""
import os
from dotenv import load_dotenv

load_dotenv()

# API Keys
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "AIzaSyDYwE5NypTk6OQ3K_jle2p8wdgcu1XvjiY")

# Embedding Model
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Vector Database Settings
CHROMA_PERSIST_DIR = "./chroma_db"
COLLECTION_NAME = "sign_language_collection"

# Sign Language Settings
DEFAULT_LANGUAGE = "ISL"  # Indian Sign Language
SUPPORTED_LANGUAGES = ["ISL", "ASL", "BSL"]

# LLM Settings
LLM_MODEL = "gemini-1.5-flash"
LLM_TEMPERATURE = 0.3
MAX_TOKENS = 500

# Search Settings
TOP_K_RESULTS = 3
SIMILARITY_THRESHOLD = 0.6

# Paths
DATA_DIR = "./data"
ILLUSTRATIONS_DIR = "./data/illustrations"

