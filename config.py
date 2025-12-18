"""
Configuration for Sign Language RAG Model
"""
import os
from dotenv import load_dotenv

load_dotenv()

# API Keys
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# Embedding Model
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Vector Database Settings
CHROMA_PERSIST_DIR = "./chroma_db"
COLLECTION_NAME = "sign_language_collection"

# Sign Language Settings
DEFAULT_LANGUAGE = "ISL"  # Indian Sign Language
SUPPORTED_LANGUAGES = ["ISL", "ASL", "BSL"]

# LLM Settings
LLM_MODEL = "gpt-3.5-turbo"
LLM_TEMPERATURE = 0.3
MAX_TOKENS = 500

# Search Settings
TOP_K_RESULTS = 3
SIMILARITY_THRESHOLD = 0.6

# Paths
DATA_DIR = "./data"
ILLUSTRATIONS_DIR = "./data/illustrations"

