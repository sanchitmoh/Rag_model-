"""
Embedding Generation Module
Handles text-to-vector conversion for sign language glosses
"""
from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List, Union
import config

class EmbeddingGenerator:
    """Generate embeddings for text queries and sign glosses"""
    
    def __init__(self, model_name: str = config.EMBEDDING_MODEL):
        """Initialize the embedding model"""
        print(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        print(f"Embedding dimension: {self.embedding_dim}")
    
    def generate_embedding(self, text: str) -> np.ndarray:
        """
        Generate embedding for a single text
        
        Args:
            text: Input text or gloss
            
        Returns:
            numpy array of embeddings
        """
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding
    
    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings for multiple texts
        
        Args:
            texts: List of input texts or glosses
            
        Returns:
            numpy array of embeddings
        """
        embeddings = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
        return embeddings
    
    def get_embedding_dim(self) -> int:
        """Get the dimension of embeddings"""
        return self.embedding_dim


# Global instance
_embedding_generator = None

def get_embedding_generator() -> EmbeddingGenerator:
    """Get or create global embedding generator instance"""
    global _embedding_generator
    if _embedding_generator is None:
        _embedding_generator = EmbeddingGenerator()
    return _embedding_generator

