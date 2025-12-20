"""
Vector Store Module
Manages the ChromaDB vector database for sign language illustrations
"""
import chromadb
from chromadb.config import Settings
from typing import List, Dict, Optional, Any
import numpy as np
import json
import config
from embeddings import get_embedding_generator

class SignLanguageVectorStore:
    """Vector store for sign language illustrations"""
    
    def __init__(self, persist_directory: str = config.CHROMA_PERSIST_DIR):
        """Initialize ChromaDB vector store"""
        print(f"Initializing vector store at: {persist_directory}")
        
        # Initialize ChromaDB client (persistent)
        try:
            self.client = chromadb.PersistentClient(path=persist_directory)
        except Exception:
            # Fallback for older chromadb versions
            self.client = chromadb.Client(Settings(
                persist_directory=persist_directory,
                anonymized_telemetry=False
            ))
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=config.COLLECTION_NAME,
            metadata={"description": "Sign language illustrations with embeddings"}
        )
        
        # Initialize embedding generator
        self.embedding_generator = get_embedding_generator()
        
        print(f"Vector store initialized. Collection size: {self.collection.count()}")
    
    def add_sign(self, sign_data: Dict[str, Any]) -> str:
        """
        Add a single sign to the vector store
        
        Args:
            sign_data: Dictionary containing sign information
                Required: gloss, illustration_url
                Optional: language, type, handshape, motion, description
        
        Returns:
            ID of the added sign
        """
        gloss = sign_data['gloss']
        
        # Generate embedding for the gloss
        embedding = self.embedding_generator.generate_embedding(gloss)
        
        # Prepare metadata
        metadata = {
            'gloss': gloss,
            'language': sign_data.get('language', config.DEFAULT_LANGUAGE),
            'illustration_url': sign_data['illustration_url'],
            'type': sign_data.get('type', 'image'),
            'handshape': sign_data.get('handshape', ''),
            'motion': sign_data.get('motion', ''),
            'description': sign_data.get('description', '')
        }
        
        # Generate unique ID
        sign_id = f"{metadata['language']}_{gloss}"
        
        # Add to collection
        self.collection.add(
            embeddings=[embedding.tolist()],
            metadatas=[metadata],
            documents=[gloss],
            ids=[sign_id]
        )
        
        return sign_id
    
    def add_signs_batch(self, signs_data: List[Dict[str, Any]]) -> List[str]:
        """
        Add multiple signs to the vector store
        
        Args:
            signs_data: List of sign data dictionaries
            
        Returns:
            List of IDs of added signs
        """
        if not signs_data:
            return []
        
        print(f"Adding {len(signs_data)} signs to vector store...")
        
        # Extract glosses
        glosses = [sign['gloss'] for sign in signs_data]
        
        # Generate embeddings in batch
        embeddings = self.embedding_generator.generate_embeddings(glosses)
        
        # Prepare data for batch insertion
        ids = []
        metadatas = []
        documents = []
        
        for i, sign_data in enumerate(signs_data):
            gloss = sign_data['gloss']
            
            # Prepare metadata
            metadata = {
                'gloss': gloss,
                'language': sign_data.get('language', config.DEFAULT_LANGUAGE),
                'illustration_url': sign_data['illustration_url'],
                'type': sign_data.get('type', 'image'),
                'handshape': sign_data.get('handshape', ''),
                'motion': sign_data.get('motion', ''),
                'description': sign_data.get('description', '')
            }
            
            sign_id = f"{metadata['language']}_{gloss}"
            
            ids.append(sign_id)
            metadatas.append(metadata)
            documents.append(gloss)
        
        # Add to collection
        self.collection.add(
            embeddings=embeddings.tolist(),
            metadatas=metadatas,
            documents=documents,
            ids=ids
        )
        
        print(f"Successfully added {len(signs_data)} signs")
        return ids
    
    def search(self, query: str, top_k: int = config.TOP_K_RESULTS, 
               language: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Search for signs matching the query
        
        Args:
            query: Search query (text or gloss)
            top_k: Number of top results to return
            language: Filter by language (optional)
            
        Returns:
            List of matching signs with metadata and similarity scores
        """
        # Generate query embedding
        query_embedding = self.embedding_generator.generate_embedding(query)
        
        # Prepare where clause for language filter
        where_clause = None
        if language:
            where_clause = {"language": language}
        
        # Search in collection
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
            where=where_clause
        )
        
        # Format results
        formatted_results = []
        if results['ids'] and len(results['ids'][0]) > 0:
            for i in range(len(results['ids'][0])):
                result = {
                    'id': results['ids'][0][i],
                    'gloss': results['metadatas'][0][i]['gloss'],
                    'language': results['metadatas'][0][i]['language'],
                    'illustration_url': results['metadatas'][0][i]['illustration_url'],
                    'type': results['metadatas'][0][i]['type'],
                    'handshape': results['metadatas'][0][i].get('handshape', ''),
                    'motion': results['metadatas'][0][i].get('motion', ''),
                    'description': results['metadatas'][0][i].get('description', ''),
                    'similarity': 1 - results['distances'][0][i],  # Convert distance to similarity
                    'distance': results['distances'][0][i]
                }
                formatted_results.append(result)
        
        return formatted_results
    
    def get_sign_by_gloss(self, gloss: str, language: str = config.DEFAULT_LANGUAGE) -> Optional[Dict[str, Any]]:
        """
        Get a specific sign by gloss and language
        
        Args:
            gloss: Sign gloss
            language: Sign language
            
        Returns:
            Sign data or None if not found
        """
        sign_id = f"{language}_{gloss}"
        
        try:
            result = self.collection.get(
                ids=[sign_id]
            )
            
            if result['ids']:
                return {
                    'id': result['ids'][0],
                    'gloss': result['metadatas'][0]['gloss'],
                    'language': result['metadatas'][0]['language'],
                    'illustration_url': result['metadatas'][0]['illustration_url'],
                    'type': result['metadatas'][0]['type'],
                    'handshape': result['metadatas'][0].get('handshape', ''),
                    'motion': result['metadatas'][0].get('motion', ''),
                    'description': result['metadatas'][0].get('description', '')
                }
        except Exception as e:
            print(f"Error retrieving sign {sign_id}: {e}")
        
        return None
    
    def delete_sign(self, sign_id: str):
        """Delete a sign from the vector store"""
        self.collection.delete(ids=[sign_id])
    
    def clear_all(self):
        """Clear all signs from the vector store"""
        self.client.delete_collection(config.COLLECTION_NAME)
        self.collection = self.client.get_or_create_collection(
            name=config.COLLECTION_NAME,
            metadata={"description": "Sign language illustrations with embeddings"}
        )
        print("Vector store cleared")
    
    def get_count(self) -> int:
        """Get the number of signs in the vector store"""
        return self.collection.count()
    
    def list_all_signs(self) -> List[Dict[str, Any]]:
        """List all signs in the vector store"""
        result = self.collection.get()
        
        signs = []
        if result['ids']:
            for i in range(len(result['ids'])):
                sign = {
                    'id': result['ids'][i],
                    'gloss': result['metadatas'][i]['gloss'],
                    'language': result['metadatas'][i]['language'],
                    'illustration_url': result['metadatas'][i]['illustration_url'],
                    'type': result['metadatas'][i]['type'],
                    'handshape': result['metadatas'][i].get('handshape', ''),
                    'motion': result['metadatas'][i].get('motion', ''),
                    'description': result['metadatas'][i].get('description', '')
                }
                signs.append(sign)
        
        return signs


# Global instance
_vector_store = None

def get_vector_store() -> SignLanguageVectorStore:
    """Get or create global vector store instance"""
    global _vector_store
    if _vector_store is None:
        _vector_store = SignLanguageVectorStore()
    return _vector_store

