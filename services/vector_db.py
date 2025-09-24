"""
Qdrant Vector Database Service
Handles document storage, embedding generation, and vector search
"""

import os
import logging
from typing import List, Dict, Any, Optional
import asyncio
from datetime import datetime

from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams, Distance, PointStruct, 
    Filter, FieldCondition, Match
)
from sentence_transformers import SentenceTransformer
import numpy as np

logger = logging.getLogger(__name__)

class QdrantService:
    """Service for vector database operations using Qdrant"""
    
    def __init__(self):
        self.client: Optional[QdrantClient] = None
        self.embedding_model: Optional[SentenceTransformer] = None
        self.collection_name = "jharkhand_tourism"
        self.embedding_dim = 768  # Default for all-mpnet-base-v2
        
    async def initialize(self):
        """Initialize Qdrant client and embedding model"""
        try:
            # Initialize Qdrant client
            qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333")
            api_key = os.getenv("QDRANT_API_KEY")
            
            if api_key:
                self.client = QdrantClient(url=qdrant_url, api_key=api_key)
            else:
                self.client = QdrantClient(url=qdrant_url)
            
            # Initialize embedding model
            model_name = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-mpnet-base-v2")
            self.embedding_model = SentenceTransformer(model_name)
            self.embedding_dim = self.embedding_model.get_sentence_embedding_dimension()
            
            # Create collection if it doesn't exist
            await self._create_collection()
            
            logger.info(f"Qdrant service initialized with model {model_name}")
            
        except Exception as e:
            logger.error(f"Failed to initialize Qdrant service: {e}")
            raise
    
    async def _create_collection(self):
        """Create collection if it doesn't exist"""
        try:
            # Check if collection exists
            collections = self.client.get_collections()
            collection_names = [col.name for col in collections.collections]
            
            if self.collection_name not in collection_names:
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=self.embedding_dim,
                        distance=Distance.COSINE
                    )
                )
                logger.info(f"Created collection: {self.collection_name}")
            else:
                logger.info(f"Collection {self.collection_name} already exists")
                
        except Exception as e:
            logger.error(f"Failed to create collection: {e}")
            raise
    
    def _generate_embedding(self, text: str) -> List[float]:
        """Generate embedding for text"""
        try:
            embedding = self.embedding_model.encode(text, convert_to_tensor=False)
            return embedding.tolist() if hasattr(embedding, 'tolist') else list(embedding)
        except Exception as e:
            logger.error(f"Failed to generate embedding: {e}")
            raise
    
    async def store_document(self, document: Dict[str, Any], doc_id: str) -> bool:
        """Store document with embeddings in Qdrant"""
        try:
            # Extract content for embedding
            content_parts = []
            if document.get("title"):
                content_parts.append(document["title"])
            if document.get("content"):
                content_parts.append(document["content"])
            if document.get("description"):
                content_parts.append(document["description"])
            
            if not content_parts:
                logger.warning(f"No content found for document {doc_id}")
                return False
            
            # Combine content for embedding
            full_content = " ".join(content_parts)
            
            # Generate embedding
            embedding = self._generate_embedding(full_content)
            
            # Create point for storage
            point = PointStruct(
                id=doc_id,
                vector=embedding,
                payload={
                    "title": document.get("title", ""),
                    "content": document.get("content", "")[:2000],  # Limit content length
                    "url": document.get("url", ""),
                    "source_type": document.get("source_type", "web"),
                    "region": document.get("region", ""),
                    "category": document.get("category", "tourism"),
                    "language": document.get("language", "en"),
                    "scraped_at": document.get("scraped_at", datetime.utcnow().isoformat()),
                    "full_content": full_content[:3000]  # Store full content for retrieval
                }
            )
            
            # Store in Qdrant
            self.client.upsert(
                collection_name=self.collection_name,
                points=[point]
            )
            
            logger.info(f"Stored document {doc_id} in Qdrant")
            return True
            
        except Exception as e:
            logger.error(f"Failed to store document {doc_id}: {e}")
            return False
    
    async def search(
        self, 
        query: str, 
        k: int = 6,
        filters: Optional[Dict[str, Any]] = None,
        score_threshold: float = 0.5
    ) -> List[Dict[str, Any]]:
        """Search for similar documents"""
        try:
            # Generate query embedding
            query_embedding = self._generate_embedding(query)
            
            # Build filters if provided
            query_filter = None
            if filters:
                conditions = []
                for key, value in filters.items():
                    conditions.append(
                        FieldCondition(key=key, match=Match(value=value))
                    )
                if conditions:
                    query_filter = Filter(must=conditions)
            
            # Perform search
            search_results = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_embedding,
                query_filter=query_filter,
                limit=k,
                score_threshold=score_threshold
            )
            
            # Format results
            results = []
            for result in search_results:
                results.append({
                    "id": result.id,
                    "score": float(result.score),
                    "title": result.payload.get("title", ""),
                    "content": result.payload.get("full_content", ""),
                    "url": result.payload.get("url", ""),
                    "source_type": result.payload.get("source_type", ""),
                    "category": result.payload.get("category", "")
                })
            
            logger.info(f"Found {len(results)} results for query")
            return results
            
        except Exception as e:
            logger.error(f"Failed to search: {e}")
            return []
    
    async def get_document(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve document by ID"""
        try:
            result = self.client.retrieve(
                collection_name=self.collection_name,
                ids=[doc_id]
            )
            
            if result:
                point = result[0]
                return {
                    "id": point.id,
                    "title": point.payload.get("title", ""),
                    "content": point.payload.get("full_content", ""),
                    "url": point.payload.get("url", ""),
                    "source_type": point.payload.get("source_type", ""),
                    "scraped_at": point.payload.get("scraped_at", "")
                }
            return None
            
        except Exception as e:
            logger.error(f"Failed to get document {doc_id}: {e}")
            return None
    
    async def delete_document(self, doc_id: str) -> bool:
        """Delete document from collection"""
        try:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=[doc_id]
            )
            logger.info(f"Deleted document {doc_id}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to delete document {doc_id}: {e}")
            return False
    
    async def get_collection_stats(self) -> Dict[str, Any]:
        """Get collection statistics"""
        try:
            info = self.client.get_collection(self.collection_name)
            return {
                "total_documents": info.points_count,
                "vector_size": info.config.params.vectors.size,
                "distance_metric": info.config.params.vectors.distance.value
            }
        except Exception as e:
            logger.error(f"Failed to get collection stats: {e}")
            return {}
    
    async def health_check(self) -> bool:
        """Check if Qdrant service is healthy"""
        try:
            # Try to get collection info
            self.client.get_collections()
            return True
        except Exception as e:
            logger.error(f"Qdrant health check failed: {e}")
            return False
    
    async def bulk_store_documents(self, documents: List[Dict[str, Any]]) -> int:
        """Store multiple documents in batch"""
        try:
            points = []
            stored_count = 0
            
            for doc in documents:
                doc_id = doc.get("id", f"doc_{len(points)}")
                
                # Extract content for embedding
                content_parts = []
                if doc.get("title"):
                    content_parts.append(doc["title"])
                if doc.get("content"):
                    content_parts.append(doc["content"])
                if doc.get("description"):
                    content_parts.append(doc["description"])
                
                if not content_parts:
                    continue
                
                full_content = " ".join(content_parts)
                embedding = self._generate_embedding(full_content)
                
                point = PointStruct(
                    id=doc_id,
                    vector=embedding,
                    payload={
                        "title": doc.get("title", ""),
                        "content": doc.get("content", "")[:2000],
                        "url": doc.get("url", ""),
                        "source_type": doc.get("source_type", "web"),
                        "region": doc.get("region", ""),
                        "category": doc.get("category", "tourism"),
                        "language": doc.get("language", "en"),
                        "scraped_at": doc.get("scraped_at", datetime.utcnow().isoformat()),
                        "full_content": full_content[:3000]
                    }
                )
                points.append(point)
                stored_count += 1
            
            if points:
                # Batch upsert
                self.client.upsert(
                    collection_name=self.collection_name,
                    points=points
                )
            
            logger.info(f"Bulk stored {stored_count} documents")
            return stored_count
            
        except Exception as e:
            logger.error(f"Failed to bulk store documents: {e}")
            return 0