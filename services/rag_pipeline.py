"""
RAG (Retrieval-Augmented Generation) Pipeline
Combines vector search with LLM generation for accurate tourism responses
"""

import logging
from typing import Dict, Any, Optional, List
import asyncio

from .vector_db import QdrantService
from .llm_provider import LLMProvider
from .translator import TranslationService

logger = logging.getLogger(__name__)

class RAGPipeline:
    """RAG pipeline for tourism Q&A"""
    
    def __init__(
        self, 
        vector_db: QdrantService,
        llm_provider: LLMProvider,
        translator: TranslationService
    ):
        self.vector_db = vector_db
        self.llm_provider = llm_provider
        self.translator = translator
        
        # RAG configuration
        self.retrieval_config = {
            "top_k": 6,  # Number of documents to retrieve
            "score_threshold": 0.5,  # Minimum similarity score
            "max_context_length": 2000,  # Max context characters
            "source_weight": 0.8  # Weight for source attribution
        }
        
        # Response confidence thresholds
        self.confidence_thresholds = {
            "high": 0.8,
            "medium": 0.6,
            "low": 0.4
        }
        
    async def initialize(self):
        """Initialize the RAG pipeline"""
        try:
            logger.info("Initializing RAG pipeline...")
            
            # Verify all components are initialized
            if not self.vector_db or not self.llm_provider:
                raise ValueError("Vector DB and LLM provider must be initialized")
            
            logger.info("RAG pipeline initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize RAG pipeline: {e}")
            raise
    
    async def process_query(
        self, 
        query: str, 
        user_lang: str = "en",
        query_type: str = "general",
        filters: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Process user query using RAG pipeline"""
        try:
            logger.info(f"Processing RAG query: {query[:100]}...")
            
            # Step 1: Retrieve relevant documents
            retrieval_results = await self._retrieve_documents(
                query, filters
            )
            
            if not retrieval_results["documents"]:
                return await self._handle_no_results(query, user_lang)
            
            # Step 2: Generate context from retrieved documents
            context = self._build_context(retrieval_results["documents"])
            
            # Step 3: Generate response using LLM
            generation_result = await self._generate_response(
                query, context, query_type, user_lang
            )
            
            # Step 4: Calculate overall confidence
            overall_confidence = self._calculate_confidence(
                retrieval_results, generation_result
            )
            
            # Step 5: Format final response
            return self._format_response(
                generation_result,
                retrieval_results["documents"], 
                overall_confidence,
                user_lang
            )
            
        except Exception as e:
            logger.error(f"RAG query processing failed: {e}")
            return {
                "answer": "I apologize, but I encountered an error processing your question.",
                "sources": [],
                "confidence": 0.0,
                "error": str(e)
            }
    
    async def _retrieve_documents(
        self, 
        query: str, 
        filters: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Retrieve relevant documents from vector database"""
        try:
            # Perform vector search
            search_results = await self.vector_db.search(
                query=query,
                k=self.retrieval_config["top_k"],
                filters=filters,
                score_threshold=self.retrieval_config["score_threshold"]
            )
            
            # Calculate retrieval metrics
            avg_score = sum(doc["score"] for doc in search_results) / len(search_results) if search_results else 0
            
            return {
                "documents": search_results,
                "query": query,
                "total_found": len(search_results),
                "avg_score": avg_score,
                "retrieval_confidence": min(avg_score * 1.2, 1.0)  # Boost slightly
            }
            
        except Exception as e:
            logger.error(f"Document retrieval failed: {e}")
            return {
                "documents": [],
                "query": query,
                "total_found": 0,
                "avg_score": 0.0,
                "retrieval_confidence": 0.0,
                "error": str(e)
            }
    
    def _build_context(self, documents: List[Dict[str, Any]]) -> str:
        """Build context string from retrieved documents"""
        try:
            context_parts = []
            current_length = 0
            max_length = self.retrieval_config["max_context_length"]
            
            for i, doc in enumerate(documents, 1):
                # Format document with source number
                doc_text = f"[{i}] {doc.get('title', 'Unknown')}: {doc.get('content', '')}"
                
                # Check if adding this document would exceed limit
                if current_length + len(doc_text) > max_length:
                    # Truncate the document to fit
                    remaining_space = max_length - current_length
                    if remaining_space > 50:  # Only add if we have meaningful space
                        doc_text = doc_text[:remaining_space] + "..."
                        context_parts.append(doc_text)
                    break
                
                context_parts.append(doc_text)
                current_length += len(doc_text)
            
            return "\n\n".join(context_parts)
            
        except Exception as e:
            logger.error(f"Context building failed: {e}")
            return "Context unavailable"
    
    async def _generate_response(
        self, 
        query: str, 
        context: str,
        query_type: str,
        user_lang: str
    ) -> Dict[str, Any]:
        """Generate response using LLM with context"""
        try:
            # Select appropriate method based on query type
            if query_type == "image":
                return await self.llm_provider.generate_image_description(
                    image_analysis=context,
                    detected_text="",
                    context=context
                )
            elif query_type == "story":
                return await self.llm_provider.create_story_narration(
                    context=context
                )
            elif query_type == "highlights":
                return await self.llm_provider.extract_site_highlights(
                    context=context
                )
            else:
                # General tourism Q&A
                return await self.llm_provider.process_tourism_query(
                    question=query,
                    context=context,
                    user_language=user_lang
                )
                
        except Exception as e:
            logger.error(f"Response generation failed: {e}")
            return {
                "answer": "Unable to generate response",
                "confidence": 0.0,
                "error": str(e)
            }
    
    def _calculate_confidence(
        self, 
        retrieval_results: Dict[str, Any],
        generation_result: Dict[str, Any]
    ) -> float:
        """Calculate overall confidence score"""
        try:
            # Get individual confidence scores
            retrieval_conf = retrieval_results.get("retrieval_confidence", 0.0)
            generation_conf = generation_result.get("confidence", 0.0)
            
            # Weight factors
            retrieval_weight = 0.4
            generation_weight = 0.6
            
            # Calculate weighted average
            overall_confidence = (
                retrieval_conf * retrieval_weight + 
                generation_conf * generation_weight
            )
            
            # Apply penalties for low document count
            doc_count = retrieval_results.get("total_found", 0)
            if doc_count < 2:
                overall_confidence *= 0.8
            elif doc_count < 4:
                overall_confidence *= 0.9
            
            return min(overall_confidence, 1.0)
            
        except Exception as e:
            logger.error(f"Confidence calculation failed: {e}")
            return 0.5  # Default moderate confidence
    
    def _format_response(
        self,
        generation_result: Dict[str, Any],
        documents: List[Dict[str, Any]],
        confidence: float,
        user_lang: str
    ) -> Dict[str, Any]:
        """Format final RAG response"""
        try:
            # Extract answer text
            answer_text = generation_result.get("answer") or generation_result.get("description") or generation_result.get("story", "")
            
            # Format sources
            formatted_sources = []
            for i, doc in enumerate(documents[:5], 1):  # Max 5 sources
                source = {
                    "id": i,
                    "title": doc.get("title", "Unknown Source"),
                    "url": doc.get("url", ""),
                    "score": round(doc.get("score", 0.0), 3),
                    "source_type": doc.get("source_type", "unknown")
                }
                formatted_sources.append(source)
            
            # Determine confidence level
            if confidence >= self.confidence_thresholds["high"]:
                confidence_level = "high"
            elif confidence >= self.confidence_thresholds["medium"]:
                confidence_level = "medium"
            elif confidence >= self.confidence_thresholds["low"]:
                confidence_level = "low"
            else:
                confidence_level = "very_low"
                # Add uncertainty indicator for very low confidence
                if answer_text and not answer_text.startswith("I'm not entirely sure"):
                    answer_text = f"I'm not entirely sure, but based on available information: {answer_text}"
            
            return {
                "answer": answer_text,
                "sources": formatted_sources,
                "confidence": round(confidence, 3),
                "confidence_level": confidence_level,
                "language": user_lang,
                "source_count": len(documents),
                "provider": generation_result.get("provider", "unknown")
            }
            
        except Exception as e:
            logger.error(f"Response formatting failed: {e}")
            return {
                "answer": "Error formatting response",
                "sources": [],
                "confidence": 0.0,
                "error": str(e)
            }
    
    async def _handle_no_results(
        self, 
        query: str, 
        user_lang: str
    ) -> Dict[str, Any]:
        """Handle case when no relevant documents are found"""
        try:
            # Try a broader search with lower threshold
            broader_results = await self.vector_db.search(
                query=query,
                k=3,
                score_threshold=0.3  # Lower threshold
            )
            
            if broader_results:
                # Process with broader results but lower confidence
                context = self._build_context(broader_results)
                generation_result = await self.llm_provider.process_tourism_query(
                    question=query,
                    context=context,
                    user_language=user_lang
                )
                
                return {
                    "answer": f"I found limited information about your query. {generation_result.get('answer', '')}",
                    "sources": [{"id": i+1, "title": doc.get("title", ""), "url": doc.get("url", ""), "score": doc.get("score", 0)} for i, doc in enumerate(broader_results)],
                    "confidence": 0.3,
                    "confidence_level": "low",
                    "language": user_lang,
                    "source_count": len(broader_results),
                    "note": "Limited information available"
                }
            
            # Truly no results - provide helpful fallback
            return {
                "answer": "I don't have specific information about that in my current knowledge base. Could you try rephrasing your question or asking about popular Jharkhand destinations like Ranchi, Deoghar, or major waterfalls?",
                "sources": [],
                "confidence": 0.0,
                "confidence_level": "very_low",
                "language": user_lang,
                "source_count": 0,
                "suggestions": [
                    "Try asking about popular destinations in Jharkhand",
                    "Ask about specific places like Hundru Falls or Baidyanath Temple",
                    "Inquire about cultural festivals or local cuisine"
                ]
            }
            
        except Exception as e:
            logger.error(f"No results handling failed: {e}")
            return {
                "answer": "I apologize, but I couldn't find relevant information for your query.",
                "sources": [],
                "confidence": 0.0,
                "error": str(e)
            }
    
    async def process_image_query(
        self,
        image_analysis: str,
        ocr_text: str,
        detected_objects: List[str],
        user_lang: str = "en"
    ) -> Dict[str, Any]:
        """Process image-based query using RAG"""
        try:
            # Build search query from image analysis
            search_terms = []
            
            if detected_objects:
                search_terms.extend(detected_objects)
            
            if ocr_text:
                search_terms.append(ocr_text)
            
            # Extract key terms from image analysis
            if image_analysis:
                # Simple keyword extraction
                keywords = [word for word in image_analysis.split() if len(word) > 3]
                search_terms.extend(keywords[:5])  # Max 5 keywords
            
            search_query = " ".join(search_terms) if search_terms else "tourism attraction"
            
            # Process as regular RAG query
            return await self.process_query(
                query=search_query,
                user_lang=user_lang,
                query_type="image"
            )
            
        except Exception as e:
            logger.error(f"Image query processing failed: {e}")
            return {
                "answer": "Unable to process image query",
                "sources": [],
                "confidence": 0.0,
                "error": str(e)
            }
    
    async def generate_story_response(
        self,
        location_context: str,
        user_lang: str = "en"
    ) -> Dict[str, Any]:
        """Generate story-style response using RAG"""
        try:
            return await self.process_query(
                query=f"Tell me a story about {location_context}",
                user_lang=user_lang,
                query_type="story"
            )
            
        except Exception as e:
            logger.error(f"Story response generation failed: {e}")
            return {
                "answer": "Unable to generate story",
                "sources": [],
                "confidence": 0.0,
                "error": str(e)
            }
    
    async def get_site_highlights(
        self,
        location: str,
        user_lang: str = "en"
    ) -> Dict[str, Any]:
        """Get site highlights using RAG"""
        try:
            return await self.process_query(
                query=f"What are the highlights of {location}?",
                user_lang=user_lang,
                query_type="highlights"
            )
            
        except Exception as e:
            logger.error(f"Highlights extraction failed: {e}")
            return {
                "highlights": [],
                "sources": [],
                "confidence": 0.0,
                "error": str(e)
            }
    
    def update_config(self, new_config: Dict[str, Any]):
        """Update RAG configuration"""
        try:
            for key, value in new_config.items():
                if key in self.retrieval_config:
                    self.retrieval_config[key] = value
                    logger.info(f"Updated RAG config {key}: {value}")
            
        except Exception as e:
            logger.error(f"Config update failed: {e}")
    
    def get_config(self) -> Dict[str, Any]:
        """Get current RAG configuration"""
        return {
            "retrieval_config": self.retrieval_config.copy(),
            "confidence_thresholds": self.confidence_thresholds.copy(),
            "vector_db_status": "initialized" if self.vector_db else "not_initialized",
            "llm_provider_status": "initialized" if self.llm_provider else "not_initialized"
        }