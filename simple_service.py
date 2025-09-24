#!/usr/bin/env python3
"""
Simplified Jharkhand Tourism Chatbot Service
Basic version for initial testing with Groq and Qdrant
"""

import os
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn
from groq import Groq

# Environment and configuration
from dotenv import load_dotenv
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Pydantic models
class QueryRequest(BaseModel):
    text: str = Field(..., description="User query text")
    lang: str = Field(default="en", description="Language code (en, hi)")
    reply_audio: bool = Field(default=False, description="Generate audio response")

class QueryResponse(BaseModel):
    answer_text: str
    sources: List[Dict[str, Any]]
    confidence: float
    audio_url: Optional[str] = None

class HealthResponse(BaseModel):
    status: str
    services: Dict[str, str]
    timestamp: str

# FastAPI app configuration
app = FastAPI(
    title="Jharkhand Tourism Chatbot API (Simplified)",
    description="Basic multilingual tourism assistant for Jharkhand",
    version="1.0.0-simple",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global services
groq_client: Optional[Groq] = None

@app.on_event("startup")
async def startup_event():
    """Initialize services on startup"""
    global groq_client
    
    logger.info("Starting Simplified Jharkhand Tourism Chatbot Service...")
    
    try:
        # Initialize Groq client
        groq_api_key = os.getenv("GROQ_API_KEY")
        if not groq_api_key:
            raise ValueError("GROQ_API_KEY not found in environment")
        
        groq_client = Groq(api_key=groq_api_key)
        
        # Test Groq connection
        test_response = groq_client.chat.completions.create(
            messages=[{"role": "user", "content": "Hello"}],
            model="llama-3.1-8b-instant",
            max_tokens=10
        )
        
        logger.info("All services initialized successfully")
        
    except Exception as e:
        logger.error(f"Failed to initialize services: {e}")
        raise

@app.post("/api/v1/query", response_model=QueryResponse)
async def query_endpoint(request: QueryRequest):
    """
    Process text queries using Groq LLM
    """
    try:
        logger.info(f"Processing query: {request.text[:100]}...")
        
        if not groq_client:
            raise HTTPException(status_code=500, detail="Groq client not initialized")
        
        # Create tourism-focused prompt
        system_prompt = """You are a knowledgeable tourism assistant specializing in Jharkhand, India. 
        Provide helpful, accurate, and engaging information about tourist destinations, attractions, culture, 
        and travel advice in Jharkhand. Keep responses concise but informative."""
        
        # Generate response using Groq
        response = groq_client.chat.completions.create(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": request.text}
            ],
            model="llama-3.1-8b-instant",  # Use the available model
            max_tokens=300,
            temperature=0.7
        )
        
        answer_text = response.choices[0].message.content
        
        # Create mock sources (in full version, these would come from vector search)
        mock_sources = [
            {
                "id": 1,
                "title": "Jharkhand Tourism Official Website",
                "url": "https://tourism.jharkhand.gov.in/",
                "score": 0.85,
                "source_type": "government"
            }
        ]
        
        return QueryResponse(
            answer_text=answer_text,
            sources=mock_sources,
            confidence=0.8,  # Mock confidence score
            audio_url=None  # Audio not implemented in simple version
        )
        
    except Exception as e:
        logger.error(f"Query processing failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/v1/health", response_model=HealthResponse)
async def health_endpoint():
    """
    Health check endpoint
    """
    try:
        services_status = {}
        
        # Check Groq connection
        if groq_client:
            try:
                # Simple test call
                groq_client.chat.completions.create(
                    messages=[{"role": "user", "content": "test"}],
                    model="llama-3.1-8b-instant",
                    max_tokens=1
                )
                services_status["groq"] = "healthy"
            except Exception as e:
                services_status["groq"] = f"unhealthy: {e}"
        else:
            services_status["groq"] = "not_initialized"
        
        overall_status = "healthy" if all(
            "healthy" in status for status in services_status.values()
        ) else "degraded"
        
        return HealthResponse(
            status=overall_status,
            services=services_status,
            timestamp=datetime.utcnow().isoformat()
        )
        
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
async def root():
    """Root endpoint with service info"""
    return {
        "message": "Jharkhand Tourism Chatbot API (Simplified Version)",
        "version": "1.0.0-simple",
        "docs_url": "/docs",
        "health_url": "/api/v1/health",
        "query_url": "/api/v1/query",
        "description": "Basic testing version with Groq LLM integration"
    }

# Main entry point
if __name__ == "__main__":
    port = int(os.getenv("PORT", 8000))
    host = os.getenv("HOST", "0.0.0.0")
    
    logger.info(f"Starting server on {host}:{port}")
    
    uvicorn.run(
        "simple_service:app",
        host=host,
        port=port,
        reload=os.getenv("ENVIRONMENT") == "development",
        log_level="info"
    )