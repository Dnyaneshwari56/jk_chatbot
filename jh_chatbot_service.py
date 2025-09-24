#!/usr/bin/env python3
"""
Jharkhand Tourism Multilingual Multimedia Chatbot Service
A production-ready FastAPI service for tourism Q&A with multilingual support,
image processing, audio narration, and RAG-based responses.
"""

import os
import asyncio
import logging
from typing import List, Optional, Dict, Any
from datetime import datetime
import uuid
import tempfile

from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import uvicorn

# Environment and configuration
from dotenv import load_dotenv
load_dotenv()

# Core services imports (will be implemented)
from services.vector_db import QdrantService
from services.scraper import WebScraperService
from services.image_processor import ImageProcessorService
from services.translator import TranslationService
from services.tts_service import TTSService
from services.rag_pipeline import RAGPipeline
from services.llm_provider import LLMProvider

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Pydantic models
class QueryRequest(BaseModel):
    text: str = Field(..., description="User query text")
    lang: str = Field(default="en", description="Language code (en, hi, auto)")
    reply_audio: bool = Field(default=False, description="Generate audio response")
    user_id: Optional[str] = Field(default=None, description="Optional user identifier")

class QueryResponse(BaseModel):
    answer_text: str
    sources: List[Dict[str, Any]]
    confidence: float
    audio_url: Optional[str] = None

class TranslateRequest(BaseModel):
    text: str
    from_lang: str = Field(default="auto", description="Source language")
    to_lang: str = Field(default="en", description="Target language")

class TranslateResponse(BaseModel):
    translated_text: str
    detected_language: Optional[str] = None

class ImageResponse(BaseModel):
    text: str
    ocr_text: str
    captions: List[str]
    matched_sources: List[Dict[str, Any]]
    audio_url: Optional[str] = None

class ScrapeRequest(BaseModel):
    url: str
    priority: int = Field(default=1, description="Scraping priority")

class ScrapeResponse(BaseModel):
    status: str
    doc_id: str
    message: Optional[str] = None

class HealthResponse(BaseModel):
    status: str
    services: Dict[str, str]
    timestamp: str

# FastAPI app configuration
app = FastAPI(
    title="Jharkhand Tourism Chatbot API",
    description="Multilingual, multimedia tourism assistant for Jharkhand",
    version="1.0.0",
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

# Global service instances
vector_db: Optional[QdrantService] = None
scraper: Optional[WebScraperService] = None
image_processor: Optional[ImageProcessorService] = None
translator: Optional[TranslationService] = None
tts_service: Optional[TTSService] = None
rag_pipeline: Optional[RAGPipeline] = None
llm_provider: Optional[LLMProvider] = None

@app.on_event("startup")
async def startup_event():
    """Initialize services on startup"""
    global vector_db, scraper, image_processor, translator, tts_service, rag_pipeline, llm_provider
    
    logger.info("Starting Jharkhand Tourism Chatbot Service...")
    
    try:
        # Initialize services
        vector_db = QdrantService()
        await vector_db.initialize()
        
        scraper = WebScraperService()
        image_processor = ImageProcessorService()
        translator = TranslationService()
        tts_service = TTSService()
        llm_provider = LLMProvider()
        
        rag_pipeline = RAGPipeline(
            vector_db=vector_db,
            llm_provider=llm_provider,
            translator=translator
        )
        
        await rag_pipeline.initialize()
        
        logger.info("All services initialized successfully")
        
    except Exception as e:
        logger.error(f"Failed to initialize services: {e}")
        raise

@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    logger.info("Shutting down services...")
    # Add cleanup logic here if needed

# Authentication dependency for admin endpoints
def verify_api_key(api_key: str = None) -> bool:
    """Verify API key for admin endpoints"""
    expected_key = os.getenv("SCRAPE_API_KEY")
    if not expected_key:
        raise HTTPException(status_code=500, detail="API key not configured")
    return api_key == expected_key

# API Endpoints

@app.post("/api/v1/query", response_model=QueryResponse)
async def query_endpoint(request: QueryRequest, background_tasks: BackgroundTasks):
    """
    Process text queries using RAG pipeline
    """
    try:
        logger.info(f"Processing query: {request.text[:100]}...")
        
        # Detect language if auto
        detected_lang = request.lang
        if request.lang == "auto":
            detected_lang = await translator.detect_language(request.text)
        
        # Translate to English if needed for processing
        query_text = request.text
        if detected_lang != "en":
            query_text = await translator.translate(
                request.text, 
                from_lang=detected_lang, 
                to_lang="en"
            )
        
        # Get RAG response
        rag_result = await rag_pipeline.process_query(
            query_text, 
            user_lang=detected_lang
        )
        
        # Translate response back if needed
        answer_text = rag_result["answer"]
        if detected_lang != "en":
            answer_text = await translator.translate(
                rag_result["answer"],
                from_lang="en",
                to_lang=detected_lang
            )
        
        # Generate audio if requested
        audio_url = None
        if request.reply_audio:
            background_tasks.add_task(
                generate_audio_async, 
                answer_text, 
                detected_lang,
                request.user_id or str(uuid.uuid4())
            )
            # For now, return placeholder URL
            audio_url = f"/api/v1/audio/{uuid.uuid4().hex}.mp3"
        
        return QueryResponse(
            answer_text=answer_text,
            sources=rag_result["sources"],
            confidence=rag_result["confidence"],
            audio_url=audio_url
        )
        
    except Exception as e:
        logger.error(f"Query processing failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/v1/image", response_model=ImageResponse)
async def image_endpoint(
    file: UploadFile = File(...),
    lang: str = Form(default="en"),
    action: str = Form(default="describe")
):
    """
    Process uploaded images with OCR, captioning, and site matching
    """
    try:
        logger.info(f"Processing image: {file.filename}, action: {action}")
        
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_file:
            content = await file.read()
            tmp_file.write(content)
            tmp_file_path = tmp_file.name
        
        try:
            # Process image
            result = await image_processor.process_image(
                image_path=tmp_file_path,
                action=action,
                target_lang=lang
            )
            
            # Search for matching sites in vector DB
            if result["captions"]:
                search_text = " ".join(result["captions"])
                matched_sources = await vector_db.search(search_text, k=3)
            else:
                matched_sources = []
            
            # Generate contextual response
            context_text = f"Image analysis: {result['captions']}"
            if result["ocr_text"]:
                context_text += f" Text found: {result['ocr_text']}"
            
            if matched_sources:
                rag_result = await rag_pipeline.process_query(
                    context_text + f" Tell me about this {action}",
                    user_lang=lang
                )
                response_text = rag_result["answer"]
            else:
                response_text = f"This appears to be {', '.join(result['captions'])}."
                if result["ocr_text"]:
                    response_text += f" I can see text that says: {result['ocr_text']}"
            
            return ImageResponse(
                text=response_text,
                ocr_text=result["ocr_text"],
                captions=result["captions"],
                matched_sources=matched_sources,
                audio_url=None  # TODO: Implement audio generation
            )
            
        finally:
            # Cleanup temporary file
            os.unlink(tmp_file_path)
            
    except Exception as e:
        logger.error(f"Image processing failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/v1/translate", response_model=TranslateResponse)
async def translate_endpoint(request: TranslateRequest):
    """
    Translate text between supported languages
    """
    try:
        logger.info(f"Translating text: {request.text[:50]}... from {request.from_lang} to {request.to_lang}")
        
        # Detect source language if auto
        source_lang = request.from_lang
        if source_lang == "auto":
            source_lang = await translator.detect_language(request.text)
        
        # Translate text
        translated_text = await translator.translate(
            text=request.text,
            from_lang=source_lang,
            to_lang=request.to_lang
        )
        
        return TranslateResponse(
            translated_text=translated_text,
            detected_language=source_lang if request.from_lang == "auto" else None
        )
        
    except Exception as e:
        logger.error(f"Translation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/v1/scrape", response_model=ScrapeResponse)
async def scrape_endpoint(
    request: ScrapeRequest,
    background_tasks: BackgroundTasks,
    api_key: str = None
):
    """
    Scrape and index web content (admin endpoint)
    """
    # Verify API key
    if not verify_api_key(api_key):
        raise HTTPException(status_code=401, detail="Invalid API key")
    
    try:
        logger.info(f"Scraping URL: {request.url}")
        
        # Generate document ID
        doc_id = str(uuid.uuid4())
        
        # Add scraping task to background
        background_tasks.add_task(
            scrape_and_index_async,
            request.url,
            doc_id,
            request.priority
        )
        
        return ScrapeResponse(
            status="accepted",
            doc_id=doc_id,
            message="Scraping task queued"
        )
        
    except Exception as e:
        logger.error(f"Scraping failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/v1/health", response_model=HealthResponse)
async def health_endpoint():
    """
    Health check endpoint
    """
    try:
        services_status = {}
        
        # Check Qdrant connection
        try:
            await vector_db.health_check()
            services_status["qdrant"] = "healthy"
        except Exception as e:
            services_status["qdrant"] = f"unhealthy: {e}"
        
        # Check other services
        services_status["llm_provider"] = "healthy" if llm_provider else "not_initialized"
        services_status["translator"] = "healthy" if translator else "not_initialized"
        services_status["image_processor"] = "healthy" if image_processor else "not_initialized"
        services_status["tts"] = "healthy" if tts_service else "not_initialized"
        
        overall_status = "healthy" if all(
            status == "healthy" for status in services_status.values()
        ) else "degraded"
        
        return HealthResponse(
            status=overall_status,
            services=services_status,
            timestamp=datetime.utcnow().isoformat()
        )
        
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Background tasks

async def generate_audio_async(text: str, lang: str, user_id: str):
    """Generate TTS audio in background"""
    try:
        audio_path = await tts_service.generate_audio(
            text=text,
            language=lang,
            user_id=user_id
        )
        logger.info(f"Audio generated: {audio_path}")
    except Exception as e:
        logger.error(f"Audio generation failed: {e}")

async def scrape_and_index_async(url: str, doc_id: str, priority: int):
    """Scrape URL and index content in background"""
    try:
        # Scrape content
        document = await scraper.scrape_url(url)
        
        # Generate embeddings and store
        await vector_db.store_document(document, doc_id)
        
        logger.info(f"Successfully scraped and indexed: {url}")
        
    except Exception as e:
        logger.error(f"Failed to scrape and index {url}: {e}")

# Main entry point
if __name__ == "__main__":
    port = int(os.getenv("PORT", 8000))
    host = os.getenv("HOST", "0.0.0.0")
    
    uvicorn.run(
        "jh_chatbot_service:app",
        host=host,
        port=port,
        reload=os.getenv("ENVIRONMENT") == "development",
        log_level="info"
    )