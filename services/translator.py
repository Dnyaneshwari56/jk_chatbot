"""
Translation Service
Handles multilingual translation using open-source models
"""

import os
import logging
from typing import Dict, Any, Optional, List
import asyncio
from functools import lru_cache

from transformers import MarianMTModel, MarianTokenizer, pipeline
import torch
from langdetect import detect
import httpx

logger = logging.getLogger(__name__)

class TranslationService:
    """Service for multilingual translation"""
    
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.models: Dict[str, Dict[str, Any]] = {}
        self.tokenizers: Dict[str, Any] = {}
        
        # Language mappings
        self.language_map = {
            "en": "English",
            "hi": "Hindi", 
            "bn": "Bengali",
            "te": "Telugu",
            "ta": "Tamil",
            "mr": "Marathi",
            "gu": "Gujarati",
            "kn": "Kannada",
            "ml": "Malayalam",
            "pa": "Punjabi",
            "or": "Odia",
            "as": "Assamese",
            "ur": "Urdu"
        }
        
        # Available translation pairs (source -> target)
        self.available_pairs = {
            ("en", "hi"): "Helsinki-NLP/opus-mt-en-hi",
            ("hi", "en"): "Helsinki-NLP/opus-mt-hi-en", 
            ("en", "bn"): "Helsinki-NLP/opus-mt-en-bn",
            ("bn", "en"): "Helsinki-NLP/opus-mt-bn-en",
            ("en", "te"): "Helsinki-NLP/opus-mt-en-te",
            ("en", "ta"): "Helsinki-NLP/opus-mt-en-ta",
            ("en", "mr"): "Helsinki-NLP/opus-mt-en-mr",
            ("en", "gu"): "Helsinki-NLP/opus-mt-en-gu",
            ("en", "kn"): "Helsinki-NLP/opus-mt-en-kn",
            ("en", "ml"): "Helsinki-NLP/opus-mt-en-ml",
            ("en", "pa"): "Helsinki-NLP/opus-mt-en-pa",
            ("en", "or"): "Helsinki-NLP/opus-mt-en-or",
            ("en", "ur"): "Helsinki-NLP/opus-mt-en-ur"
        }
        
        # Tribal language fallbacks
        self.tribal_fallbacks = {
            "santali": "hi",  # Santali -> Hindi
            "mundari": "hi",  # Mundari -> Hindi  
            "ho": "hi",       # Ho -> Hindi
            "kurukh": "hi",   # Kurukh/Oraon -> Hindi
            "kharia": "hi",   # Kharia -> Hindi
            "bhumij": "hi"    # Bhumij -> Hindi
        }
        
    async def initialize(self):
        """Initialize translation models"""
        try:
            logger.info("Initializing translation service...")
            
            # Pre-load high-priority translation models
            priority_pairs = [("en", "hi"), ("hi", "en")]
            
            for pair in priority_pairs:
                try:
                    await self._load_translation_model(pair)
                except Exception as e:
                    logger.warning(f"Failed to preload model for {pair}: {e}")
            
            logger.info("Translation service initialized")
            
        except Exception as e:
            logger.error(f"Failed to initialize translation service: {e}")
            raise
    
    async def _load_translation_model(self, lang_pair: tuple) -> bool:
        """Load translation model for language pair"""
        try:
            if lang_pair in self.models:
                return True
                
            if lang_pair not in self.available_pairs:
                return False
            
            model_name = self.available_pairs[lang_pair]
            logger.info(f"Loading translation model: {model_name}")
            
            # Load model and tokenizer
            tokenizer = MarianTokenizer.from_pretrained(model_name)
            model = MarianMTModel.from_pretrained(model_name)
            model.to(self.device)
            
            self.models[lang_pair] = {
                "model": model,
                "tokenizer": tokenizer,
                "model_name": model_name
            }
            
            logger.info(f"Loaded translation model for {lang_pair}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load translation model for {lang_pair}: {e}")
            return False
    
    async def detect_language(self, text: str) -> str:
        """Detect language of input text"""
        try:
            if not text or len(text.strip()) < 3:
                return "en"  # Default to English for short text
            
            # Use langdetect for detection
            detected = detect(text)
            
            # Map common detection results to our supported languages
            lang_mapping = {
                "hi": "hi",
                "en": "en", 
                "bn": "bn",
                "te": "te",
                "ta": "ta",
                "mr": "mr",
                "gu": "gu",
                "kn": "kn",
                "ml": "ml",
                "pa": "pa",
                "or": "or",
                "ur": "ur"
            }
            
            return lang_mapping.get(detected, "en")
            
        except Exception as e:
            logger.warning(f"Language detection failed: {e}")
            return "en"  # Default to English
    
    async def translate(
        self, 
        text: str, 
        from_lang: str, 
        to_lang: str,
        max_length: int = 512
    ) -> str:
        """Translate text between languages"""
        try:
            if not text or not text.strip():
                return ""
            
            # Handle same language
            if from_lang == to_lang:
                return text
            
            # Handle tribal languages
            if from_lang.lower() in self.tribal_fallbacks:
                logger.info(f"Using fallback for tribal language: {from_lang}")
                from_lang = self.tribal_fallbacks[from_lang.lower()]
                if from_lang == to_lang:
                    return f"[Translated from {from_lang}] {text}"
            
            # Check if we have direct translation
            lang_pair = (from_lang, to_lang)
            
            if lang_pair in self.available_pairs:
                return await self._translate_direct(text, lang_pair, max_length)
            
            # Try reverse translation
            reverse_pair = (to_lang, from_lang)
            if reverse_pair in self.available_pairs:
                logger.info(f"Using reverse translation for {lang_pair}")
                return await self._translate_direct(text, reverse_pair, max_length)
            
            # Use English as intermediate language
            if from_lang != "en" and to_lang != "en":
                logger.info(f"Using English as intermediate language for {from_lang}->{to_lang}")
                
                # First translate to English
                english_pair = (from_lang, "en")
                if english_pair in self.available_pairs:
                    english_text = await self._translate_direct(text, english_pair, max_length)
                    
                    # Then translate from English to target
                    target_pair = ("en", to_lang)
                    if target_pair in self.available_pairs:
                        return await self._translate_direct(english_text, target_pair, max_length)
            
            # Fallback: return original text with note
            logger.warning(f"No translation path available for {from_lang} -> {to_lang}")
            return f"[Translation not available for {from_lang}->{to_lang}] {text}"
            
        except Exception as e:
            logger.error(f"Translation failed for {from_lang}->{to_lang}: {e}")
            return f"[Translation error] {text}"
    
    async def _translate_direct(
        self, 
        text: str, 
        lang_pair: tuple, 
        max_length: int
    ) -> str:
        """Perform direct translation using loaded model"""
        try:
            # Load model if not already loaded
            if lang_pair not in self.models:
                if not await self._load_translation_model(lang_pair):
                    raise Exception(f"Could not load model for {lang_pair}")
            
            model_info = self.models[lang_pair]
            model = model_info["model"]
            tokenizer = model_info["tokenizer"]
            
            # Tokenize input
            inputs = tokenizer(
                text, 
                return_tensors="pt", 
                padding=True, 
                truncation=True,
                max_length=max_length
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Generate translation
            with torch.no_grad():
                translated = model.generate(
                    **inputs,
                    max_length=max_length,
                    num_beams=4,
                    early_stopping=True,
                    do_sample=False
                )
            
            # Decode result
            result = tokenizer.decode(translated[0], skip_special_tokens=True)
            
            return result.strip()
            
        except Exception as e:
            logger.error(f"Direct translation failed for {lang_pair}: {e}")
            raise
    
    async def translate_batch(
        self, 
        texts: List[str], 
        from_lang: str, 
        to_lang: str
    ) -> List[str]:
        """Translate multiple texts efficiently"""
        try:
            if not texts:
                return []
            
            # For small batches, use concurrent translation
            if len(texts) <= 5:
                tasks = [
                    self.translate(text, from_lang, to_lang) 
                    for text in texts
                ]
                return await asyncio.gather(*tasks)
            
            # For larger batches, use batch processing if available
            results = []
            batch_size = 8
            
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                batch_tasks = [
                    self.translate(text, from_lang, to_lang) 
                    for text in batch
                ]
                batch_results = await asyncio.gather(*batch_tasks)
                results.extend(batch_results)
                
                # Small delay to prevent overloading
                await asyncio.sleep(0.1)
            
            return results
            
        except Exception as e:
            logger.error(f"Batch translation failed: {e}")
            return [f"[Translation error] {text}" for text in texts]
    
    @lru_cache(maxsize=128)
    def get_language_name(self, lang_code: str) -> str:
        """Get language name from code"""
        return self.language_map.get(lang_code, lang_code.upper())
    
    def get_supported_languages(self) -> Dict[str, str]:
        """Get all supported languages"""
        return self.language_map.copy()
    
    def get_supported_pairs(self) -> List[tuple]:
        """Get all supported translation pairs"""
        return list(self.available_pairs.keys())
    
    def can_translate(self, from_lang: str, to_lang: str) -> bool:
        """Check if translation is possible between languages"""
        if from_lang == to_lang:
            return True
        
        # Check tribal language fallbacks
        if from_lang.lower() in self.tribal_fallbacks:
            from_lang = self.tribal_fallbacks[from_lang.lower()]
        
        # Direct translation
        if (from_lang, to_lang) in self.available_pairs:
            return True
        
        # Reverse translation  
        if (to_lang, from_lang) in self.available_pairs:
            return True
        
        # English as intermediate
        if from_lang != "en" and to_lang != "en":
            return (
                (from_lang, "en") in self.available_pairs and
                ("en", to_lang) in self.available_pairs
            )
        
        return False
    
    async def translate_with_confidence(
        self, 
        text: str, 
        from_lang: str, 
        to_lang: str
    ) -> Dict[str, Any]:
        """Translate with confidence estimation"""
        try:
            translation = await self.translate(text, from_lang, to_lang)
            
            # Simple confidence heuristic
            confidence = 0.8
            
            if translation.startswith("[Translation"):
                confidence = 0.1
            elif from_lang == to_lang:
                confidence = 1.0
            elif (from_lang, to_lang) in self.available_pairs:
                confidence = 0.9
            elif from_lang in self.tribal_fallbacks:
                confidence = 0.6
            
            return {
                "translation": translation,
                "confidence": confidence,
                "from_language": self.get_language_name(from_lang),
                "to_language": self.get_language_name(to_lang),
                "method": self._get_translation_method(from_lang, to_lang)
            }
            
        except Exception as e:
            logger.error(f"Translation with confidence failed: {e}")
            return {
                "translation": f"[Error] {text}",
                "confidence": 0.0,
                "from_language": from_lang,
                "to_language": to_lang,
                "method": "error",
                "error": str(e)
            }
    
    def _get_translation_method(self, from_lang: str, to_lang: str) -> str:
        """Determine translation method used"""
        if from_lang == to_lang:
            return "no_translation"
        
        if from_lang.lower() in self.tribal_fallbacks:
            return "tribal_fallback"
        
        if (from_lang, to_lang) in self.available_pairs:
            return "direct"
        
        if (to_lang, from_lang) in self.available_pairs:
            return "reverse"
        
        if ((from_lang, "en") in self.available_pairs and 
            ("en", to_lang) in self.available_pairs):
            return "via_english"
        
        return "not_supported"
    
    async def auto_translate(self, text: str, target_lang: str) -> Dict[str, Any]:
        """Auto-detect source language and translate"""
        try:
            source_lang = await self.detect_language(text)
            
            if source_lang == target_lang:
                return {
                    "original_text": text,
                    "translated_text": text,
                    "detected_language": self.get_language_name(source_lang),
                    "target_language": self.get_language_name(target_lang),
                    "translation_needed": False
                }
            
            result = await self.translate_with_confidence(text, source_lang, target_lang)
            
            return {
                "original_text": text,
                "translated_text": result["translation"],
                "detected_language": self.get_language_name(source_lang),
                "target_language": self.get_language_name(target_lang),
                "translation_needed": True,
                "confidence": result["confidence"],
                "method": result["method"]
            }
            
        except Exception as e:
            logger.error(f"Auto translation failed: {e}")
            return {
                "original_text": text,
                "translated_text": f"[Auto-translation error] {text}",
                "detected_language": "unknown",
                "target_language": target_lang,
                "translation_needed": True,
                "confidence": 0.0,
                "error": str(e)
            }
    
    def cleanup_models(self):
        """Free memory by unloading models"""
        try:
            for lang_pair, model_info in self.models.items():
                if "model" in model_info:
                    del model_info["model"]
                if "tokenizer" in model_info:
                    del model_info["tokenizer"]
            
            self.models.clear()
            
            # Clear GPU cache if using CUDA
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            logger.info("Translation models cleaned up")
            
        except Exception as e:
            logger.error(f"Failed to cleanup translation models: {e}")