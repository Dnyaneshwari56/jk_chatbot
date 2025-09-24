"""
Text-to-Speech Service
Handles audio narration generation using Coqui TTS
"""

import os
import logging
import asyncio
import tempfile
import hashlib
from typing import Dict, Any, Optional, List
from datetime import datetime, timedelta
from pathlib import Path

import torch
from TTS.api import TTS
from pydub import AudioSegment
import numpy as np

logger = logging.getLogger(__name__)

class TTSService:
    """Service for generating audio narrations"""
    
    def __init__(self):
        self.tts_models: Dict[str, TTS] = {}
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.audio_storage_path = os.getenv("TTS_STORAGE_PATH", "audio_cache")
        self.max_cache_age_days = 7
        
        # Language-specific TTS models
        self.model_configs = {
            "en": {
                "model_name": "tts_models/en/ljspeech/tacotron2-DDC",
                "vocoder": "vocoder_models/en/ljspeech/hifigan_v2"
            },
            "hi": {
                "model_name": "tts_models/hi/male/tacotron2",
                "vocoder": None  # Use default
            },
            "multi": {
                "model_name": "tts_models/multilingual/multi-dataset/your_tts",
                "vocoder": None
            }
        }
        
        # Audio quality settings
        self.audio_settings = {
            "sample_rate": 22050,
            "format": "mp3",
            "bitrate": "128k",
            "normalize": True
        }
        
        self._ensure_storage_dir()
        
    def _ensure_storage_dir(self):
        """Ensure audio storage directory exists"""
        try:
            Path(self.audio_storage_path).mkdir(parents=True, exist_ok=True)
            logger.info(f"Audio storage directory: {self.audio_storage_path}")
        except Exception as e:
            logger.error(f"Failed to create audio storage directory: {e}")
    
    async def initialize(self):
        """Initialize TTS models"""
        try:
            logger.info("Initializing TTS service...")
            
            # Load English model first (most common)
            await self._load_tts_model("en")
            
            logger.info("TTS service initialized")
            
        except Exception as e:
            logger.error(f"Failed to initialize TTS service: {e}")
            raise
    
    async def _load_tts_model(self, language: str) -> bool:
        """Load TTS model for specific language"""
        try:
            if language in self.tts_models:
                return True
            
            config = self.model_configs.get(language)
            if not config:
                # Fall back to multilingual model
                config = self.model_configs.get("multi")
                if not config:
                    return False
            
            logger.info(f"Loading TTS model for {language}: {config['model_name']}")
            
            # Load TTS model
            tts = TTS(
                model_name=config["model_name"],
                vocoder_name=config.get("vocoder"),
                gpu=(self.device == "cuda")
            )
            
            self.tts_models[language] = tts
            logger.info(f"TTS model loaded for {language}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load TTS model for {language}: {e}")
            return False
    
    async def generate_audio(
        self, 
        text: str, 
        language: str = "en",
        user_id: str = "default",
        voice_style: str = "narration"
    ) -> Optional[str]:
        """Generate audio from text"""
        try:
            if not text or len(text.strip()) < 2:
                logger.warning("Text too short for TTS generation")
                return None
            
            # Generate cache key
            cache_key = self._generate_cache_key(text, language, voice_style)
            
            # Check if audio exists in cache
            cached_path = await self._get_cached_audio(cache_key)
            if cached_path:
                return cached_path
            
            logger.info(f"Generating TTS audio for {language}: {text[:50]}...")
            
            # Load model if not already loaded
            if language not in self.tts_models:
                if not await self._load_tts_model(language):
                    # Fall back to English if language not supported
                    language = "en"
                    if not await self._load_tts_model(language):
                        logger.error("No TTS models available")
                        return None
            
            # Preprocess text for better TTS
            processed_text = self._preprocess_text(text, language)
            
            # Generate speech
            tts = self.tts_models[language]
            
            # Create temporary WAV file
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_wav:
                tmp_wav_path = tmp_wav.name
            
            # Generate audio
            if language == "multi":
                # For multilingual model, specify speaker/language
                tts.tts_to_file(
                    text=processed_text,
                    file_path=tmp_wav_path,
                    speaker_wav=None,  # Can add reference speaker
                    language=self._map_language_code(language)
                )
            else:
                tts.tts_to_file(
                    text=processed_text,
                    file_path=tmp_wav_path
                )
            
            # Post-process audio
            final_audio_path = await self._post_process_audio(
                tmp_wav_path, 
                cache_key,
                voice_style
            )
            
            # Cleanup temp file
            try:
                os.unlink(tmp_wav_path)
            except:
                pass
            
            return final_audio_path
            
        except Exception as e:
            logger.error(f"TTS generation failed: {e}")
            return None
    
    def _preprocess_text(self, text: str, language: str) -> str:
        """Preprocess text for better TTS output"""
        try:
            # Remove URLs and technical terms
            import re
            
            # Replace URLs with "website link"
            text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', 
                         'website link', text)
            
            # Replace email addresses
            text = re.sub(r'\S+@\S+', 'email address', text)
            
            # Expand common abbreviations
            abbreviations = {
                "e.g.": "for example",
                "i.e.": "that is", 
                "etc.": "etcetera",
                "vs.": "versus",
                "Mr.": "Mister",
                "Mrs.": "Misses",
                "Dr.": "Doctor"
            }
            
            for abbr, full in abbreviations.items():
                text = text.replace(abbr, full)
            
            # Add pauses for better narration
            text = text.replace(". ", ". <break time='0.5s'/> ")
            text = text.replace("! ", "! <break time='0.3s'/> ")
            text = text.replace("? ", "? <break time='0.3s'/> ")
            
            # Limit length to prevent very long audio
            if len(text) > 1000:
                sentences = text.split('. ')
                text = '. '.join(sentences[:10]) + '.'  # First 10 sentences
                if len(sentences) > 10:
                    text += " <break time='1s'/> And more information is available."
            
            return text.strip()
            
        except Exception as e:
            logger.error(f"Text preprocessing failed: {e}")
            return text
    
    def _map_language_code(self, lang_code: str) -> str:
        """Map language codes for TTS models"""
        mapping = {
            "en": "en",
            "hi": "hi", 
            "multi": "en"  # Default for multilingual
        }
        return mapping.get(lang_code, "en")
    
    async def _post_process_audio(
        self, 
        input_path: str, 
        cache_key: str,
        voice_style: str
    ) -> str:
        """Post-process generated audio"""
        try:
            # Load audio with pydub
            audio = AudioSegment.from_wav(input_path)
            
            # Apply processing based on voice style
            if voice_style == "narration":
                # Slower pace for narration
                audio = audio._spawn(audio.raw_data, overrides={
                    "frame_rate": int(audio.frame_rate * 0.95)
                }).set_frame_rate(audio.frame_rate)
                
            elif voice_style == "announcement":
                # Clearer, more formal
                audio = audio.normalize()
                
            # Normalize volume
            if self.audio_settings["normalize"]:
                audio = audio.normalize()
            
            # Add fade in/out
            audio = audio.fade_in(100).fade_out(200)
            
            # Generate output path
            output_path = os.path.join(
                self.audio_storage_path, 
                f"{cache_key}.{self.audio_settings['format']}"
            )
            
            # Export to desired format
            if self.audio_settings["format"] == "mp3":
                audio.export(
                    output_path,
                    format="mp3",
                    bitrate=self.audio_settings["bitrate"]
                )
            else:
                audio.export(output_path, format=self.audio_settings["format"])
            
            logger.info(f"Audio saved: {output_path}")
            return output_path
            
        except Exception as e:
            logger.error(f"Audio post-processing failed: {e}")
            return input_path
    
    def _generate_cache_key(self, text: str, language: str, voice_style: str) -> str:
        """Generate cache key for audio"""
        content = f"{text}_{language}_{voice_style}_{datetime.now().strftime('%Y-%m-%d')}"
        return hashlib.md5(content.encode()).hexdigest()
    
    async def _get_cached_audio(self, cache_key: str) -> Optional[str]:
        """Get cached audio file if exists and not expired"""
        try:
            cache_path = os.path.join(
                self.audio_storage_path, 
                f"{cache_key}.{self.audio_settings['format']}"
            )
            
            if os.path.exists(cache_path):
                # Check if file is not too old
                file_time = datetime.fromtimestamp(os.path.getmtime(cache_path))
                if datetime.now() - file_time < timedelta(days=self.max_cache_age_days):
                    logger.info(f"Using cached audio: {cache_path}")
                    return cache_path
                else:
                    # Remove expired file
                    try:
                        os.unlink(cache_path)
                    except:
                        pass
            
            return None
            
        except Exception as e:
            logger.error(f"Failed to check audio cache: {e}")
            return None
    
    async def generate_story_narration(
        self, 
        story_content: str,
        language: str = "en",
        include_intro: bool = True
    ) -> Optional[str]:
        """Generate story-style narration"""
        try:
            # Add narrative elements
            if include_intro:
                intro = "Here is a story about this place. "
                story_content = intro + story_content
            
            # Add appropriate pauses for storytelling
            story_content = story_content.replace(". ", ". <break time='1s'/> ")
            
            return await self.generate_audio(
                text=story_content,
                language=language,
                voice_style="narration"
            )
            
        except Exception as e:
            logger.error(f"Story narration generation failed: {e}")
            return None
    
    async def generate_site_highlights(
        self, 
        highlights: List[str],
        language: str = "en"
    ) -> Optional[str]:
        """Generate audio for site highlights"""
        try:
            if not highlights:
                return None
            
            # Format highlights
            intro = "Here are the key highlights of this place. "
            content_parts = [intro]
            
            for i, highlight in enumerate(highlights[:5], 1):  # Max 5 highlights
                content_parts.append(f"Point {i}: {highlight}. <break time='0.8s'/>")
            
            full_content = " ".join(content_parts)
            
            return await self.generate_audio(
                text=full_content,
                language=language,
                voice_style="announcement"
            )
            
        except Exception as e:
            logger.error(f"Highlights narration generation failed: {e}")
            return None
    
    async def generate_multilingual_audio(
        self,
        text: str,
        languages: List[str]
    ) -> Dict[str, Optional[str]]:
        """Generate audio in multiple languages"""
        try:
            results = {}
            
            tasks = [
                self.generate_audio(text, lang) 
                for lang in languages
            ]
            
            audio_files = await asyncio.gather(*tasks, return_exceptions=True)
            
            for lang, audio_file in zip(languages, audio_files):
                if isinstance(audio_file, Exception):
                    results[lang] = None
                    logger.error(f"Failed to generate audio for {lang}: {audio_file}")
                else:
                    results[lang] = audio_file
            
            return results
            
        except Exception as e:
            logger.error(f"Multilingual audio generation failed: {e}")
            return {lang: None for lang in languages}
    
    def cleanup_expired_audio(self):
        """Clean up expired audio files"""
        try:
            if not os.path.exists(self.audio_storage_path):
                return
            
            cutoff_time = datetime.now() - timedelta(days=self.max_cache_age_days)
            removed_count = 0
            
            for filename in os.listdir(self.audio_storage_path):
                file_path = os.path.join(self.audio_storage_path, filename)
                
                try:
                    if os.path.isfile(file_path):
                        file_time = datetime.fromtimestamp(os.path.getmtime(file_path))
                        if file_time < cutoff_time:
                            os.unlink(file_path)
                            removed_count += 1
                except Exception as e:
                    logger.warning(f"Failed to remove expired file {filename}: {e}")
            
            logger.info(f"Cleaned up {removed_count} expired audio files")
            
        except Exception as e:
            logger.error(f"Audio cleanup failed: {e}")
    
    def get_audio_url(self, audio_path: str, base_url: str = "") -> str:
        """Generate public URL for audio file"""
        try:
            if not audio_path or not os.path.exists(audio_path):
                return ""
            
            # Extract filename from path
            filename = os.path.basename(audio_path)
            
            # Generate URL
            if base_url:
                return f"{base_url.rstrip('/')}/audio/{filename}"
            else:
                return f"/api/v1/audio/{filename}"
            
        except Exception as e:
            logger.error(f"Failed to generate audio URL: {e}")
            return ""
    
    def get_audio_info(self, audio_path: str) -> Dict[str, Any]:
        """Get audio file information"""
        try:
            if not audio_path or not os.path.exists(audio_path):
                return {}
            
            # Get file stats
            stat = os.stat(audio_path)
            
            # Get audio duration using pydub
            try:
                audio = AudioSegment.from_file(audio_path)
                duration_seconds = len(audio) / 1000.0
            except:
                duration_seconds = 0
            
            return {
                "file_path": audio_path,
                "file_size_bytes": stat.st_size,
                "file_size_mb": round(stat.st_size / (1024*1024), 2),
                "duration_seconds": round(duration_seconds, 1),
                "format": self.audio_settings["format"],
                "created_at": datetime.fromtimestamp(stat.st_ctime).isoformat(),
                "modified_at": datetime.fromtimestamp(stat.st_mtime).isoformat()
            }
            
        except Exception as e:
            logger.error(f"Failed to get audio info: {e}")
            return {}
    
    def get_supported_languages(self) -> List[str]:
        """Get list of supported languages"""
        return list(self.model_configs.keys())
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get audio cache statistics"""
        try:
            if not os.path.exists(self.audio_storage_path):
                return {"total_files": 0, "total_size_mb": 0}
            
            total_files = 0
            total_size = 0
            
            for filename in os.listdir(self.audio_storage_path):
                file_path = os.path.join(self.audio_storage_path, filename)
                if os.path.isfile(file_path):
                    total_files += 1
                    total_size += os.path.getsize(file_path)
            
            return {
                "total_files": total_files,
                "total_size_mb": round(total_size / (1024*1024), 2),
                "storage_path": self.audio_storage_path,
                "max_age_days": self.max_cache_age_days
            }
            
        except Exception as e:
            logger.error(f"Failed to get cache stats: {e}")
            return {"error": str(e)}