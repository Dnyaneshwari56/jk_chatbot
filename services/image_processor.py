"""
Image Processing Service
Handles OCR, image captioning, and tourism site identification
"""

import os
import logging
from typing import List, Dict, Any, Optional
import tempfile
import asyncio

import cv2
import numpy as np
from PIL import Image
import pytesseract
from transformers import BlipProcessor, BlipForConditionalGeneration, pipeline
import torch

logger = logging.getLogger(__name__)

class ImageProcessorService:
    """Service for processing images with OCR and captioning"""
    
    def __init__(self):
        self.blip_processor: Optional[BlipProcessor] = None
        self.blip_model: Optional[BlipForConditionalGeneration] = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Tourism-related keywords for context
        self.tourism_keywords = [
            "waterfall", "falls", "temple", "fort", "palace", "museum", "park",
            "lake", "hill", "mountain", "statue", "monument", "heritage", "site",
            "church", "mosque", "architecture", "landscape", "nature", "wildlife",
            "festival", "culture", "traditional", "tribal", "painting", "art",
            "jharkhand", "ranchi", "deoghar", "jamshedpur", "hazaribagh",
            "dassam", "hundru", "jonha", "betla", "palamau", "baidyanath"
        ]
        
        self._setup_tesseract()
        
    def _setup_tesseract(self):
        """Configure Tesseract OCR"""
        # Set Tesseract path for Windows if needed
        tesseract_path = os.getenv("TESSERACT_PATH")
        if tesseract_path and os.path.exists(tesseract_path):
            pytesseract.pytesseract.tesseract_cmd = tesseract_path
        
        # Configure languages
        self.ocr_languages = ["eng", "hin"]  # English and Hindi
        
    async def initialize(self):
        """Initialize image processing models"""
        try:
            logger.info("Initializing BLIP model for image captioning...")
            
            # Initialize BLIP model for image captioning
            model_name = "Salesforce/blip-image-captioning-base"
            self.blip_processor = BlipProcessor.from_pretrained(model_name)
            self.blip_model = BlipForConditionalGeneration.from_pretrained(model_name)
            self.blip_model.to(self.device)
            
            logger.info(f"Image processing models initialized on {self.device}")
            
        except Exception as e:
            logger.error(f"Failed to initialize image processing models: {e}")
            raise
    
    async def process_image(
        self, 
        image_path: str, 
        action: str = "describe",
        target_lang: str = "en"
    ) -> Dict[str, Any]:
        """Process image with OCR and captioning"""
        try:
            logger.info(f"Processing image: {image_path}, action: {action}")
            
            # Load and preprocess image
            image = self._load_and_preprocess_image(image_path)
            if image is None:
                return {"error": "Failed to load image", "ocr_text": "", "captions": []}
            
            # Perform OCR
            ocr_results = await self._perform_ocr(image, target_lang)
            
            # Generate captions
            captions = await self._generate_captions(image, action)
            
            # Extract keywords and context
            context = self._extract_tourism_context(ocr_results["text"], captions)
            
            return {
                "ocr_text": ocr_results["text"],
                "ocr_confidence": ocr_results["confidence"],
                "captions": captions,
                "detected_objects": context["objects"],
                "tourism_keywords": context["keywords"],
                "suggested_sites": context["suggested_sites"],
                "image_quality": self._assess_image_quality(image)
            }
            
        except Exception as e:
            logger.error(f"Failed to process image {image_path}: {e}")
            return {
                "error": str(e),
                "ocr_text": "",
                "captions": [],
                "detected_objects": [],
                "tourism_keywords": [],
                "suggested_sites": []
            }
    
    def _load_and_preprocess_image(self, image_path: str) -> Optional[np.ndarray]:
        """Load and preprocess image for OCR and captioning"""
        try:
            # Load image with OpenCV
            image = cv2.imread(image_path)
            if image is None:
                # Try with PIL
                pil_image = Image.open(image_path)
                image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
            
            # Basic preprocessing
            if image is not None:
                # Resize if too large
                height, width = image.shape[:2]
                if max(height, width) > 1920:
                    scale = 1920 / max(height, width)
                    new_width = int(width * scale)
                    new_height = int(height * scale)
                    image = cv2.resize(image, (new_width, new_height))
                
                # Enhance contrast for OCR
                lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(l)
                enhanced = cv2.merge([l, a, b])
                image = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
            
            return image
            
        except Exception as e:
            logger.error(f"Failed to load/preprocess image {image_path}: {e}")
            return None
    
    async def _perform_ocr(self, image: np.ndarray, target_lang: str) -> Dict[str, Any]:
        """Perform OCR on image"""
        try:
            # Convert to PIL Image for Tesseract
            pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            
            # Configure OCR language
            lang = "eng"
            if target_lang == "hi":
                lang = "hin+eng"
            elif target_lang == "auto":
                lang = "+".join(self.ocr_languages)
            
            # OCR configuration
            config = r'--oem 3 --psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.,!?;:()-\' '
            
            # Extract text
            text = pytesseract.image_to_string(pil_image, lang=lang, config=config)
            
            # Get confidence scores
            data = pytesseract.image_to_data(pil_image, lang=lang, config=config, output_type=pytesseract.Output.DICT)
            
            # Calculate average confidence
            confidences = [int(conf) for conf in data['conf'] if int(conf) > 0]
            avg_confidence = sum(confidences) / len(confidences) if confidences else 0
            
            # Clean text
            clean_text = self._clean_ocr_text(text)
            
            return {
                "text": clean_text,
                "confidence": avg_confidence,
                "word_count": len(clean_text.split()),
                "detected_languages": [lang]
            }
            
        except Exception as e:
            logger.error(f"OCR failed: {e}")
            return {"text": "", "confidence": 0, "word_count": 0, "detected_languages": []}
    
    def _clean_ocr_text(self, text: str) -> str:
        """Clean OCR output text"""
        if not text:
            return ""
        
        # Remove excessive whitespace
        import re
        text = re.sub(r'\s+', ' ', text)
        
        # Remove common OCR artifacts
        text = re.sub(r'[|\\/_~`]', '', text)
        
        # Keep only printable characters
        text = ''.join(char for char in text if char.isprintable())
        
        return text.strip()
    
    async def _generate_captions(self, image: np.ndarray, action: str) -> List[str]:
        """Generate image captions using BLIP"""
        try:
            if not self.blip_model or not self.blip_processor:
                await self.initialize()
            
            # Convert to PIL Image
            pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            
            # Generate captions based on action
            captions = []
            
            if action == "describe":
                # General description
                inputs = self.blip_processor(pil_image, return_tensors="pt").to(self.device)
                out = self.blip_model.generate(**inputs, max_length=50, num_beams=5)
                caption = self.blip_processor.decode(out[0], skip_special_tokens=True)
                captions.append(caption)
                
            elif action == "identify":
                # Tourism site identification
                tourism_prompt = "a photo of a tourist attraction in India:"
                inputs = self.blip_processor(pil_image, tourism_prompt, return_tensors="pt").to(self.device)
                out = self.blip_model.generate(**inputs, max_length=50, num_beams=5)
                caption = self.blip_processor.decode(out[0], skip_special_tokens=True)
                captions.append(caption)
                
            elif action == "story":
                # Story-focused description
                story_prompt = "this historic place tells a story of:"
                inputs = self.blip_processor(pil_image, story_prompt, return_tensors="pt").to(self.device)
                out = self.blip_model.generate(**inputs, max_length=60, num_beams=5)
                caption = self.blip_processor.decode(out[0], skip_special_tokens=True)
                captions.append(caption)
                
            elif action == "history":
                # Historical context
                history_prompt = "this ancient monument represents:"
                inputs = self.blip_processor(pil_image, history_prompt, return_tensors="pt").to(self.device)
                out = self.blip_model.generate(**inputs, max_length=50, num_beams=5)
                caption = self.blip_processor.decode(out[0], skip_special_tokens=True)
                captions.append(caption)
            
            # Filter and enhance captions
            enhanced_captions = []
            for caption in captions:
                enhanced = self._enhance_tourism_caption(caption)
                if enhanced:
                    enhanced_captions.append(enhanced)
            
            return enhanced_captions if enhanced_captions else ["A scenic location"]
            
        except Exception as e:
            logger.error(f"Failed to generate captions: {e}")
            return ["Unable to analyze image content"]
    
    def _enhance_tourism_caption(self, caption: str) -> str:
        """Enhance caption with tourism context"""
        if not caption:
            return ""
        
        # Remove model artifacts
        caption = caption.replace("a photo of", "").replace("an image of", "").strip()
        
        # Add tourism context if keywords detected
        tourism_terms_found = [term for term in self.tourism_keywords if term.lower() in caption.lower()]
        
        if tourism_terms_found:
            return caption + f" (Tourism site featuring: {', '.join(tourism_terms_found[:3])})"
        
        return caption
    
    def _extract_tourism_context(
        self, 
        ocr_text: str, 
        captions: List[str]
    ) -> Dict[str, Any]:
        """Extract tourism-related context from text and captions"""
        try:
            combined_text = (ocr_text + " " + " ".join(captions)).lower()
            
            # Find tourism keywords
            found_keywords = []
            for keyword in self.tourism_keywords:
                if keyword.lower() in combined_text:
                    found_keywords.append(keyword)
            
            # Detect objects/features
            detected_objects = []
            object_patterns = {
                "waterfall": ["fall", "water", "cascade"],
                "temple": ["temple", "shrine", "mandir", "church", "mosque"],
                "fort": ["fort", "fortress", "castle", "palace"],
                "statue": ["statue", "monument", "sculpture"],
                "lake": ["lake", "pond", "water body"],
                "mountain": ["hill", "mountain", "peak", "summit"],
                "wildlife": ["animal", "tiger", "elephant", "deer", "bird"]
            }
            
            for obj_type, patterns in object_patterns.items():
                if any(pattern in combined_text for pattern in patterns):
                    detected_objects.append(obj_type)
            
            # Suggest possible Jharkhand sites
            suggested_sites = []
            jharkhand_sites = {
                "Hundru Falls": ["hundru", "waterfall", "ranchi"],
                "Dassam Falls": ["dassam", "waterfall"],
                "Baidyanath Temple": ["baidyanath", "temple", "deoghar"],
                "Betla National Park": ["betla", "national park", "wildlife"],
                "Jonha Falls": ["jonha", "gautamdhara", "waterfall"],
                "Palamau Fort": ["palamau", "fort"],
                "Ranchi Hill": ["ranchi", "hill", "temple"]
            }
            
            for site_name, site_keywords in jharkhand_sites.items():
                if any(keyword in combined_text for keyword in site_keywords):
                    suggested_sites.append(site_name)
            
            return {
                "keywords": found_keywords[:10],  # Top 10 keywords
                "objects": detected_objects,
                "suggested_sites": suggested_sites,
                "has_tourism_content": len(found_keywords) > 0 or len(detected_objects) > 0
            }
            
        except Exception as e:
            logger.error(f"Failed to extract tourism context: {e}")
            return {"keywords": [], "objects": [], "suggested_sites": [], "has_tourism_content": False}
    
    def _assess_image_quality(self, image: np.ndarray) -> Dict[str, Any]:
        """Assess image quality for processing"""
        try:
            height, width = image.shape[:2]
            
            # Calculate blur score using Laplacian variance
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
            
            # Calculate brightness
            brightness = np.mean(gray)
            
            # Assess quality
            quality_score = 0
            if blur_score > 100:
                quality_score += 30
            if 50 < brightness < 200:
                quality_score += 30
            if width * height > 300000:  # Resolution check
                quality_score += 40
            
            quality_level = "poor"
            if quality_score > 70:
                quality_level = "good"
            elif quality_score > 40:
                quality_level = "fair"
            
            return {
                "quality_level": quality_level,
                "quality_score": quality_score,
                "resolution": f"{width}x{height}",
                "blur_score": float(blur_score),
                "brightness": float(brightness),
                "file_size_pixels": width * height
            }
            
        except Exception as e:
            logger.error(f"Failed to assess image quality: {e}")
            return {
                "quality_level": "unknown",
                "quality_score": 0,
                "resolution": "unknown",
                "blur_score": 0,
                "brightness": 0,
                "file_size_pixels": 0
            }
    
    async def process_multiple_images(
        self, 
        image_paths: List[str],
        action: str = "describe"
    ) -> List[Dict[str, Any]]:
        """Process multiple images concurrently"""
        try:
            tasks = [
                self.process_image(path, action) 
                for path in image_paths
            ]
            
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            processed_results = []
            for i, result in enumerate(results):
                if isinstance(result, Exception):
                    processed_results.append({
                        "error": str(result),
                        "image_path": image_paths[i],
                        "ocr_text": "",
                        "captions": []
                    })
                else:
                    result["image_path"] = image_paths[i]
                    processed_results.append(result)
            
            return processed_results
            
        except Exception as e:
            logger.error(f"Failed to process multiple images: {e}")
            return []
    
    def get_supported_formats(self) -> List[str]:
        """Get list of supported image formats"""
        return [".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"]
    
    def is_supported_format(self, file_path: str) -> bool:
        """Check if file format is supported"""
        return any(file_path.lower().endswith(fmt) for fmt in self.get_supported_formats())