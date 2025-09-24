"""
LLM Provider Service
Handles LLM inference with support for Groq API and local models
"""

import os
import logging
from typing import Dict, Any, Optional, List, Union
import asyncio
import json

import httpx
from groq import AsyncGroq
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
import torch

logger = logging.getLogger(__name__)

class LLMProvider:
    """Service for LLM inference with multiple provider support"""
    
    def __init__(self):
        self.provider = os.getenv("LLM_PROVIDER", "groq").lower()
        self.groq_client: Optional[AsyncGroq] = None
        self.local_model = None
        self.local_tokenizer = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Model configurations
        self.groq_models = {
            "fast": "llama3-8b-8192",
            "balanced": "llama3-70b-8192", 
            "creative": "mixtral-8x7b-32768"
        }
        
        self.local_models = {
            "small": "microsoft/DialoGPT-medium",
            "medium": "microsoft/DialoGPT-large", 
            "large": "microsoft/DialoGPT-large"  # Use same for now
        }
        
        # Prompt templates
        self.templates = self._load_prompt_templates()
        
    def _load_prompt_templates(self) -> Dict[str, str]:
        """Load prompt templates for different tasks"""
        return {
            "tourism_qa": """You are a knowledgeable tourism assistant specializing in Jharkhand, India. 
Use the provided context to answer questions about tourist destinations, attractions, culture, and travel information.

Context from reliable sources:
{context}

Question: {question}

Instructions:
1. Answer based primarily on the provided context
2. Be informative and helpful for tourists
3. Include practical details when available (timings, location, best time to visit)
4. If the context doesn't contain the answer, say so clearly
5. Always cite your sources using [1], [2] format
6. Keep responses concise but complete (max 150 words)

Answer:""",

            "image_description": """Based on the image analysis and any detected text, provide a tourism-focused description.

Image Analysis: {image_analysis}
Detected Text: {detected_text}
Context: {context}

Provide:
1. What this location/attraction appears to be
2. Its significance or historical importance if known
3. Visitor information if available
4. Cultural or religious significance

Response:""",

            "story_narration": """Create an engaging story or narrative about this Jharkhand tourism location.

Location Context: {context}
Historical Information: {historical_info}

Create a compelling narrative that:
1. Tells the story or legend associated with this place
2. Includes historical and cultural context
3. Makes it interesting for tourists
4. Is suitable for audio narration (clear, engaging pace)
5. Length: 2-3 paragraphs

Story:""",

            "site_highlights": """Extract the key highlights and must-see features of this tourism location.

Location Information: {context}

Provide 5-7 key highlights in bullet format:
- Focus on unique features, attractions, activities
- Include practical visitor information
- Mention best times to visit, special events
- Note any cultural or historical significance

Highlights:""",

            "travel_advice": """Provide practical travel advice for visiting this Jharkhand location.

Location: {location}
Context: {context}
User Query: {query}

Provide practical advice covering:
- How to reach the location
- Best time to visit
- What to expect/bring
- Local customs to be aware of
- Nearby attractions
- Safety considerations

Advice:"""
        }
    
    async def initialize(self):
        """Initialize the LLM provider"""
        try:
            logger.info(f"Initializing LLM provider: {self.provider}")
            
            if self.provider == "groq":
                await self._initialize_groq()
            elif self.provider == "local":
                await self._initialize_local_model()
            else:
                raise ValueError(f"Unsupported LLM provider: {self.provider}")
            
            logger.info("LLM provider initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize LLM provider: {e}")
            raise
    
    async def _initialize_groq(self):
        """Initialize Groq client"""
        try:
            api_key = os.getenv("GROQ_API_KEY")
            if not api_key:
                raise ValueError("GROQ_API_KEY not found in environment")
            
            self.groq_client = AsyncGroq(api_key=api_key)
            
            # Test connection
            await self._test_groq_connection()
            
        except Exception as e:
            logger.error(f"Failed to initialize Groq: {e}")
            raise
    
    async def _initialize_local_model(self):
        """Initialize local model"""
        try:
            model_name = os.getenv("LOCAL_MODEL_NAME", "microsoft/DialoGPT-medium")
            logger.info(f"Loading local model: {model_name}")
            
            self.local_tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.local_model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                device_map="auto" if self.device == "cuda" else None
            )
            
            if self.device == "cpu":
                self.local_model.to(self.device)
            
            logger.info("Local model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize local model: {e}")
            raise
    
    async def _test_groq_connection(self):
        """Test Groq API connection"""
        try:
            response = await self.groq_client.chat.completions.create(
                messages=[{"role": "user", "content": "Hello"}],
                model=self.groq_models["fast"],
                max_tokens=10
            )
            logger.info("Groq connection test successful")
        except Exception as e:
            logger.error(f"Groq connection test failed: {e}")
            raise
    
    async def generate_response(
        self,
        prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.7,
        model_type: str = "balanced"
    ) -> Dict[str, Any]:
        """Generate response using configured LLM provider"""
        try:
            if self.provider == "groq":
                return await self._generate_groq_response(
                    prompt, max_tokens, temperature, model_type
                )
            elif self.provider == "local":
                return await self._generate_local_response(
                    prompt, max_tokens, temperature
                )
            else:
                raise ValueError(f"Unsupported provider: {self.provider}")
                
        except Exception as e:
            logger.error(f"Response generation failed: {e}")
            return {
                "text": "I apologize, but I'm currently unable to process your request. Please try again later.",
                "confidence": 0.0,
                "provider": self.provider,
                "error": str(e)
            }
    
    async def _generate_groq_response(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float,
        model_type: str
    ) -> Dict[str, Any]:
        """Generate response using Groq API"""
        try:
            model_name = self.groq_models.get(model_type, self.groq_models["balanced"])
            
            response = await self.groq_client.chat.completions.create(
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful tourism assistant for Jharkhand, India. Provide accurate, helpful, and engaging information about tourist destinations, culture, and travel advice."
                    },
                    {
                        "role": "user", 
                        "content": prompt
                    }
                ],
                model=model_name,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=0.9,
                stream=False
            )
            
            content = response.choices[0].message.content
            
            return {
                "text": content,
                "confidence": 0.8,  # Groq generally reliable
                "provider": "groq",
                "model": model_name,
                "usage": {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens
                }
            }
            
        except Exception as e:
            logger.error(f"Groq response generation failed: {e}")
            raise
    
    async def _generate_local_response(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float
    ) -> Dict[str, Any]:
        """Generate response using local model"""
        try:
            # Tokenize input
            inputs = self.local_tokenizer.encode(
                prompt, 
                return_tensors="pt",
                truncation=True,
                max_length=1024
            ).to(self.device)
            
            # Generate response
            with torch.no_grad():
                outputs = self.local_model.generate(
                    inputs,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    do_sample=True,
                    top_p=0.9,
                    pad_token_id=self.local_tokenizer.eos_token_id
                )
            
            # Decode response
            response_text = self.local_tokenizer.decode(
                outputs[0][inputs.shape[-1]:], 
                skip_special_tokens=True
            )
            
            return {
                "text": response_text.strip(),
                "confidence": 0.6,  # Local models may be less reliable
                "provider": "local",
                "model": "local_model",
                "tokens_generated": len(outputs[0]) - len(inputs[0])
            }
            
        except Exception as e:
            logger.error(f"Local model response generation failed: {e}")
            raise
    
    async def process_tourism_query(
        self,
        question: str,
        context: str,
        user_language: str = "en"
    ) -> Dict[str, Any]:
        """Process tourism-related query with context"""
        try:
            # Build prompt using template
            prompt = self.templates["tourism_qa"].format(
                context=context[:2000],  # Limit context length
                question=question
            )
            
            # Generate response
            response = await self.generate_response(
                prompt=prompt,
                max_tokens=256,
                temperature=0.6,
                model_type="balanced"
            )
            
            # Post-process response
            processed_response = self._post_process_response(
                response["text"], 
                "tourism_qa"
            )
            
            return {
                "answer": processed_response,
                "confidence": response.get("confidence", 0.5),
                "sources_used": self._extract_source_citations(processed_response),
                "provider": response.get("provider"),
                "language": user_language
            }
            
        except Exception as e:
            logger.error(f"Tourism query processing failed: {e}")
            return {
                "answer": "I apologize, but I couldn't process your tourism query at the moment.",
                "confidence": 0.0,
                "sources_used": [],
                "error": str(e)
            }
    
    async def generate_image_description(
        self,
        image_analysis: str,
        detected_text: str,
        context: str
    ) -> Dict[str, Any]:
        """Generate tourism description for image"""
        try:
            prompt = self.templates["image_description"].format(
                image_analysis=image_analysis,
                detected_text=detected_text,
                context=context[:1000]
            )
            
            response = await self.generate_response(
                prompt=prompt,
                max_tokens=200,
                temperature=0.7,
                model_type="creative"
            )
            
            return {
                "description": response["text"],
                "confidence": response.get("confidence", 0.5),
                "provider": response.get("provider")
            }
            
        except Exception as e:
            logger.error(f"Image description generation failed: {e}")
            return {
                "description": "Unable to generate description for this image.",
                "confidence": 0.0,
                "error": str(e)
            }
    
    async def create_story_narration(
        self,
        context: str,
        historical_info: str = ""
    ) -> Dict[str, Any]:
        """Create story narration for a location"""
        try:
            prompt = self.templates["story_narration"].format(
                context=context[:1500],
                historical_info=historical_info[:500]
            )
            
            response = await self.generate_response(
                prompt=prompt,
                max_tokens=300,
                temperature=0.8,
                model_type="creative"
            )
            
            return {
                "story": response["text"],
                "confidence": response.get("confidence", 0.5),
                "provider": response.get("provider")
            }
            
        except Exception as e:
            logger.error(f"Story narration generation failed: {e}")
            return {
                "story": "Unable to create story for this location.",
                "confidence": 0.0,
                "error": str(e)
            }
    
    async def extract_site_highlights(
        self,
        context: str
    ) -> Dict[str, Any]:
        """Extract key highlights from site information"""
        try:
            prompt = self.templates["site_highlights"].format(
                context=context[:1500]
            )
            
            response = await self.generate_response(
                prompt=prompt,
                max_tokens=200,
                temperature=0.5,
                model_type="balanced"
            )
            
            # Parse highlights from response
            highlights = self._parse_highlights(response["text"])
            
            return {
                "highlights": highlights,
                "confidence": response.get("confidence", 0.5),
                "provider": response.get("provider")
            }
            
        except Exception as e:
            logger.error(f"Highlights extraction failed: {e}")
            return {
                "highlights": [],
                "confidence": 0.0,
                "error": str(e)
            }
    
    def _post_process_response(self, response: str, template_type: str) -> str:
        """Post-process LLM response for better quality"""
        try:
            # Remove common LLM artifacts
            response = response.strip()
            
            # Remove template leakage
            artifacts = [
                "Answer:", "Response:", "Here's the answer:",
                "Based on the context:", "According to the information:"
            ]
            
            for artifact in artifacts:
                if response.startswith(artifact):
                    response = response[len(artifact):].strip()
            
            # Ensure proper punctuation
            if response and not response.endswith(('.', '!', '?')):
                response += '.'
            
            return response
            
        except Exception as e:
            logger.error(f"Response post-processing failed: {e}")
            return response
    
    def _extract_source_citations(self, text: str) -> List[int]:
        """Extract source citation numbers from text"""
        import re
        
        try:
            citations = re.findall(r'\[(\d+)\]', text)
            return [int(c) for c in citations]
        except:
            return []
    
    def _parse_highlights(self, text: str) -> List[str]:
        """Parse bullet points from highlights text"""
        try:
            lines = text.split('\n')
            highlights = []
            
            for line in lines:
                line = line.strip()
                if line.startswith(('•', '-', '*', '1.', '2.', '3.', '4.', '5.')):
                    # Remove bullet point markers
                    clean_line = re.sub(r'^[•\-*\d\.]\s*', '', line).strip()
                    if clean_line:
                        highlights.append(clean_line)
            
            return highlights[:7]  # Max 7 highlights
            
        except Exception as e:
            logger.error(f"Highlights parsing failed: {e}")
            return []
    
    async def get_model_info(self) -> Dict[str, Any]:
        """Get information about current model configuration"""
        try:
            info = {
                "provider": self.provider,
                "device": self.device,
                "available_templates": list(self.templates.keys())
            }
            
            if self.provider == "groq":
                info["available_models"] = self.groq_models
                info["status"] = "connected" if self.groq_client else "disconnected"
            elif self.provider == "local":
                info["model_loaded"] = self.local_model is not None
                info["tokenizer_loaded"] = self.local_tokenizer is not None
            
            return info
            
        except Exception as e:
            logger.error(f"Failed to get model info: {e}")
            return {"error": str(e)}
    
    def switch_provider(self, new_provider: str):
        """Switch LLM provider (requires reinitialization)"""
        try:
            if new_provider not in ["groq", "local"]:
                raise ValueError(f"Unsupported provider: {new_provider}")
            
            self.provider = new_provider
            logger.info(f"Switched to provider: {new_provider}")
            
            # Note: Requires calling initialize() again
            
        except Exception as e:
            logger.error(f"Failed to switch provider: {e}")
            raise