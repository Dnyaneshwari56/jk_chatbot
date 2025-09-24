# Jharkhand Tourism Multilingual Multimedia Chatbot Service

A production-ready FastAPI service that powers a multilingual, multimedia tourism assistant for Jharkhand, India. The service combines vector search, LLM generation, image processing, audio narration, and translation to provide comprehensive tourism information.

## 🌟 Features

- **Multilingual Support**: Hindi, English, and tribal language fallbacks
- **Image Processing**: OCR, captioning, and tourism site identification  
- **Audio Narration**: TTS-generated stories and site descriptions
- **RAG Pipeline**: Retrieval-augmented generation with source attribution
- **Web Scraping**: Automated content extraction from tourism websites
- **Vector Search**: Semantic search using Qdrant vector database
- **Flexible LLM**: Support for both Groq API and local models

## 🏗️ Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   React App     │────│   FastAPI       │────│   Qdrant DB     │
│   (Frontend)    │    │   (API Layer)   │    │   (Vectors)     │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                              │
                ┌─────────────┼─────────────┐
                │             │             │
        ┌───────▼────┐ ┌──────▼──────┐ ┌───▼────┐
        │    LLM     │ │   Image     │ │  TTS   │
        │ (Groq/Local)│ │ Processing  │ │Service │
        └────────────┘ └─────────────┘ └────────┘
                │             │             │
        ┌───────▼────┐ ┌──────▼──────┐ ┌───▼────┐
        │Translation │ │   Web       │ │Audio   │
        │  Service   │ │  Scraper    │ │Storage │
        └────────────┘ └─────────────┘ └────────┘
```

## 📋 Requirements

### System Dependencies
- Python 3.9+
- Tesseract OCR
- FFmpeg (for audio processing)
- Docker & Docker Compose (for deployment)

### Python Dependencies
All dependencies are listed in `requirements.txt`. Key packages include:
- FastAPI + Uvicorn
- Qdrant client
- Sentence Transformers
- Groq API client
- TTS (Coqui)
- OpenCV, Tesseract
- Beautiful Soup, Scrapy

## 🚀 Quick Start

### 1. Clone and Setup

```bash
git clone <repository-url>
cd jharkhand_chatbot_service

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment Variables

Create a `.env` file in the project root:

```env
# Core Configuration
HOST=0.0.0.0
PORT=8000
ENVIRONMENT=development
CORS_ORIGINS=http://localhost:3000,http://localhost:8080

# Vector Database
QDRANT_URL=http://localhost:6333
QDRANT_API_KEY=your_qdrant_key_here

# LLM Configuration
LLM_PROVIDER=groq  # or 'local'
GROQ_API_KEY=your_groq_key_here
LOCAL_MODEL_NAME=microsoft/DialoGPT-medium

# Embedding Model
EMBEDDING_MODEL=sentence-transformers/all-mpnet-base-v2

# TTS Configuration  
TTS_STORAGE_PATH=./audio_cache

# Image Processing
TESSERACT_PATH=C:\Program Files\Tesseract-OCR\tesseract.exe  # Windows

# Admin API
SCRAPE_API_KEY=your_admin_key_here
```

### 3. Start Services

#### Option A: Docker Compose (Recommended)
```bash
docker-compose up -d
```

#### Option B: Manual Setup
1. Start Qdrant:
```bash
docker run -p 6333:6333 qdrant/qdrant
```

2. Start the service:
```bash
python jh_chatbot_service.py
```

### 4. Verify Installation

Visit `http://localhost:8000/docs` to see the interactive API documentation.

Check health: `GET http://localhost:8000/api/v1/health`

## 📚 API Endpoints

### Core Endpoints

#### 1. Query Processing
```http
POST /api/v1/query
Content-Type: application/json

{
  "text": "Tell me about Hundru Falls",
  "lang": "en",
  "reply_audio": true,
  "user_id": "optional_user_id"
}
```

**Response:**
```json
{
  "answer_text": "Hundru Falls is a spectacular waterfall...",
  "sources": [
    {
      "id": 1,
      "title": "Hundru Falls - Tourism Info",
      "url": "https://example.com",
      "score": 0.89,
      "source_type": "government"
    }
  ],
  "confidence": 0.85,
  "audio_url": "/api/v1/audio/abc123.mp3"
}
```

#### 2. Image Processing
```http
POST /api/v1/image
Content-Type: multipart/form-data

file: [image_file]
lang: en
action: describe  # or 'identify', 'story', 'history'
```

**Response:**
```json
{
  "text": "This appears to be Baidyanath Temple...",
  "ocr_text": "श्री बैद्यनाथ धाम",
  "captions": ["ancient temple", "pilgrimage site"],
  "matched_sources": [...],
  "audio_url": null
}
```

#### 3. Translation
```http
POST /api/v1/translate
Content-Type: application/json

{
  "text": "यह झरना बहुत सुंदर है",
  "from_lang": "auto",
  "to_lang": "en"
}
```

**Response:**
```json
{
  "translated_text": "This waterfall is very beautiful",
  "detected_language": "Hindi"
}
```

#### 4. Content Scraping (Admin)
```http
POST /api/v1/scrape?api_key=your_admin_key
Content-Type: application/json

{
  "url": "https://tourism.jharkhand.gov.in/Home",
  "priority": 1
}
```

#### 5. Health Check
```http
GET /api/v1/health
```

## 🔧 Configuration

### Environment Variables

| Variable | Description | Default | Required |
|----------|-------------|---------|----------|
| `LLM_PROVIDER` | LLM provider (groq/local) | groq | Yes |
| `GROQ_API_KEY` | Groq API key | - | If using Groq |
| `QDRANT_URL` | Qdrant database URL | http://localhost:6333 | Yes |
| `QDRANT_API_KEY` | Qdrant API key | - | Optional |
| `EMBEDDING_MODEL` | Sentence transformer model | all-mpnet-base-v2 | No |
| `TTS_STORAGE_PATH` | Audio file storage path | ./audio_cache | No |
| `TESSERACT_PATH` | Tesseract executable path | - | Yes |
| `SCRAPE_API_KEY` | Admin scraping API key | - | Yes |

### Model Configuration

The service supports multiple models:

**LLM Providers:**
- **Groq**: Fast inference with Llama3/Mixtral models
- **Local**: Self-hosted models (DialoGPT, Llama, etc.)

**TTS Models:**
- English: Tacotron2 + HiFiGAN  
- Hindi: Tacotron2
- Multilingual: YourTTS

**Translation Models:**
- Helsinki-NLP MarianMT models for 12+ language pairs
- Tribal language fallbacks to Hindi

## 🎯 Usage Examples

### React Integration

```jsx
import React, { useState } from 'react';

const TourismChatbot = () => {
  const [query, setQuery] = useState('');
  const [response, setResponse] = useState(null);
  const [loading, setLoading] = useState(false);

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    
    try {
      const res = await fetch('/api/v1/query', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          text: query,
          lang: 'en',
          reply_audio: true
        })
      });
      
      const data = await res.json();
      setResponse(data);
    } catch (error) {
      console.error('Error:', error);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="chatbot-container">
      <form onSubmit={handleSubmit}>
        <input
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Ask about Jharkhand tourism..."
          disabled={loading}
        />
        <button type="submit" disabled={loading}>
          {loading ? 'Processing...' : 'Ask'}
        </button>
      </form>
      
      {response && (
        <div className="response">
          <p>{response.answer_text}</p>
          
          {response.audio_url && (
            <audio controls>
              <source src={response.audio_url} type="audio/mpeg" />
            </audio>
          )}
          
          <div className="sources">
            <h4>Sources:</h4>
            {response.sources.map((source, idx) => (
              <div key={idx} className="source">
                <a href={source.url} target="_blank" rel="noopener noreferrer">
                  {source.title}
                </a>
                <span className="score">({source.score.toFixed(2)})</span>
              </div>
            ))}
          </div>
          
          <div className="confidence">
            Confidence: {(response.confidence * 100).toFixed(1)}%
          </div>
        </div>
      )}
    </div>
  );
};

export default TourismChatbot;
```

### Image Upload Component

```jsx
const ImageUpload = () => {
  const [selectedFile, setSelectedFile] = useState(null);
  const [result, setResult] = useState(null);

  const handleImageUpload = async (file) => {
    const formData = new FormData();
    formData.append('file', file);
    formData.append('lang', 'en');
    formData.append('action', 'identify');

    try {
      const response = await fetch('/api/v1/image', {
        method: 'POST',
        body: formData
      });
      
      const data = await response.json();
      setResult(data);
    } catch (error) {
      console.error('Error uploading image:', error);
    }
  };

  return (
    <div>
      <input
        type="file"
        accept="image/*"
        onChange={(e) => {
          const file = e.target.files[0];
          if (file) {
            setSelectedFile(file);
            handleImageUpload(file);
          }
        }}
      />
      
      {result && (
        <div className="image-result">
          <h3>Image Analysis:</h3>
          <p>{result.text}</p>
          
          {result.ocr_text && (
            <div>
              <h4>Detected Text:</h4>
              <p>{result.ocr_text}</p>
            </div>
          )}
          
          {result.captions.length > 0 && (
            <div>
              <h4>Captions:</h4>
              <ul>
                {result.captions.map((caption, idx) => (
                  <li key={idx}>{caption}</li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
```

## 🚀 Deployment

### Production Deployment with Docker

1. **Create production environment file:**

```env
# .env.production
ENVIRONMENT=production
LLM_PROVIDER=groq
GROQ_API_KEY=your_production_groq_key
QDRANT_URL=https://your-qdrant-cluster.com
QDRANT_API_KEY=your_production_qdrant_key
CORS_ORIGINS=https://yourdomain.com
```

2. **Deploy with Docker Compose:**

```bash
docker-compose -f docker-compose.prod.yml up -d
```

### Scaling Considerations

**Horizontal Scaling:**
- Use multiple service replicas behind a load balancer
- Shared Qdrant cluster for vector search
- Redis for caching responses

**Resource Requirements:**
- **Minimum**: 4GB RAM, 2 CPU cores
- **Recommended**: 8GB RAM, 4 CPU cores
- **With local LLM**: 16GB+ RAM, GPU recommended

**Performance Optimization:**
- Enable model caching
- Use response caching for common queries
- Implement request queuing for image processing
- Regular cleanup of expired audio files

## 🧪 Testing

### Running Tests

```bash
# Install test dependencies
pip install pytest pytest-asyncio httpx

# Run all tests
pytest tests/

# Run specific test file
pytest tests/test_endpoints.py

# Run with coverage
pytest tests/ --cov=services --cov-report=html
```

### Example Tests

```python
import pytest
from fastapi.testclient import TestClient
from jh_chatbot_service import app

client = TestClient(app)

def test_health_endpoint():
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "services" in data

def test_query_endpoint():
    response = client.post(
        "/api/v1/query",
        json={
            "text": "Tell me about Ranchi",
            "lang": "en",
            "reply_audio": False
        }
    )
    assert response.status_code == 200
    data = response.json()
    assert "answer_text" in data
    assert "sources" in data
    assert "confidence" in data

@pytest.mark.asyncio
async def test_translation_service():
    from services.translator import TranslationService
    
    translator = TranslationService()
    await translator.initialize()
    
    result = await translator.translate(
        "Hello", "en", "hi"
    )
    assert result is not None
    assert len(result) > 0
```

## 🔒 Security

### API Security
- Admin endpoints protected with API keys
- Rate limiting on all endpoints
- Input validation and sanitization
- CORS protection

### Data Security
- No persistent storage of user queries
- Temporary file cleanup
- Secure environment variable handling
- Optional API key rotation

### Content Security
- Web scraping respects robots.txt
- Content filtering for inappropriate material
- Source attribution and copyright compliance

## 📊 Monitoring

### Health Checks
The service provides comprehensive health monitoring:

```python
# Health check response
{
  "status": "healthy",
  "services": {
    "qdrant": "healthy",
    "llm_provider": "healthy", 
    "translator": "healthy",
    "image_processor": "healthy",
    "tts": "healthy"
  },
  "timestamp": "2024-01-15T10:30:00Z"
}
```

### Metrics to Monitor
- Response time per endpoint
- LLM token usage (if using Groq)
- Vector search performance
- Audio generation success rate
- Memory usage and model loading times

### Logging
Structured logging with different levels:
- INFO: Normal operations
- WARNING: Fallback behaviors
- ERROR: Failed operations
- DEBUG: Detailed debugging info

## 🤝 Contributing

### Development Setup

1. Fork the repository
2. Create a feature branch: `git checkout -b feature-name`
3. Make your changes
4. Add tests for new functionality
5. Run tests: `pytest`
6. Submit a pull request

### Code Style
- Follow PEP 8 guidelines
- Use type hints
- Add docstrings for all public methods
- Keep functions focused and small

### Adding New Features

**New Language Support:**
1. Add translation models to `translator.py`
2. Update TTS models in `tts_service.py`
3. Test with sample content

**New LLM Providers:**
1. Extend `LLMProvider` class
2. Add provider-specific initialization
3. Update configuration options

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🆘 Support

### Common Issues

**1. Tesseract not found**
```bash
# Ubuntu/Debian
sudo apt-get install tesseract-ocr tesseract-ocr-hin

# Windows - Download from GitHub releases
# Set TESSERACT_PATH in environment
```

**2. CUDA out of memory**
```bash
# Reduce model sizes or use CPU
export LLM_PROVIDER=groq  # Use API instead of local
```

**3. Qdrant connection failed**
```bash
# Check Qdrant is running
docker ps | grep qdrant

# Check connectivity
curl http://localhost:6333/collections
```

### Getting Help

- 📧 Email: support@example.com
- 🐛 Issues: GitHub Issues tab
- 💬 Discussions: GitHub Discussions
- 📖 Docs: Full API documentation at `/docs` endpoint

### Performance Tips

1. **Use Groq for faster inference** when possible
2. **Cache responses** for common queries
3. **Preload models** during startup
4. **Use smaller embedding models** for faster search
5. **Implement request queuing** for resource-intensive operations

---

*Built with ❤️ for Jharkhand Tourism - Making India's hidden gems accessible to the world!*