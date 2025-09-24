"""
Web Scraping Service
Handles scraping and processing of Jharkhand tourism websites
"""

import os
import logging
import asyncio
import re
from typing import List, Dict, Any, Optional
from datetime import datetime
from urllib.parse import urljoin, urlparse
import hashlib

import requests
from bs4 import BeautifulSoup
from newspaper import Article
import aiohttp
import backoff

logger = logging.getLogger(__name__)

class WebScraperService:
    """Service for scraping tourism websites"""
    
    def __init__(self):
        self.session: Optional[requests.Session] = None
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5',
            'Accept-Encoding': 'gzip, deflate',
            'Connection': 'keep-alive',
        }
        
        # Pre-defined URLs for Jharkhand tourism sites
        self.jharkhand_urls = [
            "https://tourism.jharkhand.gov.in/Home",
            "https://www.jharkhand.gov.in/home/AboutTourism",
            "https://www.jharkhand.gov.in",
            "https://en.wikipedia.org/wiki/Tourism_in_Jharkhand",
            "https://en.wikipedia.org/wiki/Category:Tourism_in_Jharkhand",
            "https://en.wikipedia.org/wiki/Category:Tourist_attractions_in_Jharkhand",
            "https://www.india.gov.in/website-jharkhand-tourism",
            "https://tourism.gov.in/related-links/state-tourism-links",
            "https://www.tourmyindia.com/states/jharkhand/",
            "https://www.holidify.com/state/jharkhand/",
            "https://ranchi.nic.in/tourism/",
            "https://www.asiantrailsindia.com/tours/jharkhand-tour-package-10-days-9-nights",
            "https://www.tataneu.com/pages/travel/hotels/jharkhand-travel-checklist-best-time-and-stay-tips",
            "https://www.tripadvisor.in/Attractions-g297626-Activities-Jharkhand.html"
        ]
        
        self._setup_session()
    
    def _setup_session(self):
        """Setup requests session with retry and timeout configuration"""
        self.session = requests.Session()
        self.session.headers.update(self.headers)
        
        # Add retry adapter
        from requests.adapters import HTTPAdapter
        from urllib3.util.retry import Retry
        
        retry_strategy = Retry(
            total=3,
            status_forcelist=[429, 500, 502, 503, 504],
            method_whitelist=["HEAD", "GET", "OPTIONS"],
            backoff_factor=1
        )
        
        adapter = HTTPAdapter(max_retries=retry_strategy)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)
    
    async def scrape_url(self, url: str, timeout: int = 30) -> Dict[str, Any]:
        """Scrape a single URL and extract content"""
        try:
            logger.info(f"Scraping URL: {url}")
            
            # Try different scraping methods based on site
            if "wikipedia.org" in url:
                return await self._scrape_wikipedia(url)
            elif "gov.in" in url:
                return await self._scrape_government_site(url)
            elif "tripadvisor" in url:
                return await self._scrape_tripadvisor(url)
            else:
                return await self._scrape_generic_site(url)
                
        except Exception as e:
            logger.error(f"Failed to scrape {url}: {e}")
            return self._create_error_document(url, str(e))
    
    async def _scrape_wikipedia(self, url: str) -> Dict[str, Any]:
        """Scrape Wikipedia pages with specific parsing"""
        try:
            response = self.session.get(url, timeout=30)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Extract title
            title = soup.find('h1', class_='firstHeading')
            title = title.get_text(strip=True) if title else ""
            
            # Extract main content
            content_div = soup.find('div', {'id': 'mw-content-text'})
            if not content_div:
                content_div = soup.find('div', class_='mw-parser-output')
            
            content = ""
            if content_div:
                # Remove unwanted elements
                for element in content_div.find_all(['script', 'style', 'sup', 'table']):
                    element.decompose()
                
                # Extract paragraphs
                paragraphs = content_div.find_all('p')
                content = " ".join([p.get_text(strip=True) for p in paragraphs if p.get_text(strip=True)])
            
            # Extract categories and links
            categories = []
            category_div = soup.find('div', {'id': 'catlinks'})
            if category_div:
                category_links = category_div.find_all('a')
                categories = [link.get_text(strip=True) for link in category_links]
            
            # Extract infobox data
            infobox_data = {}
            infobox = soup.find('table', class_='infobox')
            if infobox:
                rows = infobox.find_all('tr')
                for row in rows:
                    cells = row.find_all(['th', 'td'])
                    if len(cells) >= 2:
                        key = cells[0].get_text(strip=True)
                        value = cells[1].get_text(strip=True)
                        infobox_data[key] = value
            
            return {
                "id": self._generate_doc_id(url),
                "url": url,
                "title": title,
                "content": self._clean_text(content),
                "source_type": "wikipedia",
                "language": "en",
                "categories": categories,
                "infobox": infobox_data,
                "region": "jharkhand",
                "scraped_at": datetime.utcnow().isoformat(),
                "category": "tourism"
            }
            
        except Exception as e:
            logger.error(f"Failed to scrape Wikipedia {url}: {e}")
            return self._create_error_document(url, str(e))
    
    async def _scrape_government_site(self, url: str) -> Dict[str, Any]:
        """Scrape government websites"""
        try:
            response = self.session.get(url, timeout=30)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Extract title
            title = soup.find('title')
            title = title.get_text(strip=True) if title else ""
            
            # Try to find main content area
            content = ""
            content_selectors = [
                'div.content',
                'div.main-content',
                'div#content',
                'main',
                'article',
                'div.page-content'
            ]
            
            for selector in content_selectors:
                content_div = soup.select_one(selector)
                if content_div:
                    break
            
            if not content_div:
                content_div = soup.find('body')
            
            if content_div:
                # Remove navigation, header, footer
                for element in content_div.find_all(['nav', 'header', 'footer', 'script', 'style']):
                    element.decompose()
                
                # Extract text content
                content = content_div.get_text(separator=' ', strip=True)
            
            return {
                "id": self._generate_doc_id(url),
                "url": url,
                "title": self._clean_text(title),
                "content": self._clean_text(content),
                "source_type": "government",
                "language": "en",
                "region": "jharkhand",
                "scraped_at": datetime.utcnow().isoformat(),
                "category": "tourism"
            }
            
        except Exception as e:
            logger.error(f"Failed to scrape government site {url}: {e}")
            return self._create_error_document(url, str(e))
    
    async def _scrape_tripadvisor(self, url: str) -> Dict[str, Any]:
        """Scrape TripAdvisor with specific handling"""
        try:
            response = self.session.get(url, timeout=30)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Extract title
            title = soup.find('h1')
            title = title.get_text(strip=True) if title else ""
            
            # Extract attractions/places
            content_parts = []
            
            # Look for attraction listings
            attractions = soup.find_all(['div', 'span'], class_=re.compile(r'.*listing.*|.*attraction.*'))
            for attraction in attractions:
                text = attraction.get_text(strip=True)
                if len(text) > 20:  # Filter out short text
                    content_parts.append(text)
            
            content = " ".join(content_parts[:20])  # Limit content
            
            return {
                "id": self._generate_doc_id(url),
                "url": url,
                "title": self._clean_text(title),
                "content": self._clean_text(content),
                "source_type": "tripadvisor",
                "language": "en",
                "region": "jharkhand",
                "scraped_at": datetime.utcnow().isoformat(),
                "category": "tourism"
            }
            
        except Exception as e:
            logger.error(f"Failed to scrape TripAdvisor {url}: {e}")
            return self._create_error_document(url, str(e))
    
    async def _scrape_generic_site(self, url: str) -> Dict[str, Any]:
        """Generic scraping using newspaper3k"""
        try:
            article = Article(url)
            article.download()
            article.parse()
            
            return {
                "id": self._generate_doc_id(url),
                "url": url,
                "title": self._clean_text(article.title or ""),
                "content": self._clean_text(article.text or ""),
                "source_type": "generic",
                "language": "en",
                "region": "jharkhand",
                "scraped_at": datetime.utcnow().isoformat(),
                "category": "tourism",
                "authors": article.authors,
                "publish_date": article.publish_date.isoformat() if article.publish_date else None,
                "summary": self._clean_text(article.summary or "")
            }
            
        except Exception as e:
            logger.error(f"Failed to scrape generic site {url}: {e}")
            # Fallback to basic scraping
            return await self._scrape_basic(url)
    
    async def _scrape_basic(self, url: str) -> Dict[str, Any]:
        """Basic scraping fallback"""
        try:
            response = self.session.get(url, timeout=30)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Extract title
            title = soup.find('title')
            title = title.get_text(strip=True) if title else ""
            
            # Extract text content
            for element in soup.find_all(['script', 'style', 'nav', 'header', 'footer']):
                element.decompose()
            
            content = soup.get_text(separator=' ', strip=True)
            
            return {
                "id": self._generate_doc_id(url),
                "url": url,
                "title": self._clean_text(title),
                "content": self._clean_text(content),
                "source_type": "basic",
                "language": "en",
                "region": "jharkhand",
                "scraped_at": datetime.utcnow().isoformat(),
                "category": "tourism"
            }
            
        except Exception as e:
            logger.error(f"Failed basic scraping for {url}: {e}")
            return self._create_error_document(url, str(e))
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text content"""
        if not text:
            return ""
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^\w\s.,!?;:()\-\'\"]+', '', text)
        
        # Remove very long repeated characters
        text = re.sub(r'(.)\1{10,}', r'\1', text)
        
        return text.strip()
    
    def _generate_doc_id(self, url: str) -> str:
        """Generate document ID from URL"""
        return hashlib.md5(url.encode()).hexdigest()
    
    def _create_error_document(self, url: str, error: str) -> Dict[str, Any]:
        """Create error document"""
        return {
            "id": self._generate_doc_id(url),
            "url": url,
            "title": f"Error scraping {url}",
            "content": f"Failed to scrape content: {error}",
            "source_type": "error",
            "language": "en",
            "region": "jharkhand",
            "scraped_at": datetime.utcnow().isoformat(),
            "category": "error",
            "error": error
        }
    
    async def scrape_all_jharkhand_sites(self) -> List[Dict[str, Any]]:
        """Scrape all pre-defined Jharkhand tourism sites"""
        documents = []
        
        for url in self.jharkhand_urls:
            try:
                doc = await self.scrape_url(url)
                if doc and doc.get("content") and len(doc["content"]) > 100:
                    documents.append(doc)
                    logger.info(f"Successfully scraped: {url}")
                else:
                    logger.warning(f"Insufficient content from: {url}")
                
                # Add delay between requests
                await asyncio.sleep(1)
                
            except Exception as e:
                logger.error(f"Failed to scrape {url}: {e}")
                continue
        
        logger.info(f"Scraped {len(documents)} documents from Jharkhand sites")
        return documents
    
    async def extract_site_structure(self, url: str) -> Dict[str, Any]:
        """Extract site structure and find tourism-related pages"""
        try:
            response = self.session.get(url, timeout=30)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Find all links
            links = soup.find_all('a', href=True)
            
            tourism_keywords = [
                'tourism', 'tourist', 'attraction', 'destination', 'place', 'visit',
                'waterfall', 'temple', 'park', 'museum', 'heritage', 'culture',
                'festival', 'jharkhand', 'ranchi', 'deoghar', 'jamshedpur'
            ]
            
            relevant_links = []
            base_domain = urlparse(url).netloc
            
            for link in links:
                href = link.get('href')
                text = link.get_text(strip=True).lower()
                
                # Check if link is relevant to tourism
                is_relevant = any(keyword in text for keyword in tourism_keywords)
                is_relevant = is_relevant or any(keyword in href.lower() for keyword in tourism_keywords if href)
                
                if is_relevant and href:
                    full_url = urljoin(url, href)
                    # Only include links from same domain or relevant external sites
                    if base_domain in urlparse(full_url).netloc or any(domain in full_url for domain in ['gov.in', 'wikipedia.org']):
                        relevant_links.append({
                            'url': full_url,
                            'text': text,
                            'relevance_score': sum(1 for keyword in tourism_keywords if keyword in text.lower())
                        })
            
            # Sort by relevance
            relevant_links.sort(key=lambda x: x['relevance_score'], reverse=True)
            
            return {
                'base_url': url,
                'relevant_links': relevant_links[:20],  # Top 20 relevant links
                'total_links_found': len(relevant_links)
            }
            
        except Exception as e:
            logger.error(f"Failed to extract site structure from {url}: {e}")
            return {'base_url': url, 'relevant_links': [], 'error': str(e)}
    
    async def bulk_scrape_urls(self, urls: List[str], max_concurrent: int = 3) -> List[Dict[str, Any]]:
        """Scrape multiple URLs concurrently with rate limiting"""
        semaphore = asyncio.Semaphore(max_concurrent)
        
        async def scrape_with_semaphore(url):
            async with semaphore:
                return await self.scrape_url(url)
        
        tasks = [scrape_with_semaphore(url) for url in urls]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        documents = []
        for result in results:
            if isinstance(result, dict) and result.get("content"):
                documents.append(result)
        
        return documents