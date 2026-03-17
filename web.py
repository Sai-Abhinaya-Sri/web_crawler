"""
Web-RAG Application - DEEP CRAWL VERSION
Enhanced to crawl deeper and show detailed link analysis

NEW FEATURES:
1. Deeper crawling (configurable depth)
2. Shows all links found and visited
3. Detailed crawl report with link structure
4. Better pricing/specific info extraction
"""

import os
import json
import re
import time
from datetime import datetime
from typing import List, Dict, Tuple
from urllib.parse import urljoin, urlparse
import hashlib

import gradio as gr
import requests
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
from conf import GROQ_API_KEY

# ============================================================================
# CONFIGURATION
# ============================================================================

class Config:
    """Application configuration"""
    
    # Directories
    DATA_DIR = "data"
    VECTOR_DB_DIR = "vector_db"
    CRAWL_CACHE_FILE = "data/crawl_cache.json"
    COST_TRACKING_FILE = "data/cost_tracking.json"
    CRAWL_REPORTS_DIR = "data/crawl_reports"
    
    # Crawler settings - ENHANCED FOR DEEP CRAWLING
    MAX_PAGES_PER_SITE = 100  # Increased from 50
    MAX_DEPTH = 3  # Increased from 2 - goes 3 levels deep
    TIMEOUT = 20  # Increased timeout
    MAX_WORKERS = 3#workers is used forparallel crawlung
    
    # NEW: Priority URLs (crawl these first)
    PRIORITY_KEYWORDS = ['pricing', 'price', 'plan', 'cost', 'service', 'product', 'feature']
    
    # Chunking settings
    CHUNK_SIZE = 800
    CHUNK_OVERLAP = 100
    
    # Embedding model
    EMBEDDING_MODEL = "all-MiniLM-L6-v2"
    
    # Groq API
    GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
    GROQ_MODEL = "llama-3.3-70b-versatile"
    GROQ_API_KEY = GROQ_API_KEY
    MAX_CONTEXT_CHUNKS = 15  # Increased from 10 for better context
    
    # Groq Pricing
    GROQ_PRICING = {
        "llama-3.3-70b-versatile": {"input": 0.59, "output": 0.79},
        "llama-3.1-70b-versatile": {"input": 0.59, "output": 0.79},
        "llama-3.1-8b-instant": {"input": 0.05, "output": 0.08},
        "mixtral-8x7b-32768": {"input": 0.24, "output": 0.24},
        "gemma2-9b-it": {"input": 0.20, "output": 0.20},
    }


# ============================================================================
# ENHANCED WEB CRAWLER WITH LINK TRACKING
# ============================================================================

class WebCrawler:
    """Enhanced crawler with deep crawling and link tracking"""
    
    def __init__(self):
        self.visited_urls = set()
        self.found_links = {}  # Track all found links per URL
        self.url_depth = {}    # Track depth of each URL
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5',
            'Accept-Encoding': 'gzip, deflate, br',
            'Connection': 'keep-alive',
            'Upgrade-Insecure-Requests': '1'
        })
    
    def is_priority_url(self, url: str) -> bool:
        """Check if URL contains priority keywords"""
        url_lower = url.lower()
        return any(keyword in url_lower for keyword in Config.PRIORITY_KEYWORDS)
    
    def is_valid_url(self, url: str, base_domain: str) -> bool:
        """Check if URL should be crawled"""
        try:
            parsed = urlparse(url)
            
            if parsed.scheme not in ['http', 'https']:
                return False
            
            skip_extensions = ['.pdf', '.jpg', '.png', '.gif', '.mp4', '.zip', '.exe', '.css', '.js', '.ico', '.svg', '.woff', '.woff2']
            if any(url.lower().endswith(ext) for ext in skip_extensions):
                return False
            
            skip_paths = ['/login', '/logout', '/register', '/cart', '/checkout', '/admin', '/api/', '/wp-admin', '/wp-json']
            if any(path in url.lower() for path in skip_paths):
                return False
            
            return parsed.netloc == base_domain
            
        except:
            return False
    
    def extract_text(self, html: str) -> str:
        """Extract clean text from HTML"""
        soup = BeautifulSoup(html, 'html.parser')
        
        for script in soup(["script", "style", "nav", "footer", "header", "aside", "form", "iframe"]):
            script.decompose()
        
        main_content = None
        for selector in ['main', 'article', '[role="main"]', '.content', '#content', '.main-content']:
            main_content = soup.select_one(selector)
            if main_content:
                break
        
        if main_content:
            text = main_content.get_text()
        else:
            text = soup.get_text()
        
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        text = ' '.join(chunk for chunk in chunks if chunk)
        
        return text
    
    def get_links(self, html: str, base_url: str) -> List[str]:
        """Extract all links from HTML"""
        soup = BeautifulSoup(html, 'html.parser')
        links = []
        
        for link in soup.find_all('a', href=True):
            url = urljoin(base_url, link['href'])
            url = url.split('#')[0]  # Remove fragments
            links.append(url)
        
        return list(set(links))
    
    def crawl_url(self, url: str) -> Tuple[str, str, str]:
        """Crawl a single URL"""
        try:
            response = self.session.get(url, timeout=Config.TIMEOUT, allow_redirects=True)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.text, 'html.parser')
            text_content = soup.get_text()
            
            if len(text_content.strip()) < 200:
                print(f"⚠️ Page seems JS-heavy: {url} (got only {len(text_content)} chars)")
            
            title = soup.title.string if soup.title and soup.title.string else url
            content = self.extract_text(response.text)
            
            if len(content.strip()) < 50:
                print(f"⚠️ Skipping page with insufficient content: {url}")
                return url, "", ""
            
            return url, title, content
            
        except requests.exceptions.Timeout:
            print(f"⏱️ Timeout crawling {url}")
            return url, "", ""
        except Exception as e:
            print(f"❌ Error crawling {url}: {str(e)}")
            return url, "", ""
    
    def crawl_website(self, start_url: str, progress_callback=None) -> Tuple[List[Dict], Dict]:
        """Crawl website and return pages + crawl report"""
        self.visited_urls = set()
        self.found_links = {}
        self.url_depth = {}
        
        pages_data = []
        to_visit = [(start_url, 0)]
        
        base_domain = urlparse(start_url).netloc
        
        print(f"\n🕷️ Starting DEEP crawl of: {base_domain}")
        print(f"   Max depth: {Config.MAX_DEPTH} levels")
        print(f"   Max pages: {Config.MAX_PAGES_PER_SITE}")
        
        # Track links by depth
        links_by_depth = {i: set() for i in range(Config.MAX_DEPTH + 1)}
        priority_urls = []
        
        while to_visit and len(pages_data) < Config.MAX_PAGES_PER_SITE:
            # Sort to prioritize important URLs
            to_visit.sort(key=lambda x: (
                -1 if self.is_priority_url(x[0]) else 0,  # Priority first
                x[1]  # Then by depth
            ))
            
            url, depth = to_visit.pop(0)
            
            if url in self.visited_urls or depth > Config.MAX_DEPTH:
                continue
            
            self.visited_urls.add(url)
            self.url_depth[url] = depth
            links_by_depth[depth].add(url)
            
            if progress_callback:
                progress_callback(f"[Depth {depth}] Crawling {len(pages_data)}/{Config.MAX_PAGES_PER_SITE}: {url[:50]}...")
            
            # Check if priority URL
            is_priority = self.is_priority_url(url)
            if is_priority:
                priority_urls.append(url)
                print(f"🎯 Priority URL found: {url}")
            
            crawled_url, title, content = self.crawl_url(url)
            
            if content and len(content.strip()) > 100:
                display_title = title if title else crawled_url
                
                pages_data.append({
                    'url': crawled_url,
                    'title': display_title,
                    'content': content,
                    'crawled_at': datetime.now().isoformat(),
                    'depth': depth,
                    'is_priority': is_priority,
                    'content_length': len(content)
                })
                
                print(f"✅ [Depth {depth}] {display_title[:50]} ({len(content)} chars)")
                
                # Get links for next level
                if depth < Config.MAX_DEPTH:
                    try:
                        response = self.session.get(url, timeout=Config.TIMEOUT)
                        links = self.get_links(response.text, url)
                        
                        # Store found links
                        self.found_links[url] = links
                        
                        print(f"   📎 Found {len(links)} links on this page")
                        
                        for link in links:
                            if self.is_valid_url(link, base_domain) and link not in self.visited_urls:
                                to_visit.append((link, depth + 1))
                    except:
                        pass
            
            time.sleep(0.3)  # Reduced from 0.5 for faster crawling
        
        # Create crawl report
        crawl_report = {
            'base_url': start_url,
            'total_pages_crawled': len(pages_data),
            'total_links_found': sum(len(links) for links in self.found_links.values()),
            'max_depth_reached': max(self.url_depth.values()) if self.url_depth else 0,
            'priority_urls_found': priority_urls,
            'links_by_depth': {k: list(v) for k, v in links_by_depth.items()},
            'visited_urls': list(self.visited_urls),
            'link_structure': self.found_links,
            'crawl_date': datetime.now().isoformat()
        }
        
        print(f"\n✅ Deep crawl complete!")
        print(f"   Pages crawled: {len(pages_data)}")
        print(f"   Total links found: {crawl_report['total_links_found']}")
        print(f"   Max depth reached: {crawl_report['max_depth_reached']}")
        print(f"   Priority URLs found: {len(priority_urls)}")
        
        return pages_data, crawl_report


# ============================================================================
# CONTENT PROCESSOR (Same as before)
# ============================================================================

class ContentProcessor:
    """Processes and chunks content for RAG"""
    
    @staticmethod
    def chunk_text(text: str, chunk_size: int = Config.CHUNK_SIZE, 
                   overlap: int = Config.CHUNK_OVERLAP) -> List[str]:
        """Split text into overlapping chunks"""
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end]
            
            if chunk:
                chunks.append(chunk)
            
            start += chunk_size - overlap
        
        return chunks
    
    @staticmethod
    def process_pages(pages_data: List[Dict]) -> List[Dict]:
        """Process pages into chunks with metadata"""
        processed_chunks = []
        
        for page in pages_data:
            content = page['content']
            chunks = ContentProcessor.chunk_text(content)
            
            for i, chunk in enumerate(chunks):
                processed_chunks.append({
                    'chunk_id': hashlib.md5(f"{page['url']}_{i}".encode()).hexdigest(),
                    'url': page['url'],
                    'title': page['title'],
                    'content': chunk,
                    'chunk_index': i,
                    'total_chunks': len(chunks),
                    'crawled_at': page['crawled_at'],
                    'depth': page.get('depth', 0),
                    'is_priority': page.get('is_priority', False)
                })
        
        return processed_chunks


# ============================================================================
# VECTOR DATABASE (Same as before)
# ============================================================================

class VectorDB:
    """Manages embeddings and similarity search"""
    
    def __init__(self):
        print("Loading embedding model...")
        self.model = SentenceTransformer(Config.EMBEDDING_MODEL)
        
        self.client = chromadb.PersistentClient(
            path=Config.VECTOR_DB_DIR,
            settings=Settings(anonymized_telemetry=False)
        )
        
        self.collection = self.client.get_or_create_collection(
            name="web_content",
            metadata={"description": "Web crawled content"}
        )
    
    def add_chunks(self, chunks: List[Dict], progress_callback=None):
        """Add chunks to vector database"""
        if not chunks:
            return
        
        documents = [chunk['content'] for chunk in chunks]
        metadatas = [{
            'url': chunk['url'],
            'title': chunk['title'],
            'chunk_index': chunk['chunk_index'],
            'crawled_at': chunk['crawled_at'],
            'depth': chunk.get('depth', 0),
            'is_priority': chunk.get('is_priority', False)
        } for chunk in chunks]
        ids = [chunk['chunk_id'] for chunk in chunks]
        
        batch_size = 32
        for i in range(0, len(documents), batch_size):
            batch_docs = documents[i:i+batch_size]
            batch_meta = metadatas[i:i+batch_size]
            batch_ids = ids[i:i+batch_size]
            
            if progress_callback:
                progress_callback(f"Embedding batch {i//batch_size + 1}/{(len(documents)-1)//batch_size + 1}")
            
            embeddings = self.model.encode(batch_docs).tolist()
            
            self.collection.add(
                embeddings=embeddings,
                documents=batch_docs,
                metadatas=batch_meta,
                ids=batch_ids
            )
    
    def search(self, query: str, n_results: int = Config.MAX_CONTEXT_CHUNKS) -> List[Dict]:
        """Search for similar chunks"""
        query_embedding = self.model.encode([query]).tolist()
        
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=n_results
        )
        
        if not results['documents'][0]:
            return []
        
        search_results = []
        for i in range(len(results['documents'][0])):
            search_results.append({
                'content': results['documents'][0][i],
                'url': results['metadatas'][0][i]['url'],
                'title': results['metadatas'][0][i]['title'],
                'distance': results['distances'][0][i] if 'distances' in results else 0,
                'depth': results['metadatas'][0][i].get('depth', 0),
                'is_priority': results['metadatas'][0][i].get('is_priority', False)
            })
        
        return search_results
    
    def clear(self):
        """Clear all data from vector database"""
        self.client.delete_collection("web_content")
        self.collection = self.client.get_or_create_collection(
            name="web_content",
            metadata={"description": "Web crawled content"}
        )
    
    def get_stats(self) -> Dict:
        """Get database statistics"""
        count = self.collection.count()
        return {
            'total_chunks': count,
            'model': Config.EMBEDDING_MODEL
        }


# ============================================================================
# GROQ API (Same as before but with enhanced context)
# ============================================================================

class GroqAPI:
    """Handles Groq API interactions"""
    
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_requests = 0
    
    def calculate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Calculate cost for a request"""
        pricing = Config.GROQ_PRICING.get(Config.GROQ_MODEL, {"input": 0.59, "output": 0.79})
        
        input_cost = (input_tokens / 1_000_000) * pricing["input"]
        output_cost = (output_tokens / 1_000_000) * pricing["output"]
        
        return input_cost + output_cost
    
    def generate_answer(self, question: str, context_chunks: List[Dict]) -> Tuple[str, List[str], Dict]:
        """Generate answer using Groq API"""
        
        # Build context - prioritize priority URLs
        priority_chunks = [c for c in context_chunks if c.get('is_priority', False)]
        regular_chunks = [c for c in context_chunks if not c.get('is_priority', False)]
        
        # Mix: priority first, then regular
        ordered_chunks = priority_chunks + regular_chunks
        
        context = "\n\n".join([
            f"Source: {chunk['title']} ({chunk['url']}) [Depth: {chunk.get('depth', 0)}]\n{chunk['content']}"
            for chunk in ordered_chunks
        ])
        
        system_message = """You are a helpful AI assistant that answers questions based on provided context from websites. 

IMPORTANT RULES:
1. Answer ONLY based on the context provided below
2. If the context doesn't contain enough information, say "I don't have enough information to answer that"
3. Be specific and cite which source(s) you're using
4. Keep your answer concise and relevant
5. DO NOT just list URLs - provide a proper answer in natural language
6. Format your answer in a conversational way
7. The answer you generate must be humanised and friendly
8. When discussing pricing, features, or plans, be VERY SPECIFIC with numbers, tiers, and details"""
        
        user_message = f"""Context from crawled websites:

{context}

---

Question: {question}

Please provide a clear, detailed, conversational answer based on the context above:"""
        
        # Estimate tokens
        system_tokens_approx = len(system_message) // 4
        context_tokens_approx = len(context) // 4
        question_tokens_approx = len(question) // 4
        
        try:
            print(f"\n🤖 Calling Groq API...")
            print(f"   Question: {question}")
            print(f"   Context chunks: {len(ordered_chunks)} ({len(priority_chunks)} priority)")
            
            response = requests.post(
                Config.GROQ_API_URL,
                headers=self.headers,
                json={
                    "model": Config.GROQ_MODEL,
                    "messages": [
                        {"role": "system", "content": system_message},
                        {"role": "user", "content": user_message}
                    ],
                    "temperature": 0.7,
                    "max_completion_tokens": 1500,  # Increased for more detailed answers
                    "top_p": 0.9
                },
                timeout=30
            )
            
            response.raise_for_status()
            result = response.json()
            
            usage = result.get('usage', {})
            input_tokens = usage.get('prompt_tokens', 0)
            output_tokens = usage.get('completion_tokens', 0)
            
            self.total_input_tokens += input_tokens
            self.total_output_tokens += output_tokens
            self.total_requests += 1
            
            request_cost = self.calculate_cost(input_tokens, output_tokens)
            
            answer = result['choices'][0]['message']['content']
            sources = list(set([chunk['url'] for chunk in ordered_chunks]))
            
            answer_tokens_approx = len(answer) // 4
            
            cost_info = {
                'input_tokens': input_tokens,
                'output_tokens': output_tokens,
                'total_tokens': input_tokens + output_tokens,
                'cost': request_cost,
                'model': Config.GROQ_MODEL,
                'system_tokens_approx': system_tokens_approx,
                'context_tokens_approx': context_tokens_approx,
                'question_tokens_approx': question_tokens_approx,
                'answer_tokens_approx': answer_tokens_approx,
                'num_chunks': len(ordered_chunks),
                'num_priority_chunks': len(priority_chunks),
                'context_chars': len(context),
                'question_chars': len(question),
                'answer_chars': len(answer)
            }
            
            return answer, sources, cost_info
            
        except Exception as e:
            return f"❌ Error: {str(e)}", [], {
                'input_tokens': 0, 'output_tokens': 0, 'total_tokens': 0, 'cost': 0.0,
                'model': Config.GROQ_MODEL, 'system_tokens_approx': 0,
                'context_tokens_approx': 0, 'question_tokens_approx': 0,
                'answer_tokens_approx': 0, 'num_chunks': 0, 'num_priority_chunks': 0,
                'context_chars': 0, 'question_chars': 0, 'answer_chars': 0
            }
    
    def get_session_stats(self) -> Dict:
        """Get session statistics"""
        total_cost = self.calculate_cost(self.total_input_tokens, self.total_output_tokens)
        
        return {
            'total_requests': self.total_requests,
            'total_input_tokens': self.total_input_tokens,
            'total_output_tokens': self.total_output_tokens,
            'total_tokens': self.total_input_tokens + self.total_output_tokens,
            'total_cost': total_cost,
            'avg_cost_per_request': total_cost / self.total_requests if self.total_requests > 0 else 0
        }


# ============================================================================
# MAIN APPLICATION WITH CRAWL REPORTS
# ============================================================================

class WebRAGApp:
    """Main application with enhanced crawl reports"""
    
    def __init__(self):
        os.makedirs(Config.DATA_DIR, exist_ok=True)
        os.makedirs(Config.VECTOR_DB_DIR, exist_ok=True)
        os.makedirs(Config.CRAWL_REPORTS_DIR, exist_ok=True)
        
        self.crawler = WebCrawler()
        self.processor = ContentProcessor()
        self.vector_db = VectorDB()
        self.groq_api = None
        self.crawl_cache = self.load_crawl_cache()
        self.cost_tracking = self.load_cost_tracking()
        self.crawl_reports = {}  # Store crawl reports
    
    def load_crawl_cache(self) -> Dict:
        """Load crawl cache"""
        if os.path.exists(Config.CRAWL_CACHE_FILE):
            with open(Config.CRAWL_CACHE_FILE, 'r') as f:
                return json.load(f)
        return {}
    
    def save_crawl_cache(self):
        """Save crawl cache"""
        with open(Config.CRAWL_CACHE_FILE, 'w') as f:
            json.dump(self.crawl_cache, f, indent=2)
    
    def load_cost_tracking(self) -> Dict:
        """Load cost tracking"""
        if os.path.exists(Config.COST_TRACKING_FILE):
            with open(Config.COST_TRACKING_FILE, 'r') as f:
                return json.load(f)
        return {
            'total_requests': 0,
            'total_input_tokens': 0,
            'total_output_tokens': 0,
            'total_cost': 0.0,
            'requests_history': []
        }
    
    def save_cost_tracking(self):
        """Save cost tracking"""
        with open(Config.COST_TRACKING_FILE, 'w') as f:
            json.dump(self.cost_tracking, f, indent=2)
    
    def save_crawl_report(self, url: str, report: Dict):
        """Save detailed crawl report"""
        domain = urlparse(url).netloc
        filename = f"{domain}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        filepath = os.path.join(Config.CRAWL_REPORTS_DIR, filename)
        
        with open(filepath, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"📄 Crawl report saved: {filepath}")
    
    def format_crawl_report(self, report: Dict) -> str:
        """Format crawl report for display"""
        msg = f"""
📊 **DEEP CRAWL REPORT**

🌐 **Base URL:** {report['base_url']}
📅 **Crawled:** {report['crawl_date']}

📈 **Statistics:**
- Total pages crawled: {report['total_pages_crawled']}
- Total links found: {report['total_links_found']}
- Max depth reached: {report['max_depth_reached']} / {Config.MAX_DEPTH}
- Priority URLs found: {len(report['priority_urls_found'])}

🔗 **Links by Depth:**
"""
        
        for depth, urls in report['links_by_depth'].items():
            if urls:
                msg += f"\nDepth {depth}: {len(urls)} URLs\n"
                for url in urls[:5]:  # Show first 5
                    msg += f"  • {url}\n"
                if len(urls) > 5:
                    msg += f"  ... and {len(urls) - 5} more\n"
        
        if report['priority_urls_found']:
            msg += f"\n🎯 **Priority URLs Found:**\n"
            for url in report['priority_urls_found'][:10]:
                msg += f"  • {url}\n"
        
        return msg
    
    def crawl_urls(self, urls_text: str, clear_before_crawl: bool, progress=gr.Progress()) -> str:
        """Crawl URLs with deep crawling and reporting"""
        
        import time
        crawl_start_time = time.time()
        
        if not Config.GROQ_API_KEY or Config.GROQ_API_KEY == "":
            return "⚠️ ERROR: Please set your Groq API key in conf.py!"
        
        if self.groq_api is None:
            self.groq_api = GroqAPI(Config.GROQ_API_KEY)
        
        urls = [url.strip() for url in urls_text.split('\n') if url.strip()]
        
        if not urls:
            return "⚠️ Please enter at least one URL!"
        
        print(f"\n📋 URLs to DEEP crawl ({len(urls)} total):")
        for i, url in enumerate(urls, 1):
            print(f"   {i}. {url}")
        
        if clear_before_crawl:
            progress(0, desc="Clearing old data...")
            self.vector_db.clear()
            self.crawl_cache = {}
            self.save_crawl_cache()
        
        progress(0, desc="Starting deep crawl...")
        
        all_pages = []
        successful_urls = []
        failed_urls = []
        all_reports = ""
        
        for i, url in enumerate(urls):
            progress((i / len(urls)), desc=f"Deep crawling {i+1}/{len(urls)}: {url[:40]}...")
            
            def update_progress(msg):
                progress((i / len(urls)), desc=msg)
            
            print(f"\n🌐 Deep crawling URL {i+1}/{len(urls)}: {url}")
            pages, crawl_report = self.crawler.crawl_website(url, update_progress)
            
            if not pages or len(pages) == 0:
                print(f"❌ Failed to crawl: {url}")
                failed_urls.append(url)
                continue
            
            print(f"✅ Successfully deep crawled {url}: {len(pages)} pages")
            all_pages.extend(pages)
            successful_urls.append(url)
            
            # Save crawl report
            self.save_crawl_report(url, crawl_report)
            self.crawl_reports[url] = crawl_report
            all_reports += self.format_crawl_report(crawl_report) + "\n" + "="*60 + "\n"
            
            # Cache the data
            self.crawl_cache[url] = {
                'pages': pages,
                'crawled_at': datetime.now().isoformat(),
                'crawl_report': crawl_report
            }
        
        self.save_crawl_cache()
        
        if not all_pages:
            return "❌ No pages crawled from any URL."
        
        # Process and embed
        progress(0.8, desc="Processing content...")
        processing_start = time.time()
        chunks = self.processor.process_pages(all_pages)
        processing_time = time.time() - processing_start
        
        progress(0.9, desc="Creating embeddings...")
        embedding_start = time.time()
        
        def embedding_progress(msg):
            progress(0.9, desc=msg)
        
        self.vector_db.add_chunks(chunks, embedding_progress)
        embedding_time = time.time() - embedding_start
        
        stats = self.vector_db.get_stats()
        total_crawl_time = time.time() - crawl_start_time
        
        # Build status message
        status_msg = f"""✅ DEEP CRAWL Complete!

📊 **Overall Statistics:**
- URLs attempted: {len(urls)}
- URLs successful: {len(successful_urls)} ✅
- URLs failed: {len(failed_urls)} ❌
- Total pages collected: {len(all_pages)}
- Text chunks created: {len(chunks)}
- Database chunks: {stats['total_chunks']}

⏱️ **Performance:**
- Deep crawling time: {total_crawl_time - processing_time - embedding_time:.2f}s
- Processing time: {processing_time:.2f}s
- Embedding time: {embedding_time:.2f}s
- Total time: {total_crawl_time:.2f}s

"""
        
        if successful_urls:
            status_msg += f"\n✅ **Successfully crawled ({len(successful_urls)}):**\n"
            for url in successful_urls:
                report = self.crawl_reports.get(url, {})
                pages_count = len(self.crawl_cache[url]['pages'])
                links_count = report.get('total_links_found', 0)
                max_depth = report.get('max_depth_reached', 0)
                priority_count = len(report.get('priority_urls_found', []))
                
                status_msg += f"   • {url}\n"
                status_msg += f"      - Pages: {pages_count}\n"
                status_msg += f"      - Links found: {links_count}\n"
                status_msg += f"      - Max depth: {max_depth}\n"
                status_msg += f"      - Priority URLs: {priority_count}\n"
        
        if failed_urls:
            status_msg += f"\n⚠️ **Failed ({len(failed_urls)}):**\n"
            for url in failed_urls:
                status_msg += f"   • {url}\n"
        
        status_msg += "\n" + "="*60 + "\n"
        status_msg += all_reports
        status_msg += "\n🎯 Ready to answer questions with DEEP context!"
        
        return status_msg
    
    def answer_question(self, question: str) -> Tuple[str, str]:
        """Answer question with deep context"""
        
        import time
        start_time = time.time()
        
        if not question.strip():
            return "⚠️ Please enter a question!", ""
        
        if not Config.GROQ_API_KEY:
            return "⚠️ ERROR: Groq API key not set!", ""
        
        if self.groq_api is None:
            self.groq_api = GroqAPI(Config.GROQ_API_KEY)
        
        stats = self.vector_db.get_stats()
        if stats['total_chunks'] == 0:
            return "⚠️ Please crawl some URLs first!", ""
        
        # Search
        search_start = time.time()
        relevant_chunks = self.vector_db.search(question)
        search_time = time.time() - search_start
        
        if not relevant_chunks:
            return "❌ No relevant information found.", ""
        
        # Generate answer
        generation_start = time.time()
        answer, sources, cost_info = self.groq_api.generate_answer(question, relevant_chunks)
        generation_time = time.time() - generation_start
        
        total_time = time.time() - start_time
        
        # Update cost tracking
        self.cost_tracking['total_requests'] += 1
        self.cost_tracking['total_input_tokens'] += cost_info['input_tokens']
        self.cost_tracking['total_output_tokens'] += cost_info['output_tokens']
        self.cost_tracking['total_cost'] += cost_info['cost']
        
        self.cost_tracking['requests_history'].append({
            'timestamp': datetime.now().isoformat(),
            'question': question[:100],
            'input_tokens': cost_info['input_tokens'],
            'output_tokens': cost_info['output_tokens'],
            'cost': cost_info['cost']
        })
        
        if len(self.cost_tracking['requests_history']) > 100:
            self.cost_tracking['requests_history'] = self.cost_tracking['requests_history'][-100:]
        
        self.save_cost_tracking()
        
        # Add timing info
        timing_info = f"\n\n⏱️ **Performance:**\n"
        timing_info += f"- Vector search: {search_time:.3f}s\n"
        timing_info += f"- AI generation: {generation_time:.3f}s\n"
        timing_info += f"- Total time: {total_time:.3f}s"
        
        # Cost info
        pricing = Config.GROQ_PRICING.get(Config.GROQ_MODEL, {"input": 0.59, "output": 0.79})
        input_cost = (cost_info['input_tokens'] / 1_000_000) * pricing["input"]
        output_cost = (cost_info['output_tokens'] / 1_000_000) * pricing["output"]
        
        cost_display = f"\n\n💰 **Cost Breakdown:**\n"
        cost_display += f"\n📥 INPUT ({cost_info['input_tokens']:,} tokens):\n"
        cost_display += f"   ├─ System: ~{cost_info['system_tokens_approx']:,}\n"
        cost_display += f"   ├─ Context ({cost_info['num_chunks']} chunks, {cost_info['num_priority_chunks']} priority): ~{cost_info['context_tokens_approx']:,}\n"
        cost_display += f"   └─ Question: ~{cost_info['question_tokens_approx']:,}\n"
        cost_display += f"\n📤 OUTPUT ({cost_info['output_tokens']:,} tokens):\n"
        cost_display += f"   └─ Answer: ~{cost_info['answer_tokens_approx']:,}\n"
        cost_display += f"\n💵 COST: ${cost_info['cost']:.6f}\n"
        cost_display += f"Session total: ${self.groq_api.get_session_stats()['total_cost']:.4f}"
        
        answer_with_info = answer + timing_info + cost_display
        
        # Sources with depth info
        sources_text = "\n\n📚 **Sources Used:**\n"
        for chunk in relevant_chunks[:5]:  # Show top 5
            sources_text += f"- [{chunk['depth']}] {chunk['url']}\n"
            if chunk.get('is_priority'):
                sources_text += f"  🎯 Priority URL\n"
        
        return answer_with_info, sources_text
    
    def clear_database(self) -> str:
        """Clear database"""
        self.vector_db.clear()
        self.crawl_cache = {}
        self.save_crawl_cache()
        return "✅ Database cleared!"
    
    def get_stats(self) -> str:
        """Get statistics"""
        stats = self.vector_db.get_stats()
        crawled_urls = list(self.crawl_cache.keys())
        
        cost_stats = f"""
💰 **API Cost Tracking:**
- Total requests: {self.cost_tracking['total_requests']:,}
- Total tokens: {self.cost_tracking['total_input_tokens'] + self.cost_tracking['total_output_tokens']:,}
- **Total cost: ${self.cost_tracking['total_cost']:.4f}**
"""
        
        crawl_stats = ""
        if crawled_urls:
            crawl_stats = "\n🕷️ **Crawl Details:**\n"
            for url in crawled_urls:
                if url in self.crawl_reports:
                    report = self.crawl_reports[url]
                    crawl_stats += f"\n{url}:\n"
                    crawl_stats += f"  - Pages: {report['total_pages_crawled']}\n"
                    crawl_stats += f"  - Links: {report['total_links_found']}\n"
                    crawl_stats += f"  - Depth: {report['max_depth_reached']}\n"
        
        return f"""📊 **Statistics:**

🗄️ **Database:**
- Total chunks: {stats['total_chunks']}
- Model: {stats['model']}

🌐 **URLs ({len(crawled_urls)}):**
{chr(10).join([f'- {url}' for url in crawled_urls[:10]])}

{crawl_stats}

{cost_stats}
"""
    
    def reset_cost_tracking(self) -> str:
        """Reset cost tracking"""
        self.cost_tracking = {
            'total_requests': 0,
            'total_input_tokens': 0,
            'total_output_tokens': 0,
            'total_cost': 0.0,
            'requests_history': []
        }
        self.save_cost_tracking()
        
        if self.groq_api:
            self.groq_api.total_input_tokens = 0
            self.groq_api.total_output_tokens = 0
            self.groq_api.total_requests = 0
        
        return "✅ Cost tracking reset!"


# ============================================================================
# GRADIO INTERFACE
# ============================================================================

def create_interface():
    """Create Gradio interface"""
    
    app = WebRAGApp()
    
    with gr.Blocks(title="Deep Web-RAG System", theme=gr.themes.Soft()) as demo:
        gr.Markdown("""
        # 🕷️ DEEP Web-RAG System with Link Analysis
        
        **Crawls websites DEEPLY and shows exactly what was found!**
        
        ### 🆕 Deep Crawl Features:
        - ✅ Goes 3 levels deep (configurable)
        - ✅ Finds and tracks ALL links (main + sublinks)
        - ✅ Prioritizes pricing/feature pages
        - ✅ Shows detailed crawl report per URL
    
        
        ### 📊 What You'll See:
        - Total pages crawled per URL
        - All links found at each depth level
        - Which URLs contain pricing/features
        - Link structure and relationships
        
        **Current Settings:**
        - Max depth: 3 levels
        - Max pages: 100 per site
        """)
        
        with gr.Tabs():
            with gr.Tab("🕷️ Deep Crawl"):
                with gr.Row():
                    with gr.Column():
                        urls_input = gr.Textbox(
                            label="URLs to Deep Crawl",
                            placeholder="https://www.wenext.ai/\nhttps://docs.python.org/",
                            lines=5,
                            info="Goes 3 levels deep, finds ALL links, prioritizes pricing pages"
                        )
                        
                        clear_checkbox = gr.Checkbox(
                            label="Clear old data",
                            value=True
                        )
                        
                        crawl_btn = gr.Button("🚀 Start Deep Crawl", variant="primary", size="lg")
                        
                        crawl_output = gr.Textbox(
                            label="Deep Crawl Report",
                            lines=30,
                            interactive=False
                        )
                
                crawl_btn.click(
                    fn=app.crawl_urls,
                    inputs=[urls_input, clear_checkbox],
                    outputs=crawl_output
                )
            
            with gr.Tab("💬 Ask Questions"):
                with gr.Row():
                    with gr.Column():
                        question_input = gr.Textbox(
                            label="Your Question",
                            placeholder="What is the pricing for WhatsApp services?",
                            lines=2
                        )
                        
                        ask_btn = gr.Button("🤔 Get Answer", variant="primary", size="lg")
                        
                        answer_output = gr.Textbox(
                            label="Answer ",
                            lines=25,
                            interactive=False
                        )
                        
                        sources_output = gr.Textbox(
                            label="Sources (with depth levels)",
                            lines=8,
                            interactive=False
                        )
                
                ask_btn.click(
                    fn=app.answer_question,
                    inputs=[question_input],
                    outputs=[answer_output, sources_output]
                )
            
            with gr.Tab("⚙️ Manage"):
                with gr.Row():
                    with gr.Column():
                        stats_btn = gr.Button("📊 Show Stats")
                        clear_btn = gr.Button("🗑️ Clear Database", variant="stop")
                        reset_cost_btn = gr.Button("💰 Reset Cost")
                        
                        manage_output = gr.Textbox(
                            label="Status",
                            lines=30,
                            interactive=False
                        )
                
                stats_btn.click(fn=app.get_stats, inputs=[], outputs=manage_output)
                clear_btn.click(fn=app.clear_database, inputs=[], outputs=manage_output)
                reset_cost_btn.click(fn=app.reset_cost_tracking, inputs=[], outputs=manage_output)
        
        gr.Markdown("""
        ---
        ### 🎯 How Deep Crawling Works:
        
        **Depth 0 (Main page):**
        - https://wenext.ai/ ← Start here
        
        **Depth 1 (Direct links):**
        - https://wenext.ai/pricing ← Found on main
        - https://wenext.ai/features
        - https://wenext.ai/about
        
        **Depth 2 (Sub-links):**
        - https://wenext.ai/pricing/whatsapp ← Found on pricing
        - https://wenext.ai/pricing/teams
        - https://wenext.ai/features/automation
        
        **Depth 3 (Deep links):**
        - Specific plan details, documentation, etc.
        
        ### 🎯 Priority URLs:
        - Any URL with: pricing, price, plan, cost, service, product, feature
        - These are crawled FIRST and given MORE weight in answers!
        
        ### 📊 Reports Saved:
        - Detailed JSON reports saved in: `data/crawl_reports/`
        - View exact link structure and what was found!
        """)
    
    return demo


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print("🚀 Starting DEEP Web-RAG System...")
    print(f"📁 Data: {Config.DATA_DIR}")
    print(f"📁 Vector DB: {Config.VECTOR_DB_DIR}")
    print(f"📁 Reports: {Config.CRAWL_REPORTS_DIR}")
    
    if not Config.GROQ_API_KEY:
        print("\n⚠️  Set your Groq API key in conf.py")
    else:
        print(f"✅ API key configured")
    
    print(f"\n🕷️ DEEP CRAWL SETTINGS:")
    print(f"   - Max depth: {Config.MAX_DEPTH} levels")
    print(f"   - Max pages: {Config.MAX_PAGES_PER_SITE} per site")
    print(f"   - Context chunks: {Config.MAX_CONTEXT_CHUNKS}")
    print(f"   - Priority keywords: {', '.join(Config.PRIORITY_KEYWORDS)}\n")
    
    demo = create_interface()
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        show_error=True
    )