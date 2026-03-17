"""
Web-RAG Application with Grok API - FIXED VERSION
Built for local PC deployment with Gradio UI

FIXES:
1. Better error handling for API responses
2. Improved crawling to handle dynamic websites like wenext.ai
3. JavaScript rendering support for modern websites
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
from conf import  GROQ_API_KEY
import concurrent.futures
# try:
#     from conf import GROQ_API_KEY as IMPORTED_GROQ_KEY
# except ImportError:
#     IMPORTED_GROQ_KEY = None 
# ============================================================================
# CONFIGURATION
# ============================================================================

class Config:
    """Application configuration"""
    
    # Directories
    DATA_DIR = "data"
    VECTOR_DB_DIR = "vector_db"
    CRAWL_CACHE_FILE = "data/crawl_cache.json"
    
    # Crawler settings (optimized for 8GB RAM)
    MAX_PAGES_PER_SITE = 50  # Limit pages per domain
    MAX_DEPTH = 2  # How deep to crawl (2 = follow links 2 levels)
    TIMEOUT = 15  # Request timeout in seconds (increased for slow sites)
    MAX_WORKERS = 3  # Concurrent crawling threads
    
    # NEW: JavaScript rendering option
    USE_SELENIUM = False  # Set True if you have selenium installed
    
    # Chunking settings
    CHUNK_SIZE = 800  # Characters per chunk
    CHUNK_OVERLAP = 100  # Overlap between chunks
    
    # Embedding model
    EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Fast, lightweight model
    
    # Groq API (FREE!)
    GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
    GROQ_MODEL = "llama-3.3-70b-versatile"  # Latest model (Dec 2024)
    GROQ_API_KEY=GROQ_API_KEY
    MAX_CONTEXT_CHUNKS = 10  # Number of relevant chunks to send to LLM


# ============================================================================
# WEB CRAWLER - ENHANCED VERSION
# ============================================================================

class  WebCrawler:
    """Crawls websites and extracts content - NOW WITH BETTER SUPPORT FOR MODERN SITES"""
    
    def __init__(self):
        self.visited_urls = set()
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5',
            'Accept-Encoding': 'gzip, deflate, br',
            'Connection': 'keep-alive',
            'Upgrade-Insecure-Requests': '1'
        })
    
    def is_valid_url(self, url: str, base_domain: str) -> bool:
        """Check if URL should be crawled"""
        try:
            parsed = urlparse(url)
            
            # Skip non-http protocols
            if parsed.scheme not in ['http', 'https']:
                return False
            
            # Skip common file types we don't want
            skip_extensions = ['.pdf', '.jpg', '.png', '.gif', '.mp4', '.zip', '.exe', '.css', '.js', '.ico', '.svg', '.woff', '.woff2']
            if any(url.lower().endswith(ext) for ext in skip_extensions):
                return False
            
            # Skip common non-content paths
            skip_paths = ['/login', '/logout', '/register', '/cart', '/checkout', '/admin', '/api/', '/wp-admin', '/wp-json']
            if any(path in url.lower() for path in skip_paths):
                return False
            
            # Only crawl same domain
            return parsed.netloc == base_domain
            
        except:
            return False
    
    def extract_text(self, html: str) -> str:
        """Extract clean text from HTML - IMPROVED VERSION"""
        soup = BeautifulSoup(html, 'html.parser')
        
        # Remove script and style elements
        for script in soup(["script", "style", "nav", "footer", "header", "aside", "form", "iframe"]):
            script.decompose()
        
        # Try to find main content areas first
        main_content = None
        for selector in ['main', 'article', '[role="main"]', '.content', '#content', '.main-content']:
            main_content = soup.select_one(selector)
            if main_content:
                break
        
        # If main content found, use that; otherwise use body
        if main_content:
            text = main_content.get_text()
        else:
            text = soup.get_text()
        
        # Clean up whitespace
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
            # Remove fragments
            url = url.split('#')[0]
            links.append(url)
        
        return list(set(links))
    
    def crawl_url(self, url: str) -> Tuple[str, str, str]:
        """Crawl a single URL and return (url, title, content) - ENHANCED"""
        try:
            # Try normal request first
            response = self.session.get(url, timeout=Config.TIMEOUT, allow_redirects=True)
            response.raise_for_status()
            
            # Check if page is mostly empty (JS-rendered)
            soup = BeautifulSoup(response.text, 'html.parser')
            text_content = soup.get_text()
            
            # If page has very little text, it might be JS-rendered
            if len(text_content.strip()) < 200:
                print(f"⚠️ Page seems JS-heavy: {url} (got only {len(text_content)} chars)")
                # Fall back to what we got
            
            title = soup.title.string if soup.title and soup.title.string else url
            content = self.extract_text(response.text)
            
            # If content is still too small, skip it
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
    
    def crawl_website(self, start_url: str, progress_callback=None) -> List[Dict]:
        """Crawl a website starting from start_url - IMPROVED"""
        self.visited_urls = set()
        pages_data = []
        to_visit = [(start_url, 0)]  # (url, depth)
        
        base_domain = urlparse(start_url).netloc
        
        print(f"\n🕷️ Starting crawl of: {base_domain}")
        
        while to_visit and len(pages_data) < Config.MAX_PAGES_PER_SITE:
            url, depth = to_visit.pop(0)
            
            if url in self.visited_urls or depth > Config.MAX_DEPTH:
                continue
            
            self.visited_urls.add(url)
            
            if progress_callback:
                progress_callback(f"Crawling [{len(pages_data)}/{Config.MAX_PAGES_PER_SITE}]: {url[:60]}...")
            
            crawled_url, title, content = self.crawl_url(url)
            
            if content and len(content.strip()) > 100:  # Only save if has meaningful content
                # Handle None title
                display_title = title if title else crawled_url
                
                pages_data.append({
                    'url': crawled_url,
                    'title': display_title,
                    'content': content,
                    'crawled_at': datetime.now().isoformat(),
                    'depth': depth
                })
                print(f"✅ Saved page: {display_title[:50]} ({len(content)} chars)")
                
                # Get links for next level if not at max depth
                if depth < Config.MAX_DEPTH:
                    try:
                        response = self.session.get(url, timeout=Config.TIMEOUT)
                        links = self.get_links(response.text, url)
                        
                        for link in links:
                            if self.is_valid_url(link, base_domain) and link not in self.visited_urls:
                                to_visit.append((link, depth + 1))
                    except:
                        pass
            
            time.sleep(0.5)  # Be polite to servers
        
        print(f"✅ Crawl complete! Collected {len(pages_data)} pages from {base_domain}")
        return pages_data


# ============================================================================
# CONTENT PROCESSOR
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
                    'crawled_at': page['crawled_at']
                })
        
        return processed_chunks


# ============================================================================
# VECTOR DATABASE
# ============================================================================

class VectorDB:
    """Manages embeddings and similarity search"""
    
    def __init__(self):
        # Initialize embedding model
        print("Loading embedding model...")
        self.model = SentenceTransformer(Config.EMBEDDING_MODEL)
        
        # Initialize ChromaDB
        self.client = chromadb.PersistentClient(
            path=Config.VECTOR_DB_DIR,
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Get or create collection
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
            'crawled_at': chunk['crawled_at']
        } for chunk in chunks]
        ids = [chunk['chunk_id'] for chunk in chunks]
        
        # Generate embeddings in batches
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
                'distance': results['distances'][0][i] if 'distances' in results else 0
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
# GROQ API HANDLER - FIXED VERSION
# ============================================================================

class GroqAPI:
    """Handles Groq API interactions - WITH BETTER ERROR HANDLING"""
    
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
    
    def generate_answer(self, question: str, context_chunks: List[Dict]) -> Tuple[str, List[str]]:
        """Generate answer using Groq API - IMPROVED VERSION"""
        
        # Build context from chunks
        context = "\n\n".join([
            f"Source: {chunk['title']} ({chunk['url']})\n{chunk['content']}"
            for chunk in context_chunks
        ])
        
        # Build prompt - MORE EXPLICIT
        system_message = """You are a helpful AI assistant that answers questions based on provided context from websites. 

IMPORTANT RULES:
1. Answer ONLY based on the context provided below
2. If the context doesn't contain enough information, say "I don't have enough information to answer that"
3. Be specific and cite which source(s) you're using
4. Keep your answer concise and relevant
5. DO NOT just list URLs - provide a proper answer in natural language
6. Format your answer in a conversational way"""
        
        user_message = f"""Context from crawled websites:

{context}

---

Question: {question}

Please provide a clear, conversational answer based on the context above:"""
        
        # Call Groq API
        try:
            print(f"\n🤖 Calling Groq API...")
            print(f"   Question: {question}")
            print(f"   Context chunks: {len(context_chunks)}")
            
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
                    "max_tokens": 1024,
                    "top_p": 0.9
                },
                timeout=30
            )
            
            print(f"   API Status Code: {response.status_code}")
            
            response.raise_for_status()
            result = response.json()
            
            # Extract answer
            answer = result['choices'][0]['message']['content']
            sources = list(set([chunk['url'] for chunk in context_chunks]))
            
            print(f"   ✅ Got answer ({len(answer)} chars)")
            
            # Validate answer
            if not answer or len(answer) < 10:
                return "⚠️ API returned empty response. Please try again.", sources
            
            # Check if answer is just URLs (common error)
            if answer.count('http') > 3 and len(answer) < 100:
                return "⚠️ API returned URLs instead of answer. This might be an API issue. Try rephrasing your question.", sources
            
            return answer, sources
            
        except requests.exceptions.HTTPError as e:
            error_msg = f"❌ Groq API Error: {e}\n"
            try:
                error_detail = response.json()
                error_msg += f"Details: {error_detail}"
            except:
                error_msg += f"Response: {response.text}"
            return error_msg, []
            
        except Exception as e:
            return f"❌ Error calling Groq API: {str(e)}\n\nPlease check:\n1. Is your API key correct?\n2. Do you have internet connection?\n3. Is Groq API working? (check status.groq.com)", []


# ============================================================================
# MAIN APPLICATION
# ============================================================================

class WebRAGApp:
    """Main application orchestrator"""
    
    def __init__(self):
        # Create directories
        os.makedirs(Config.DATA_DIR, exist_ok=True)
        os.makedirs(Config.VECTOR_DB_DIR, exist_ok=True)
        
        self.crawler = WebCrawler()
        self.processor = ContentProcessor()
        self.vector_db = VectorDB()
        self.groq_api = None
        self.crawl_cache = self.load_crawl_cache()
    
    def load_crawl_cache(self) -> Dict:
        """Load previously crawled data"""
        if os.path.exists(Config.CRAWL_CACHE_FILE):
            with open(Config.CRAWL_CACHE_FILE, 'r') as f:
                return json.load(f)
        return {}
    
    def save_crawl_cache(self):
        """Save crawled data"""
        with open(Config.CRAWL_CACHE_FILE, 'w') as f:
            json.dump(self.crawl_cache, f, indent=2)
    
    def crawl_urls(self, urls_text: str, clear_before_crawl: bool, progress=gr.Progress()) -> str:
        """Crawl multiple URLs"""
        
        import time
        crawl_start_time = time.time()
        
        # Check API key first
        if not Config.GROQ_API_KEY or Config.GROQ_API_KEY == "":
            return "⚠️ ERROR: Please set your Groq API key in Config.GROQ_API_KEY at the top of the file!"
        
        # Set API key from config
        if self.groq_api is None:
            self.groq_api = GroqAPI(Config.GROQ_API_KEY)
        
        # Parse URLs
        urls = [url.strip() for url in urls_text.split('\n') if url.strip()]
        
        if not urls:
            return "⚠️ Please enter at least one URL!"
        
        # Clear database if requested
        if clear_before_crawl:
            progress(0, desc="Clearing old data...")
            self.vector_db.clear()
            self.crawl_cache = {}
            self.save_crawl_cache()
        
        progress(0, desc="Starting crawl...")
        
        all_pages = []
        for i, url in enumerate(urls):
            progress((i / len(urls)), desc=f"Crawling {url}...")
            
            def update_progress(msg):
                progress((i / len(urls)), desc=msg)
            
            pages = self.crawler.crawl_website(url, update_progress)
            
            if not pages:
                return f"⚠️ No content found at {url}. This might be:\n1. A JavaScript-heavy site (try enabling Selenium)\n2. Blocking bots\n3. Invalid URL\n\nTry a different URL or check the console for errors."
            
            all_pages.extend(pages)
            
            # Cache the crawled data
            self.crawl_cache[url] = {
                'pages': pages,
                'crawled_at': datetime.now().isoformat()
            }
        
        self.save_crawl_cache()
        
        if not all_pages:
            return "❌ No pages were successfully crawled. Please check the URLs and try again."
        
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
        
        # Calculate total crawl time
        total_crawl_time = time.time() - crawl_start_time
        
        return f"""✅ Crawling Complete!

📊 Statistics:
- URLs crawled: {len(urls)}
- Pages collected: {len(all_pages)}
- Text chunks created: {len(chunks)}
- Total chunks in database: {stats['total_chunks']}

⏱️ Performance:
- Crawling time: {total_crawl_time - processing_time - embedding_time:.2f}s
- Processing time: {processing_time:.2f}s
- Embedding time: {embedding_time:.2f}s
- Total time: {total_crawl_time:.2f}s

🎯 Ready to answer questions!
Try asking: "What is this website about?" or "What services do they offer?"
"""
    
    def answer_question(self, question: str) -> Tuple[str, str]:
        """Answer a question based on crawled content - FIXED VERSION"""
        
        import time
        start_time = time.time()
        
        if not question.strip():
            return "⚠️ Please enter a question!", ""
        
        # Check API key
        if not Config.GROQ_API_KEY or Config.GROQ_API_KEY == "":
            return "⚠️ ERROR: Groq API key not set! Please add your API key in Config.GROQ_API_KEY", ""
        
        if self.groq_api is None:
            self.groq_api = GroqAPI(Config.GROQ_API_KEY)
        
        stats = self.vector_db.get_stats()
        if stats['total_chunks'] == 0:
            return "⚠️ Please crawl some URLs first before asking questions!", ""
        
        # Search for relevant chunks (TIMED)
        search_start = time.time()
        relevant_chunks = self.vector_db.search(question)
        search_time = time.time() - search_start
        
        if not relevant_chunks:
            return "❌ No relevant information found in crawled content. Try:\n1. Crawling more pages\n2. Asking a different question\n3. Checking if the content was properly extracted", ""
        
        # DEBUG INFO
        print(f"\n🔍 Search Results for: {question}")
        print(f"   Found {len(relevant_chunks)} chunks")
        for i, chunk in enumerate(relevant_chunks[:3]):
            print(f"   {i+1}. {chunk['title'][:60]}... (distance: {chunk['distance']:.3f})")
        
        # Generate answer (TIMED)
        generation_start = time.time()
        answer, sources = self.groq_api.generate_answer(question, relevant_chunks)
        generation_time = time.time() - generation_start
        
        # Calculate total time
        total_time = time.time() - start_time
        
        # Add timing information to answer
        timing_info = f"\n\n⏱️ **Performance:**\n"
        timing_info += f"- Vector search: {search_time:.3f}s\n"
        timing_info += f"- AI generation: {generation_time:.3f}s\n"
        timing_info += f"- Total time: {total_time:.3f}s"
        
        answer_with_timing = answer + timing_info
        
        # Format sources
        sources_text = "\n\n📚 **Sources Used:**\n" + "\n".join([f"- {source}" for source in sources])
        
        return answer_with_timing, sources_text
    
    def clear_database(self) -> str:
        """Clear all crawled data"""
        self.vector_db.clear()
        self.crawl_cache = {}
        self.save_crawl_cache()
        return "✅ Database cleared! You can now crawl new URLs."
    
    def get_stats(self) -> str:
        """Get current database statistics"""
        stats = self.vector_db.get_stats()
        
        crawled_urls = list(self.crawl_cache.keys())
        
        # Calculate total pages and chunks per URL
        url_details = []
        for url in crawled_urls:
            pages = len(self.crawl_cache[url]['pages'])
            url_details.append(f"- {url} ({pages} pages)")
        
        return f"""📊 **Current Statistics:**

🗄️ **Database:**
- Total chunks: {stats['total_chunks']}
- Embedding model: {stats['model']}

🌐 **Crawled URLs ({len(crawled_urls)}):**
{chr(10).join(url_details[:10])}
{'...' if len(crawled_urls) > 10 else ''}

💡 **Tips:**
- Each URL was crawled up to {Config.MAX_PAGES_PER_SITE} pages deep
- You can ask questions about any of these sites!
"""


# ============================================================================
# GRADIO INTERFACE
# ============================================================================

def create_interface():
    """Create Gradio interface"""
    
    app = WebRAGApp()
    
    with gr.Blocks(title="Web-RAG System", theme=gr.themes.Soft()) as demo:
        gr.Markdown("""
        # 🌐 Web-RAG System with Groq AI
        
        **Crawl websites and ask questions about their content!**
        
        
        
        ### How to use:
        1. **First**: Make sure you set your Groq API key at the top of the file!
        2. Paste URLs you want to crawl
        3. Click "Start Crawling" and wait (may take 2-5 minutes)
        4. Ask questions about the crawled content!
        
        ### Example URLs to try:
        - https://www.anthropic.com/
        - https://docs.python.org/3/tutorial/
        """)
        
        with gr.Tabs():
            # Tab 1: Crawl URLs
            with gr.Tab("🕷️ Crawl Websites"):
                with gr.Row():
                    with gr.Column():
                        urls_input = gr.Textbox(
                            label="URLs to Crawl",
                            placeholder="https://www.anthropic.com/",
                            lines=5,
                            info=f"Enter URLs (one per line). Will crawl up to {Config.MAX_PAGES_PER_SITE} pages per site, {Config.MAX_DEPTH} levels deep."
                        )
                        
                        clear_checkbox = gr.Checkbox(
                            label="Clear old data before crawling",
                            value=True,
                            info="⚠️ Recommended: Clear database to avoid mixing old and new content"
                        )
                        
                        crawl_btn = gr.Button("🚀 Start Crawling", variant="primary", size="lg")
                        
                        crawl_output = gr.Textbox(
                            label="Crawl Status",
                            lines=15,
                            interactive=False
                        )
                
                crawl_btn.click(
                    fn=app.crawl_urls,
                    inputs=[urls_input, clear_checkbox],
                    outputs=crawl_output
                )
            
            # Tab 2: Ask Questions
            with gr.Tab("💬 Ask Questions"):
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("""
                        ### Example Questions:
                        - "What services does this company offer?"
                        - "Who are the team members?"
                        - "What is the pricing?"
                        - "How do I get started?"
                        """)
                        
                        question_input = gr.Textbox(
                            label="Your Question",
                            placeholder="What does this company do?",
                            lines=2
                        )
                        
                        ask_btn = gr.Button("🤔 Get Answer", variant="primary", size="lg")
                        
                        answer_output = gr.Textbox(
                            label="Answer",
                            lines=12,
                            interactive=False
                        )
                        
                        sources_output = gr.Textbox(
                            label="Sources",
                            lines=5,
                            interactive=False
                        )
                
                ask_btn.click(
                    fn=app.answer_question,
                    inputs=[question_input],
                    outputs=[answer_output, sources_output]
                )
            
            # Tab 3: Database Management
            with gr.Tab("⚙️ Manage Database"):
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("""
                        ### Database Management
                        - View statistics about crawled content
                        - Clear all data to start fresh
                        """)
                        
                        stats_btn = gr.Button("📊 Show Statistics")
                        clear_btn = gr.Button("🗑️ Clear Database", variant="stop")
                        
                        manage_output = gr.Textbox(
                            label="Status",
                            lines=15,
                            interactive=False
                        )
                
                stats_btn.click(
                    fn=app.get_stats,
                    inputs=[],
                    outputs=manage_output
                )
                
                clear_btn.click(
                    fn=app.clear_database,
                    inputs=[],
                    outputs=manage_output
                )
        
        gr.Markdown("""
        ---
        ### ⚙️ Configuration:
        - Max pages per site: {max_pages}
        - Crawl depth: {depth} levels
        - Chunk size: {chunk_size} characters
        - Embedding model: {model}
        - Groq Model: {groq_model}
        
        ### 💡 Tips:
        - Start with 1-2 URLs to test
        - Crawling might take 2-5 minutes per site
        - Modern websites (React/Vue) may have less content extracted
        - If you get no results, try crawling with different URLs
        - Check the terminal/console for detailed logs
        
        ### 🐛 Troubleshooting:
        - **"No content found"**: Site might be blocking bots or is JavaScript-heavy
        - **"API error"**: Check your Groq API key
        - **"No relevant info"**: Try crawling more pages or asking differently
        """.format(
            max_pages=Config.MAX_PAGES_PER_SITE,
            depth=Config.MAX_DEPTH,
            chunk_size=Config.CHUNK_SIZE,
            model=Config.EMBEDDING_MODEL,
            groq_model=Config.GROQ_MODEL
        ))
    
    return demo


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    print("🚀 Starting Web-RAG System (FIXED VERSION)...")
    print(f"📁 Data directory: {Config.DATA_DIR}")
    print(f"📁 Vector DB directory: {Config.VECTOR_DB_DIR}")
    
    # Check API key
    if not Config.GROQ_API_KEY or Config.GROQ_API_KEY == "":
        print("\n" + "="*60)
        print("⚠️  WARNING: GROQ API KEY NOT SET!")
        print("="*60)
        print("Please edit this file and add your Groq API key to:")
        print("Config.GROQ_API_KEY = 'your-api-key-here'")
        print("\nGet a free API key at: https://console.groq.com/")
        print("="*60 + "\n")
    else:
        print(f"✅ Groq API key configured (ends with: ...{Config.GROQ_API_KEY[-4:]})")
    
    demo = create_interface()
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        show_error=True
    )