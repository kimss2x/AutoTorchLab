import os
import time
import hashlib
import logging
import requests
from urllib.parse import urljoin, urlparse
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

class SimpleCrawler:
    def __init__(self, config):
        self.config = config
        self.seed_urls = config['seed_urls']
        self.max_pages = config['max_pages']
        self.output_dir = config['output_dir']
        self.delay = config.get('request_delay', 1.0)
        self.visited = set()
        
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)

    def crawl(self):
        logger.info("Starting crawl...")
        queue = list(self.seed_urls)
        count = 0

        while queue and count < self.max_pages:
            url = queue.pop(0)
            if url in self.visited:
                continue
            
            self.visited.add(url)
            
            try:
                logger.info(f"Fetching: {url}")
                content, links = self._fetch_and_parse(url)
                if content:
                    self._save_content(url, content)
                    count += 1
                
                # Add new links to queue
                for link in links:
                    if link not in self.visited and link not in queue:
                        queue.append(link)
                
                time.sleep(self.delay)
                
            except Exception as e:
                logger.error(f"Failed to process {url}: {e}")

        logger.info(f"Crawl finished. Processed {count} pages.")

    def _fetch_and_parse(self, url):
        try:
            # Use a standard browser User-Agent to avoid being blocked
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
            }
            response = requests.get(url, headers=headers, timeout=10)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # Extract main text
            # For Wikipedia, the main content is usually in 'mw-content-text'
            content_div = soup.find('div', id='mw-content-text')
            if content_div:
                paragraphs = content_div.find_all('p')
            else:
                paragraphs = soup.find_all('p') # Fallback
                
            text = "\n\n".join([p.get_text().strip() for p in paragraphs if len(p.get_text().strip()) > 50])
            
            # Extract links
            links = []
            domain = urlparse(url).netloc
            base_url = f"{urlparse(url).scheme}://{domain}"

            for a in soup.find_all('a', href=True):
                href = a['href']
                full_url = urljoin(url, href)
                parsed_href = urlparse(full_url)
                
                # Filter Logic:
                # 1. Must be HTTP/HTTPS
                # 2. Must be on the same domain (e.g. en.wikipedia.org)
                # 3. Avoid special Wikipedia namespaces (File:, Talk:, Special:, etc.)
                if (full_url.startswith('http') and 
                    parsed_href.netloc == domain and
                    ':' not in parsed_href.path.split('/')[-1] and # heuristic to avoid Special: etc
                    '#' not in full_url): # Avoid anchors
                    
                    links.append(full_url)
            
            return text, links
            
        except requests.RequestException as e:
            logger.warning(f"Request error for {url}: {e}")
            return None, []

    def _save_content(self, url, content):
        # Create a filename based on URL hash
        url_hash = hashlib.md5(url.encode('utf-8')).hexdigest()
        filename = os.path.join(self.output_dir, f"{url_hash}.txt")
        
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(f"URL: {url}\n")
            f.write(f"DATE: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("-" * 40 + "\n")
            f.write(content)
        
        logger.info(f"Saved {filename}")
