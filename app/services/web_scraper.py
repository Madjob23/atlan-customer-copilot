import asyncio
import aiohttp
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
from typing import List, Dict, Set
import time
import logging
from dataclasses import dataclass

@dataclass
class ScrapedDocument:
    url: str
    title: str
    content: str
    section: str  # "docs" or "developer"
    last_updated: str = ""
    
class AtlanDocScraper:
    def __init__(self):
        self.base_urls = {
            "docs": "https://docs.atlan.com",
            "developer": "https://developer.atlan.com"
        }
        self.visited_urls: Set[str] = set()
        self.scraped_docs: List[ScrapedDocument] = []
        self.session = None
        
    async def __aenter__(self):
        """Async context manager entry"""
        connector = aiohttp.TCPConnector(limit=10, limit_per_host=5)
        timeout = aiohttp.ClientTimeout(total=30)
        self.session = aiohttp.ClientSession(
            connector=connector,
            timeout=timeout,
            headers={
                'User-Agent': 'Mozilla/5.0 (compatible; AtlanDocsBot/1.0)'
            }
        )
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit"""
        if self.session:
            await self.session.close()
    
    async def fetch_page(self, url: str) -> str:
        """Fetch a single page with error handling"""
        try:
            async with self.session.get(url) as response:
                if response.status == 200:
                    return await response.text()
                else:
                    logging.warning(f"Failed to fetch {url}: Status {response.status}")
                    return ""
        except Exception as e:
            logging.error(f"Error fetching {url}: {str(e)}")
            return ""
    
    def clean_content(self, soup: BeautifulSoup) -> str:
        """Extract and clean main content from HTML"""
        
        # Remove unwanted elements
        for element in soup(['script', 'style', 'nav', 'header', 'footer', 'aside']):
            element.decompose()
        
        # Try to find main content area
        main_content = (
            soup.find('main') or 
            soup.find('article') or 
            soup.find('div', class_=['content', 'main-content', 'documentation']) or
            soup.find('body')
        )
        
        if not main_content:
            return ""
        
        # Extract text and preserve some structure
        content_parts = []
        
        for element in main_content.find_all(['h1', 'h2', 'h3', 'h4', 'p', 'li', 'code', 'pre']):
            text = element.get_text().strip()
            if text:
                # Add headers with markdown formatting
                if element.name in ['h1', 'h2', 'h3', 'h4']:
                    level = int(element.name[1])
                    content_parts.append(f"\n{'#' * level} {text}\n")
                elif element.name in ['code', 'pre']:
                    content_parts.append(f"`{text}`")
                else:
                    content_parts.append(text)
        
        return "\n".join(content_parts)
    
    def extract_links(self, soup: BeautifulSoup, base_url: str) -> List[str]:
        """Extract relevant internal links"""
        links = []
        
        for link in soup.find_all('a', href=True):
            href = link['href']
            full_url = urljoin(base_url, href)
            
            # Only include links to the same domain
            if urlparse(full_url).netloc == urlparse(base_url).netloc:
                # Skip certain file types and fragments
                if not any(full_url.lower().endswith(ext) for ext in ['.pdf', '.zip', '.jpg', '.png']):
                    if '#' in full_url:
                        full_url = full_url.split('#')[0]  # Remove fragments
                    links.append(full_url)
        
        return list(set(links))  # Remove duplicates
    
    async def scrape_page(self, url: str, section: str) -> ScrapedDocument:
        """Scrape a single page and return structured document"""
        
        if url in self.visited_urls:
            return None
        
        self.visited_urls.add(url)
        print(f"Scraping: {url}")
        
        html = await self.fetch_page(url)
        if not html:
            return None
        
        soup = BeautifulSoup(html, 'html.parser')
        
        # Extract title
        title_element = soup.find('title') or soup.find('h1')
        title = title_element.get_text().strip() if title_element else "Untitled"
        
        # Clean and extract content
        content = self.clean_content(soup)
        
        if len(content.strip()) < 100:  # Skip pages with very little content
            return None
        
        return ScrapedDocument(
            url=url,
            title=title,
            content=content,
            section=section
        )
    
    async def discover_urls(self, start_url: str, max_depth: int = 2) -> List[str]:
        """Discover URLs to scrape through breadth-first traversal"""
        
        urls_to_visit = [(start_url, 0)]  # (url, depth)
        discovered_urls = set([start_url])
        
        while urls_to_visit:
            current_url, depth = urls_to_visit.pop(0)
            
            if depth >= max_depth:
                continue
            
            html = await self.fetch_page(current_url)
            if html:
                soup = BeautifulSoup(html, 'html.parser')
                links = self.extract_links(soup, current_url)
                
                for link in links[:20]:  # Limit links per page
                    if link not in discovered_urls:
                        discovered_urls.add(link)
                        urls_to_visit.append((link, depth + 1))
            
            # Rate limiting
            await asyncio.sleep(0.5)
        
        return list(discovered_urls)
    
    async def scrape_section(self, section: str, max_pages: int = 50) -> List[ScrapedDocument]:
        """Scrape a documentation section"""
        
        base_url = self.base_urls[section]
        print(f"\nDiscovering URLs for {section}...")
        
        # Discover URLs to scrape
        urls_to_scrape = await self.discover_urls(base_url, max_depth=3)
        urls_to_scrape = urls_to_scrape[:max_pages]  # Limit total pages
        
        print(f"Found {len(urls_to_scrape)} URLs to scrape for {section}")
        
        # Scrape pages concurrently (but with limits)
        scraped_docs = []
        semaphore = asyncio.Semaphore(5)  # Limit concurrent requests
        
        async def scrape_with_semaphore(url):
            async with semaphore:
                doc = await self.scrape_page(url, section)
                if doc:
                    scraped_docs.append(doc)
                await asyncio.sleep(0.2)  # Rate limiting
        
        # Process in batches
        batch_size = 10
        for i in range(0, len(urls_to_scrape), batch_size):
            batch = urls_to_scrape[i:i + batch_size]
            tasks = [scrape_with_semaphore(url) for url in batch]
            await asyncio.gather(*tasks, return_exceptions=True)
            
            print(f"Completed batch {i//batch_size + 1}/{(len(urls_to_scrape) + batch_size - 1)//batch_size}")
        
        return scraped_docs
    
    async def scrape_all(self, max_pages_per_section: int = 30) -> List[ScrapedDocument]:
        """Scrape both documentation sections"""
        
        all_docs = []
        
        for section in ["docs", "developer"]:
            print(f"\n{'='*50}")
            print(f"Scraping {section.upper()} section...")
            print(f"{'='*50}")
            
            try:
                docs = await self.scrape_section(section, max_pages_per_section)
                all_docs.extend(docs)
                print(f"\nSuccessfully scraped {len(docs)} documents from {section}")
            except Exception as e:
                print(f"Error scraping {section}: {str(e)}")
        
        print(f"\nTotal documents scraped: {len(all_docs)}")
        return all_docs

# Standalone scraping function
async def scrape_atlan_docs(max_pages_per_section: int = 30) -> List[ScrapedDocument]:
    """
    Main function to scrape Atlan documentation.
    
    Args:
        max_pages_per_section: Maximum pages to scrape per section
    
    Returns:
        List of scraped documents
    """
    
    async with AtlanDocScraper() as scraper:
        return await scraper.scrape_all(max_pages_per_section)

# CLI usage
if __name__ == "__main__":
    async def main():
        docs = await scrape_atlan_docs(max_pages_per_section=20)
        
        print(f"\nScraping completed!")
        print(f"Total documents: {len(docs)}")
        
        # Show sample
        if docs:
            print(f"\nSample document:")
            print(f"Title: {docs[0].title}")
            print(f"URL: {docs[0].url}")
            print(f"Content preview: {docs[0].content[:200]}...")
    
    asyncio.run(main())