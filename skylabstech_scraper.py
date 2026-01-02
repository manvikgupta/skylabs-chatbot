import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
import json
import time

# CONFIGURATION

START_URL = "https://www.skylabstech.com/"
DOMAIN = urlparse(START_URL).netloc
HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; WebScraper/1.0)"
}
DELAY = 1  # seconds between requests

visited_urls = set()
scraped_data = {}

# SCRAPE SINGLE PAGE

def scrape_page(url):
    try:
        response = requests.get(url, headers=HEADERS, timeout=15)
        if response.status_code != 200:
            return None, []

        soup = BeautifulSoup(response.text, "html.parser")

        page_data = {
            "url": url,
            "title": soup.title.string.strip() if soup.title else "",
            "meta_description": "",
            "headings": {},
            "paragraphs": [],
            "lists": [],
            "links": [],
            "images": []
        }

        # Meta description
        meta_desc = soup.find("meta", attrs={"name": "description"})
        if meta_desc:
            page_data["meta_description"] = meta_desc.get("content", "")

        # Headings h1–h6
        for i in range(1, 7):
            tag = f"h{i}"
            page_data["headings"][tag] = [
                h.get_text(strip=True)
                for h in soup.find_all(tag)
                if h.get_text(strip=True)
            ]

        # Paragraph text
        for p in soup.find_all("p"):
            text = p.get_text(strip=True)
            if text:
                page_data["paragraphs"].append(text)
        
        # Service-specific content (capture service descriptions, features, etc.)
        service_selectors = [
            "div.service", "div.service-item", "div.service-box",  # Common service containers
            ".service-content", ".service-description", ".service-details",
            ".feature", ".feature-item", ".feature-box",  # Features related to services
            ".solution", ".solution-item",  # Solutions as services
            "[class*='service']", "[class*='solution']", "[class*='feature']"  # Wildcard matching
        ]
        
        for selector in service_selectors:
            for element in soup.select(selector):
                text = element.get_text(strip=True)
                if text and len(text) > 20:  # Only add substantial content
                    page_data["paragraphs"].append(text)
        
        # Specific service-related tags
        for tag in [".card", ".panel", ".tab-content", ".accordion-item"]:
            for element in soup.select(tag):
                text = element.get_text(strip=True)
                if text and len(text) > 20:
                    page_data["paragraphs"].append(text)

        # Lists
        for ul in soup.find_all(["ul", "ol"]):
            items = [li.get_text(strip=True) for li in ul.find_all("li")]
            if items:
                page_data["lists"].append(items)

        # Images
        for img in soup.find_all("img"):
            src = img.get("src")
            if src:
                page_data["images"].append({
                    "alt": img.get("alt", ""),
                    "src": urljoin(url, src)
                })

        # Links
        internal_links = []
        for a in soup.find_all("a", href=True):
            full_url = urljoin(url, a["href"])
            parsed = urlparse(full_url)

            # Only add links with meaningful text (likely service links)
            link_text = a.get_text(strip=True)
            if len(link_text) > 2:  # Only include links with substantial text
                page_data["links"].append({
                    "text": link_text,
                    "url": full_url
                })

            if parsed.netloc == DOMAIN:
                clean_url = parsed.scheme + "://" + parsed.netloc + parsed.path
                # Only add internal links that seem to be service-related
                if any(keyword in clean_url.lower() for keyword in ['service', 'solution', 'product', 'technology', 'feature']):
                    internal_links.append(clean_url)
                elif clean_url not in internal_links:  # Add other internal links too
                    internal_links.append(clean_url)

        return page_data, internal_links

    except Exception as e:
        print(f"Error scraping {url}: {e}")
        return None, []

# CRAWLER

def crawl_site(start_url):
    queue = [start_url]

    while queue:
        current_url = queue.pop(0)

        if current_url in visited_urls:
            continue

        print(f"Scraping: {current_url}")
        visited_urls.add(current_url)

        page_data, new_links = scrape_page(current_url)
        if page_data:
            scraped_data[current_url] = page_data

        for link in new_links:
            if link not in visited_urls:
                queue.append(link)

        time.sleep(DELAY)


# RUN SCRAPER

crawl_site(START_URL)

# SAVE OUTPUT
with open("skylabstech_full_data.json", "w", encoding="utf-8") as f:
    json.dump(scraped_data, f, indent=4, ensure_ascii=False)

print("\nScraping completed successfully.")
print(f"Total pages scraped: {len(scraped_data)}")
print("Output saved as skylabstech_full_data.json")
