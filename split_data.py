import json
import os
from urllib.parse import urlparse

# File paths
INPUT_FILE = r'c:\Users\MANVIK\Desktop\backup folder\skylabstech_full_data.json'
OUTPUT_DIR = r'c:\Users\MANVIK\Desktop\backup folder'

# Categories
CATEGORIES = {
    'about': 'skylabs_about.json',
    'services': 'skylabs_services.json',
    'products': 'skylabs_products.json',
    'blogs': 'skylabs_blogs.json',
    'contact': 'skylabs_contact.json'
}

def classify_url(url):
    url_lower = url.lower()
    parsed = urlparse(url_lower)
    path = parsed.path
    slug = path.split('/')[-1]
    if not slug and len(path.split('/')) > 1:
        slug = path.split('/')[-2]

    # --- 1. Strong Path Signals ---
    if '/blog' in path or '/news' in path:
        return 'blogs'
    
    # Products
    if '/product' in path or '/hardware' in path or '/details/' in path or 'store' in path:
        return 'products'
        
    if '/contact' in path:
        return 'contact'
    
    # Explicit 'services.html'
    if slug == 'services.html':
        return 'services'

    # --- 2. Keyword Analysis ---
    
    # SERVICE Keywords
    service_keywords = [
        'solution', 'system', 'management', 'telematics', 'gis', 'drone',
        'lmis', 'mdvr', 'dash-cam', 'videomatics', 'adas', 'dms',
        'automation', 'consulting', 'development', 'mining', 'waste',
        'tracking', 'software', 'app-development', 'cloud', 'security',
        'smart-city', 'fare-collection', 'charging-station', 'remote-sensing',
        'emergency-response', 'staffing', 'planning', 'omni', 'iot',
        'charging', 'electric', 'rfid', 'technology', 'sensing'
    ]
    
    # PRODUCT Keywords
    product_keywords = [
        'device', 'hardware', 'sensor', 'camera', 'tracker', 'reader', 
        'tag', 'card', 'lock', 'dvr', 'dashcam', 'uhf', 'terminal', 
        'machine', 'k30', 'k21', 'sf100', 'uface', 'x990', 'g500x',
        'dash', 'cam', 'mobile'
    ]
    
    # ABOUT Keywords
    about_keywords = [
        'about', 'company', 'overview', 'leadership', 'team', 'partner', 
        'career', 'success-stories', 'mission', 'vision', 'history', 
        'founder', 'director', 'client', 'privacy-policy', 'terms', 
        'disclaimer', 'contact'
    ]

    # Check Slug Coverage
    slug_parts = slug.lower().replace('.html', '').replace('-', ' ')
    
    # Priority: Product -> Service -> About
    
    if any(kw in slug_parts for kw in product_keywords):
        return 'products'

    if any(kw in slug_parts for kw in service_keywords):
        return 'services'
        
    if any(kw in slug_parts for kw in about_keywords):
        return 'about'

    # Fallback/Home page
    if path == '/' or path == '' or path == '/index.html' or path == '/index.php':
        return 'about' 
        
    # Final Fallback
    # If it's a deep page but has no keywords, it's safer to put in About (like Terms/Conditions)
    return 'about'

def main():
    print(f"Loading data from {INPUT_FILE}...")
    
    if not os.path.exists(INPUT_FILE):
        print(f"Error: {INPUT_FILE} not found.")
        return

    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        full_data = json.load(f)
        
    print(f"Total entries found: {len(full_data)}")
    
    # Initialize buckets
    buckets = {key: {} for key in CATEGORIES.keys()}
    
    # Categorize
    for url, data in full_data.items():
        category = classify_url(url)
        buckets[category][url] = data
        
    # Save separate files
    for cat, filename in CATEGORIES.items():
        count = len(buckets[cat])
        filepath = os.path.join(OUTPUT_DIR, filename)
        print(f"Saving {cat} category to {filename} ({count} entries)...")
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(buckets[cat], f, indent=4, ensure_ascii=False)
            
    # Save combined file
    combined_data = {}
    for cat_data in buckets.values():
        combined_data.update(cat_data)
        
    combined_filename = os.path.join(OUTPUT_DIR, 'skylabs_all_subsites_combined.json')
    print(f"Saving combined data to {combined_filename}...")
    with open(combined_filename, 'w', encoding='utf-8') as f:
        json.dump(combined_data, f, indent=4, ensure_ascii=False)
        
    print("Done!")

if __name__ == "__main__":
    main()
