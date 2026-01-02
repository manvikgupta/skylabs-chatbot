import json
import os
import numpy as np
from sentence_transformers import SentenceTransformer

# CONFIGURATION
MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDINGS_FILE = "embeddings.npy"
METADATA_FILE = "metadata.json"
DATA_FILE = "skylabs_all_subsites_combined.json"

def clean_text(text):
    """Basic text cleaning."""
    return " ".join(text.split())

def is_english(text):
    """Heuristic check for English text."""
    if not text:
        return True
    
    # Check 1: ASCII ratio
    # Most English text is predominantly ASCII.
    non_ascii_count = sum(1 for c in text if ord(c) > 127)
    if non_ascii_count / len(text) > 0.1: # Allow up to 10% special chars (e.g. quotes, dashes)
        return False
        
    return True

def load_data():
    """Load data from the combined JSON file."""
    if not os.path.exists(DATA_FILE):
        print(f"Error: {DATA_FILE} not found.")
        return []

    with open(DATA_FILE, 'r', encoding='utf-8') as f:
        data = json.load(f)

    chunks = []
    
    # Iterate over all pages
    for url, page_data in data.items():
        url_lower = url.lower()
        
        # 1. URL Path Filtering (Common language codes)
        if any(f"/{lang}/" in url_lower for lang in ['es', 'fr', 'cn', 'ar', 'de', 'it', 'pt', 'ru', 'jp', 'kr']):
            continue

        # Determine strict topic based on URL or content
        # Default topic
        topic = "general"
        
        # Topic Heuristics - PREFER EXACT MATCHES FIRST
        if "about" in url_lower or "company-overview" in url_lower: topic = "about us"
        elif "service" in url_lower: topic = "service"
        elif "product" in url_lower: topic = "product"
        elif "blog" in url_lower: topic = "blog"
        elif "contact" in url_lower: topic = "contact"
        elif "success" in url_lower: topic = "success stories"

        # Refine Service/Product topics
        if "gps" in url_lower: topic = "gps"
        elif "rfid" in url_lower: topic = "rfid"
        elif "dash" in url_lower: topic = "dashcam"
        elif "waste" in url_lower: topic = "solid waste management"
        elif "gate" in url_lower: topic = "gate automation"
        elif "battery" in url_lower: topic = "battery management"
        elif "fare" in url_lower: topic = "automated fare collection"
        elif "charging" in url_lower: topic = "electric charging station"
        elif "emergency" in url_lower: topic = "emergency response system"
        elif "adas" in url_lower: topic = "adas"
        elif "lmis" in url_lower: topic = "lmis"
        elif "itms" in url_lower: topic = "itms"
        elif "fleet" in url_lower or "telematics" in url_lower: topic = "fleet management"
        elif "drone" in url_lower: topic = "drone solutions" # ADDED THIS
        
        # Process Paragraphs
        paragraphs = page_data.get("paragraphs", [])
        
        # Also include title as a chunk
        title = page_data.get("title", "")
        if title:
            clean_title = clean_text(title)
            if is_english(clean_title):
                chunks.append({
                    "text": f"Page Title: {clean_title} - URL: {url}",
                    "topic": topic,
                    "type": "title",
                    "url": url
                })

        for p in paragraphs:
            text = clean_text(p)
            if len(text.split()) < 5: # Skip very short snippets
                continue
            
            # 2. Content Language Filtering
            if not is_english(text):
                continue
            
            # Determine type (heuristic)
            chunk_type = "general"
            if "/product" in url_lower: chunk_type = "product"
            elif "/service" in url_lower: chunk_type = "service"
            elif "drone" in url_lower: chunk_type = "service" # Force service type for drone solutions
            
            chunks.append({
                "text": text,
                "topic": topic,
                "type": chunk_type,
                "url": url
            })
            
    return chunks

def generate_embeddings():
    print(f"Loading data from {DATA_FILE}...")
    chunks = load_data()
    
    if not chunks:
        print("No data found to process.")
        return

    print(f"Generated {len(chunks)} chunks. Loading model {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)
    
    print("Encoding chunks...")
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, show_progress_bar=True)
    
    # Add IDs
    for i, chunk in enumerate(chunks):
        chunk["chunk_id"] = i
        
    print("Saving output files...")
    np.save(EMBEDDINGS_FILE, embeddings)
    with open(METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)
        
    print(f"Success! Saved {EMBEDDINGS_FILE} and {METADATA_FILE}.")

if __name__ == "__main__":
    generate_embeddings()
