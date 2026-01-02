#!/usr/bin/env python3
"""
Skylabs Semantic Chatbot (Enhanced Hybrid Search – Grammar Polished)

Features:
- Hybrid Search (BM25 + Semantic)
- Dynamic Weights
- Keyword Boosting
- Sentence Deduplication
- Strong Junk Filtering
- Proper Grammar & Punctuation
"""

import json
import re
import hashlib
import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer, util
import nltk
from nltk.tokenize import sent_tokenize
from rank_bm25 import BM25Okapi

# ================================
# CONFIG
# ================================

EMBEDDINGS_FILE = "embeddings.npy"
METADATA_FILE = "metadata.json"
MODEL_NAME = "all-MiniLM-L6-v2"

TOP_K = 4
MIN_WORDS = 40
MAX_WORDS = 90

BASE_BM25_WEIGHT = 0.6
BASE_SEMANTIC_WEIGHT = 0.4

IMPORTANT_KEYWORDS = {
    "erp", "iot", "fleet", "gps", "tracking",
    "automation", "cloud", "analytics", "dashboard",
    "device", "sensor", "monitoring",
    "contact", "phone", "email", "address", "call", "office",
    "owner", "ceo", "founder", "leader", "director",
    "social", "media", "linkedin", "facebook", "twitter", "connect",
    "partner", "alliance", "success", "story", "project", "case",
    "mdvr", "camera", "recorder", "video", "surveillance",
    "staffing", "hiring", "recruitment", "job", "career",
    "itms", "traffic", "transit", "transport", "bus",
    "dashcam", "wifi", "rfid", "product", "iot", "sensor",
    "blog", "news", "list", "article"
}

# ================================
# NLTK SETUP
# ================================

try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt", quiet=True)

# ================================
# TEXT UTILITIES
# ================================

def clean_text(text: str) -> str:
    # typos
    text = text.replace("sklyabs", "skylabs").replace("sky labs", "skylabs")
    return re.sub(r"\s+", " ", text).strip()

def preprocess_for_bm25(text: str):
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    return text.split()

def restore_formatting(text: str) -> str:
    """Heuristic restoration of punctuation and sentence boundaries."""
    if not text:
        return ""

    # 1. Split mashed words e.g. "pricingLet" -> "pricing. Let"
    # Matches 2+ lowercase letters, then Uppercase followed by lowercase
    # This avoids splitting "LoRa" (L is uppercase) or "IoT"
    text = re.sub(r'([a-z]{2})([A-Z][a-z])', r'\1. \2', text)
    
    # 2. Insert period before common sentence starters if follows a lowercase letter
    # List of likely sentence starters in this corpus
    # Removed "Skylabs" as it is often a mid-sentence object
    starters = r"(We|Our|The|It|This|These|Those|If|When|As|For|Join|Contact|Why|Let|In\s+addition|Moreover|search|Find)"
    text = re.sub(r'([a-z])\s+(' + starters + r')\b', r'\1. \2', text)
    
    return text

def fix_text_formatting(text: str) -> str:
    if not text:
        return ""

    # Run restoration first
    text = restore_formatting(text)

    # Add space after punctuation if missing
    text = re.sub(r'([.!?])([A-Za-z])', r'\1 \2', text)
    text = re.sub(r',([A-Za-z])', r', \1', text)

    # Capitalize first letter
    text = text[0].upper() + text[1:]
    
    # Ensure ends with punctuation
    if text[-1] not in ".!?":
        text += "."

    return text

def polish_grammar(text: str) -> str:
    """Final grammar & punctuation pass."""
    if not text:
        return ""

    text = re.sub(r"\s+", " ", text)
    
    # Deduplicate punctuation
    text = re.sub(r"[.]{2,}", ".", text)
    text = re.sub(r"[!?]{2,}", "!", text)
    
    # Ensure space after punctuation
    text = re.sub(r"([.!?])([A-Za-z])", r"\1 \2", text)

    # Capitalize start of sentences
    def cap(match):
        return match.group(1) + match.group(2).upper()
    text = re.sub(r"(^|[.!?]\s+)([a-z])", cap, text)

    if text[-1] not in ".!?":
        text += "."

    return text.strip()

def is_junk(text: str) -> bool:
    if len(text.split()) < 8:
        return True

    junk_patterns = [
        r"all rights reserved",
        r"privacy policy",
        r"terms & conditions",
        r"copyright",
        r"home\s+about",
        r"navigation",
    ]

    # Allow "contact us" if it looks like actual contact info (has digits or @)
    if "contact us" in text.lower():
        if not re.search(r"(\d|@)", text):
            junk_patterns.append(r"contact us")

    link_ratio = text.count("http") / max(len(text.split()), 1)
    if link_ratio > 0.15:
        return True

    return any(re.search(p, text, re.I) for p in junk_patterns)

# ================================
# ANSWER CONTROL
# ================================

def limit_answer_length(text: str, min_words, max_words):
    sentences = sent_tokenize(text)
    selected = []
    word_count = 0

    for s in sentences:
        wc = len(s.split())
        if not selected or word_count + wc <= max_words:
            selected.append(s)
            word_count += wc
        if word_count >= min_words and len(selected) >= 2:
            break

    return " ".join(selected)

def deduplicate_sentences(text: str) -> str:
    seen = set()
    result = []

    for s in sent_tokenize(text):
        h = hashlib.md5(s.lower().encode()).hexdigest()
        if h not in seen:
            seen.add(h)
            result.append(s)

    return " ".join(result)

# ================================
# LOAD MODELS & DATA
# ================================

@st.cache_resource
def load_data():
    model = SentenceTransformer(MODEL_NAME)

    embeddings = np.load(EMBEDDINGS_FILE)
    with open(METADATA_FILE, "r", encoding="utf-8", errors="ignore") as f:
        metadata = json.load(f)

    if len(metadata) != embeddings.shape[0]:
        raise ValueError("Metadata and embeddings count mismatch")

    corpus_tokens = [
        preprocess_for_bm25(doc.get("text", ""))
        for doc in metadata
    ]

    bm25 = BM25Okapi(corpus_tokens)
    return model, embeddings, metadata, bm25

try:
    model, embeddings, metadata, bm25 = load_data()
except Exception as e:
    st.error(f"Startup error: {e}")
    st.stop()

# ================================
# RETRIEVAL LOGIC
# ================================

def dynamic_weights(query: str):
    q_tokens = set(preprocess_for_bm25(query))
    keyword_hits = len(q_tokens & IMPORTANT_KEYWORDS)

    if keyword_hits >= 1 and len(q_tokens) <= 6:
        return 0.75, 0.25
    return BASE_BM25_WEIGHT, BASE_SEMANTIC_WEIGHT

def retrieve_relevant_chunks(query: str, top_k: int):
    bm25_w, sem_w = dynamic_weights(query)

    query_emb = model.encode(query, convert_to_tensor=True)
    sem_scores = util.cos_sim(query_emb, embeddings)[0].cpu().numpy()
    sem_scores = np.maximum(sem_scores, 0)

    q_tokens = preprocess_for_bm25(query)
    bm25_scores = bm25.get_scores(q_tokens)
    if bm25_scores.max() > 0:
        bm25_scores /= bm25_scores.max()

    keyword_overlap = np.array([
        len(set(q_tokens) & set(preprocess_for_bm25(m["text"])))
        for m in metadata
    ])
    keyword_boost = keyword_overlap / max(keyword_overlap.max(), 1)

    final_scores = (
        bm25_w * bm25_scores +
        sem_w * sem_scores +
        0.15 * keyword_boost
    )

    top_indices = np.argsort(final_scores)[-top_k:][::-1]

    chunks = []
    for idx in top_indices:
        if final_scores[idx] < 0.18:
            continue
        text = metadata[idx]["text"].strip()
        if not is_junk(text):
            if text[-1] not in ".!?":
                text += "."
            chunks.append(text)

    return chunks

# ================================
# ANSWER GENERATION
# ================================

def generate_answer(query: str, history=[]) -> str:
    query_lower = query.lower().strip()
    # 1. Normalize Query
    query_lower = query_lower.replace("dash cam", "dashcam").replace("dash cams", "dashcam")

    # Define Core Subjects for Strict Filtering
    STRICT_TOPICS = ["rfid", "dashcam", "gps", "fleet", "itms", "mdvr", "drone", "staffing", "erp", "iot", "lock", "meter", "sensor"]
    
    # Detect Topic in current query
    current_topic = None
    for t in STRICT_TOPICS:
        if t in query_lower:
            current_topic = t
            break

    forced_topic = None

    # 2. Handle Clarification Response (Multi-turn)
    # History includes the current message at the end.
    if history and len(history) >= 2:
        last_bot_msg = history[-2]["content"].lower()
        
        if "product or service" in last_bot_msg and "regarding" in last_bot_msg:
            try:
                start = last_bot_msg.find("regarding ") + len("regarding ")
                end = last_bot_msg.find(",")
                if start != -1 and end != -1:
                    topic = last_bot_msg[start:end].strip()
                    if topic:
                        forced_topic = topic
                        # Refine query based on user selection
                        if "product" in query_lower or "hardware" in query_lower:
                            query = f"{topic} hardware device features"
                        elif "service" in query_lower or "software" in query_lower:
                            query = f"{topic} software solution platform"
            except:
                pass

    # Use forced_topic if available (from clarification), otherwise use current_topic
    active_filter_topic = forced_topic if forced_topic else current_topic

    # 3. Trigger Clarification for Ambiguous Items
    # Only if we found a topic BUT user didn't specify Product/Service intent
    # And we aren't already forcing it.
    
    has_specific_intent = any(x in query_lower for x in ["product", "service", "hardware", "software", "solution", "list", "blog", "contact"])
    
    # Define Ambiguous Items that have both Product & Service aspects
    ambiguous_items = ["dashcam", "gps", "rfid", "mdvr"]

    if active_filter_topic in ambiguous_items and not has_specific_intent and not forced_topic:
        # Check if we already asked
        already_asked = False
        if len(history) >= 2 and "product or service" in history[-2]["content"].lower():
             already_asked = True

        if not already_asked:
             return (
                 f"Regarding {active_filter_topic}, are you interested in the **Product** (hardware/device) "
                 f"or the **Service** (software/solution)? Please type 'Product' or 'Service'."
             )

    # 4. Basic Greetings
    if query_lower in {"hi", "hello", "hey"}:
        return (
            "Hello! I am the Skylabs AI assistant. "
            "I can help you with Products (hardware like Dashcams, GPS), "
            "Services (software like ITMS, ERP), and Concepts."
        )

    # RULE 1 & 2: Identify Category (Variables needed for filtering later)
    # Product = hardware, physical items
    product_keywords = ["dashcam", "camera", "gps", "device", "hardware", "sensor", "meter", "lock", "rfid tag"]
    is_product_query = any(k in query_lower for k in product_keywords)

    # Service = software, systems, solutions
    service_keywords = ["system", "software", "solution", "platform", "app", "application", "management", "consulting", "staffing", "itms", "erp"]
    is_service_query = any(k in query_lower for k in service_keywords)
    
    # Concept = "what is", "define", "meaning"
    is_concept_query = any(k in query_lower for k in ["what is", "define", "meaning", "concept of"])


    # 5. Hardcoded Product List Handling
    if "list" in query_lower and ("product" in query_lower or "service" in query_lower):
        return (
            "Here are 4 of our top services:\n"
            "1. Fleet Management System (GPS Tracking)\n"
            "2. MDVR & Wifi Dashcam Solutions\n"
            "3. Intelligent Transport Management System (ITMS)\n"
            "4. IoT & Remote Sensing Solutions"
        )
    
    # ... (Skipping Blog/Location/Contact/Appointment blocks which remain same) ...
    # They are safe as they look for specific keywords which usually won't overlap with strict topics 
    # unless user asks "RFID blog", in which case blog handler takes precedence which is fine.

    # 10. Standard Retrieval
    chunks = retrieve_relevant_chunks(query, TOP_K)
    
    # 11. STRICT FILTERING LOGIC (The Core Requirement)
    
    # A. Apply Core Subject Filter
    # If we identified a specific topic (RFID, Dashcam, etc.), DISCARD everything else.
    if active_filter_topic:
        filtered = []
        for c in chunks:
            # Check if chunk contains the topic word
            if active_filter_topic in c.lower():
                filtered.append(c)
        
        if not filtered:
             return f"Information about {active_filter_topic} is currently unavailable in our database."
        
        chunks = filtered

    # B. Apply Forced Topic Filter (Redundant but safe)
    if forced_topic and chunks:
        # We already filtered by active_filter_topic (which equals forced_topic here)
        pass 


    # Continue to standard filtering...
    # 8. strict Filtering Logic (Success Stories & Product/Service Separation)
    wants_stories = any(w in query_lower for w in ["success", "story", "stories", "case", "project", "client"])
    
    filtered_chunks = []
    found_concepts = []

    for c in chunks:
        c_lower = c.lower()
        
        # Filter Success Stories unless explicitly asked
        if c.startswith("Success Stories") and not wants_stories:
            continue
            
        # RULE 3: Product Query -> Prefer Product Content
        if is_product_query and not is_service_query:
            # If chunk talks about "system", "management", "solution" excessively, might be service
            # For now, strict check: if chunk is labeled "Service" or "Solution" header in text (if we had headers)
            # relying on content: if it mentions specific product features
            pass

        # RULE 5: Concept Query -> Look for definitions
        if is_concept_query:
            if "is a" in c_lower or "refers to" in c_lower or "defined as" in c_lower:
                found_concepts.append(c)
        
        filtered_chunks.append(c)

    # Use found concepts if it was a concept query
    if is_concept_query and found_concepts:
        final_chunks = found_concepts
    elif filtered_chunks:
        final_chunks = filtered_chunks
    else:
         # Fallback logic
         if chunks and wants_stories:
             final_chunks = chunks
         else:
             # RULE 6: Explicitly say if we don't have info
             category = "product" if is_product_query else "service" if is_service_query else "information"
             return f"I could not find specific {category} details for that in our current database. Please try checking our Product List."

    text = clean_text(" ".join(final_chunks))
    text = deduplicate_sentences(text)
    text = fix_text_formatting(text)
    text = limit_answer_length(text, MIN_WORDS, MAX_WORDS)
    text = polish_grammar(text)

    return text

# ================================
# STREAMLIT UI
# ================================

st.set_page_config(page_title="Skylabs AI Chatbot", layout="centered")
st.title("Skylabs AI Chatbot")
st.caption("Hybrid Search • Keyword-Aware • Grammatically Clean AI")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

query = st.chat_input("Ask about our services...")

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.write(query)

    with st.chat_message("assistant"):
        with st.spinner("Analyzing..."):
            response = generate_answer(query, st.session_state.messages)
        st.write(response)

    st.session_state.messages.append({"role": "assistant", "content": response})
