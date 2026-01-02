import streamlit as st
import numpy as np
import json
from sentence_transformers import SentenceTransformer, util
from rank_bm25 import BM25Okapi
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
import re

# Helper: Ensure NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="Skylabs Chatbot",
    page_icon="🤖",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ============================================================================
# CUSTOM CSS STYLING
# ============================================================================

st.markdown("""
    <style>
    .main {
        padding-top: 1rem;
    }
    
    /* Chat message styling */
    .user-message {
        background-color: #e3f2fd;
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
        text-align: right;
        border-bottom-right-radius: 0;
    }
    
    .bot-message {
        background-color: #f5f5f5;
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
        border-bottom-left-radius: 0;
    }
    
    .chat-container {
        max-width: 800px;
        margin: 0 auto;
    }
    
    .header-section {
        text-align: center;
        padding: 1rem;
        margin-bottom: 1rem;
    }
    
    .input-container {
        position: fixed;
        bottom: 0;
        left: 0;
        right: 0;
        background: white;
        padding: 1rem;
        box-shadow: 0 -2px 10px rgba(0,0,0,0.1);
    }
    
    </style>
""", unsafe_allow_html=True)

# ============================================================================
# CONFIGURATION & CONSTANTS
# ============================================================================

# Define subjects and their synonyms/keywords
SUBJECT_KEYWORDS = {
    'RFID': ['rfid', 'radio frequency', 'tag', 'reader', 'asset tracking'],
    'Solid Waste Management': ['solid waste', 'waste management', 'waste collection', 'garbage tracking'],
    'Gate Automation': ['gate automation', 'boom barrier', 'parking gate', 'entry gate', 'authenticated access'],
    'Battery Management': ['battery management', 'bms', 'battery monitoring', 'battery safety'],
    'Automated Fare Collection': ['automated fare', 'fare collection', 'ticket system', 'ticketing', 'afcs'],
    'Electric Charging Station': ['charging station', 'ev charging', 'electric charging', 'charging infrastructure'],
    'Emergency Response System': ['emergency response', 'ers', 'ambulance tracking', 'medical assistance', 'dial 102'],
    'ADAS': ['adas', 'driver assistance', 'driver monitoring', 'dms', 'road safety'],
    'LMIS': ['lmis', 'land management', 'land acquisition', 'land records'],
    'Dash Cam': ['dash cam', 'dashcam', 'camera', 'video recording', 'dvr'],
    'GPS': ['gps', 'location', 'tracking', 'positioning', 'gnss'],
    'ITMS': ['itms', 'traffic management', 'intelligent traffic', 'bus tracking', 'pis', 'depot management'],
    'About Us': ['about us', 'skylabs overview', 'who are you', 'company details', 'expertise', 'how many clients', 'how many solutions', 'founder', 'ceo', 'leadership', 'team', 'directors', 'mission', 'company vision', 'strategic goal', 'partners', 'blog', 'company history', 'established', 'experience', 'about skylabs'],
    'Success Stories': ['success stories', 'success story', 'project story', 'case study', 'our projects', 'achievements', 'client success', 'stories'],
    'Fleet Management': ['fleet management', 'fleet', 'vehicle tracking', 'gps tracking', 'telematics'],
    'Drone Solutions': ['drone', 'uav', 'unmanned aerial vehicle', 'aerial survey', 'drone solution']
}

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def preprocess_text_for_word_matching(text):
    """Preprocess text for better word matching by normalizing and cleaning"""
    # Convert to lowercase
    text = text.lower()
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    # Remove punctuation but keep alphanumeric characters
    text = re.sub(r'[^\w\s]', '', text)
    # Tokenize into words
    words = text.split()
    # Remove empty strings
    words = [word for word in words if word]
    return words

def identify_subject(text):
    """Identify which subject(s) are present in the text with typo tolerance."""
    text_lower = text.lower()
    found_subjects = []
    
    # 1. Direct Keyword Check with Word Boundaries
    for subject, keywords in SUBJECT_KEYWORDS.items():
        # Check if subject name itself is in text as a word
        if re.search(r'\b' + re.escape(subject.lower()) + r'\b', text_lower):
            found_subjects.append(subject)
            continue
        
        # Check keywords/synonyms with word boundaries
        for kw in keywords:
            if re.search(r'\b' + re.escape(kw.lower()) + r'\b', text_lower):
                found_subjects.append(subject)
                break
                
    # 2. Fuzzy/Fragment check for common typos like "managment"
    # If no subject found, check for strong fragments
    if not found_subjects:
        if 'waste' in text_lower or ('manag' in text_lower and 'solid' in text_lower):
            found_subjects.append('Solid Waste Management')
        if 'gate' in text_lower or 'boom' in text_lower:
            found_subjects.append('Gate Automation')
        if 'battery' in text_lower or 'bms' in text_lower:
            found_subjects.append('Battery Management')
        if 'fare' in text_lower or 'ticket' in text_lower or 'afcs' in text_lower:
            found_subjects.append('Automated Fare Collection')
        if 'charging' in text_lower or 'ev' in text_lower:
            found_subjects.append('Electric Charging Station')
        if 'emergency' in text_lower or 'ers' in text_lower or 'ambulance' in text_lower:
            found_subjects.append('Emergency Response System')
        if 'adas' in text_lower or 'driver assist' in text_lower or 'dms' in text_lower:
            found_subjects.append('ADAS')
        if 'lmis' in text_lower or 'land manag' in text_lower or 'imis' in text_lower:
            found_subjects.append('LMIS')
        if 'rfid' in text_lower:
            found_subjects.append('RFID')
        if 'gps' in text_lower or 'track' in text_lower:
             found_subjects.append('GPS')
        if 'dash' in text_lower or 'came' in text_lower:
             found_subjects.append('Dash Cam')
        if 'who' in text_lower or 'about us' in text_lower or 'company overview' in text_lower or 'founder' in text_lower or 'ceo' in text_lower:
             found_subjects.append('About Us')
        if 'about' in text_lower and 'skylabs' in text_lower:
             found_subjects.append('About Us')
        
        if 'vision' in text_lower and 'night' not in text_lower:
             found_subjects.append('About Us')
        if 'mission' in text_lower or 'values' in text_lower or 'philosophy' in text_lower:
             found_subjects.append('About Us')
        if 'leadership' in text_lower or 'management team' in text_lower or 'founder' in text_lower or 'ceo' in text_lower:
             found_subjects.append('About Us')
        if 'owner' in text_lower or 'head' in text_lower:
             found_subjects.append('About Us')
        if 'fleet' in text_lower or 'telematics' in text_lower:
             found_subjects.append('Fleet Management')
        if 'drone' in text_lower or 'uav' in text_lower:
             found_subjects.append('Drone Solutions')
             
        if re.search(r'\b(success|story|stories|project|projects)\b', text_lower):
             found_subjects.append('Success Stories')
             
    return list(set(found_subjects))

def filter_sentences(text, locked_subject):
    """
    Split text into sentences and remove any that mention OTHER subjects.
    Also ensures the sentence stays relevant to the locked subject.
    """
    if not text:
        return ""
        
    sentences = sent_tokenize(text)
    filtered_sentences = []
    for sentence in sentences:
        subs = identify_subject(sentence)
        # Keep if it mentions the locked subject or doesn't mention others (neutral)
        if locked_subject in subs or not any(s != locked_subject for s in subs):
            filtered_sentences.append(sentence)
        
    return " ".join(filtered_sentences)

def enforce_word_count(text, min_words=40, max_words=80):
    """
    Ensure the answer is within the specific word count range if possible.
    """
    words = text.split()
    if not words: return ""
    
    # If it's already within range or shorter, return as matches
    if len(words) <= max_words:
        return text
        
    sentences = sent_tokenize(text)
    selected_sentences = []
    current_count = 0
    
    for s in sentences:
        w_count = len(s.split())
        # Add matches if we haven't exceeded max, OR if we haven't even hit min yet
        if current_count + w_count <= max_words or current_count < min_words:
            selected_sentences.append(s)
            current_count += w_count
        else:
            break
            
    return " ".join(selected_sentences)

# ============================================================================
# LOAD DATA (CACHED FOR PERFORMANCE)
# ============================================================================

# Removed cache to ensure latest metadata/embeddings are loaded
def load_chatbot_data():
    """Load embeddings, metadata, model, and build BM25 index once at startup"""
    
    # Show loading message
    with st.spinner("Loading chatbot data and building search index..."):
        try:
            embeddings = np.load('embeddings.npy')
        except FileNotFoundError:
            st.error("Embeddings file (embeddings.npy) not found. Please run run_embedding.py first.")
            st.stop()
        
        metadata = None
        for encoding in ['utf-8', 'latin-1', 'iso-8859-1', 'cp1252']:
            try:
                with open('metadata.json', 'r', encoding=encoding, errors='ignore') as f:
                    metadata = json.load(f)
                break
            except:
                continue
        
        if metadata is None:
            raise RuntimeError("Could not load metadata.json with any encoding")
        
        model = SentenceTransformer('all-MiniLM-L6-v2')
        try:
            import pickle
            with open('word_model.pkl', 'rb') as f:
                word_model = pickle.load(f)
        except:
            word_model = None
        
        corpus_tokens = [preprocess_text_for_word_matching(doc.get('text', '')) for doc in metadata]
        bm25 = BM25Okapi(corpus_tokens)
        
        return embeddings, metadata, model, bm25, word_model

try:
    embeddings, metadata, model, bm25, word_model = load_chatbot_data()
except Exception as e:
    st.error(f"Error loading chatbot data: {str(e)}")
    st.stop()

# ============================================================================
# SEMANTIC SEARCH & LOGIC FUNCTION
# ============================================================================

def get_best_answer(question):
    # --- Step 0: State Retrieval ---
    if "locked_subject" not in st.session_state:
        st.session_state.locked_subject = None
    
    current_locked_subject = st.session_state.locked_subject
    question_lower = question.lower().strip()

    # --- Step 0.5: Greetings & Exits ---
    clean_q = re.sub(r'[^\w\s]', '', question_lower)
    GREETINGS = ['hello', 'hi', 'hey', 'greetings', 'good morning', 'good afternoon', 'good evening', 'hi there']
    EXITS = ['bye', 'goodbye', 'exit', 'quit', 'see you', 'end', 'thanks', 'thank you']

    if clean_q in GREETINGS:
        return {
            'relevance': 1.0,
            'text': "Hello! Welcome to Skylabs. I am your AI assistant, ready to help you with information about our smart solutions and services. How can I assist you today?",
            'chunk_id': -1,
            'word_count': 0
        }
    
    if clean_q in EXITS:
        return {
            'relevance': 1.0,
            'text': "Goodbye! Thank you for visiting Skylabs. If you have more questions, feel free to ask. Have a wonderful day!",
            'chunk_id': -1,
            'word_count': 0
        }
    
    # --- Step 1 & 2: Subject Identification & LOCKING ---
    detected_subjects = identify_subject(question)
    
    # DEBUG
    # st.info(f"DEBUG: Question='{question}' | Subjects={detected_subjects} | Locked={current_locked_subject} | Intent={intent if 'intent' in locals() else '?'}")

    # If a new single subject is detected, we update the lock.
    if len(detected_subjects) == 1:
        st.session_state.locked_subject = detected_subjects[0]
        subject_to_use = detected_subjects[0]
    elif len(detected_subjects) > 1:
         return {
            'relevance': 1.0,
            'text': f"I see you're asking about a few things: {', '.join(detected_subjects)}. Which one can I help you with first?",
            'chunk_id': -1,
            'word_count': 0
        }
    else:
        subject_to_use = current_locked_subject

    # --- Step 3: Identify USER INTENT ---
    intent = "general"
    if "service" in question_lower or "solution" in question_lower:
        intent = "service"
    elif "product" in question_lower or "hardware" in question_lower or "tag" in question_lower or "reader" in question_lower:
        intent = "product"
    
    CORE_SERVICES = [
        "Solid Waste Management", "Gate Automation", "Battery Management", 
        "Automated Fare Collection", "Electric Charging Station", 
        "Emergency Response System", "ADAS", "LMIS", "Drone Solutions" 
    ]
    if subject_to_use in CORE_SERVICES and intent == "general":
        intent = "service"
    
    # st.info(f"DEBUG: SubjectToUse='{subject_to_use}' | Intent='{intent}'")

    # --- Special Handler: Success Stories / Projects ---
    if subject_to_use == 'Success Stories':
        stories = []
        seen_stories = set()
        for m in metadata:
            txt = m.get('text', '')
            if txt.startswith("Success Stories -"):
                content = txt.replace("Success Stories - ", "").strip()
                if content not in seen_stories:
                    seen_stories.add(content)
                    if ":" in content:
                        title, body = content.split(":", 1)
                        stories.append(f"- **{title.strip()}**: {body.strip()}")
                    else:
                        stories.append(f"- {content}")
        if stories:
            return {'relevance': 1.0, 'text': "Here is a summary of our key success stories and projects:\n\n" + "\n".join(stories), 'chunk_id': -1, 'word_count': 0}

    # --- Step 6: Failure Safety (Short/Unclear input) ---
    words = question_lower.split()
    if len(words) <= 2 and not subject_to_use:
        if any(term in question_lower for term in ['service', 'product', 'solution', 'price']):
             return {'relevance': 1.0, 'text': "Could you please specify which product or service you are interested in?", 'chunk_id': -1, 'word_count': 0}

    if not subject_to_use:
        pass

    # --- Hybrid Search ---
    search_query = question
    query_emb = model.encode(search_query.lower())
    sem_scores = util.pytorch_cos_sim(query_emb, embeddings)[0].numpy()
    sem_scores = np.maximum(sem_scores, 0)
    
    tokenized_query = preprocess_text_for_word_matching(search_query)
    bm25_scores = bm25.get_scores(tokenized_query)
    if bm25_scores.max() > 0:
        bm25_scores = bm25_scores / bm25_scores.max()
    
    q_words = set(tokenized_query)
    keyword_boosts = np.zeros(len(metadata))
    for i, m in enumerate(metadata):
        chunk_text = m.get('text', '').lower()
        match_count = 0
        for word in q_words:
            if len(word) > 3 and word in chunk_text:
                match_count += 1
                if word in ['vision', 'mission', 'founder', 'ceo', 'contact', 'team', 'leaders'] and word in chunk_text:
                    match_count += 2
        
        if match_count > 0:
            keyword_boosts[i] = match_count / len(q_words)

    # Adjusted weights: Higher BM25 (0.5) for better word matching, Lower Semantic (0.3)
    final_scores = 0.5 * bm25_scores + 0.3 * sem_scores + 0.2 * keyword_boosts
    
    top_k_indices = np.argsort(final_scores)[::-1][:20]
    
    best_result = None
    
    for idx in top_k_indices:
        candidate_metadata = metadata[idx]
        candidate_text = candidate_metadata['text']
        candidate_type = candidate_metadata.get('type', 'general')
        
        # DEBUG Candidate
        # st.text(f"Rank {idx}: Score={final_scores[idx]:.4f} | Topic={candidate_metadata.get('topic')} | Type={candidate_type}")
        
        # --- Strict Filtering ---
        if subject_to_use:
            metadata_topic = candidate_metadata.get('topic', '').lower()
            if metadata_topic:
                 # Map metadata topic to standardized subject name
                 mapped_topic = metadata_topic
                 TOPIC_MAP = {
                     'about': 'About Us', 'dash': 'Dash Cam', 'waste': 'Solid Waste Management',
                     'gate': 'Gate Automation', 'battery': 'Battery Management', 'fare': 'Automated Fare Collection',
                     'charging': 'Electric Charging Station', 'emergency': 'Emergency Response System',
                     'adas': 'ADAS', 'lmis': 'LMIS', 'rfid': 'RFID', 'gps': 'GPS', 'itms': 'ITMS',
                     'fleet': 'Fleet Management', 'telematics': 'Fleet Management', 'drone': 'Drone Solutions'
                 }
                 for k, v in TOPIC_MAP.items():
                     if k in metadata_topic:
                         mapped_topic = v
                         break
                 
                 if subject_to_use == 'Fleet Management' and mapped_topic == 'GPS':
                     mapped_topic = 'Fleet Management'
                 
                 if mapped_topic != 'general' and subject_to_use.lower() != mapped_topic.lower():
                      continue
            else:
                 pass

            if not metadata_topic or metadata_topic == 'general':
                chunk_subjects = identify_subject(candidate_text)
                if chunk_subjects and subject_to_use not in chunk_subjects:
                     # st.text(f"  -> REJECTED: Content subject mismatch. {chunk_subjects}")
                     continue
                
                if not chunk_subjects:
                    text_lower = candidate_text.lower()
                    subject_kws = SUBJECT_KEYWORDS.get(subject_to_use, [])
                    check_terms = [subject_to_use.lower()] + subject_kws
                    if not any(kw in text_lower for kw in check_terms):
                         # st.text(f"  -> REJECTED: No keyword match in fallback.")
                         continue

        if subject_to_use != 'Drone Solutions':
            if (intent == "product" and candidate_type not in ["product", "link"]) or \
               (intent == "service" and candidate_type not in ["service", "link"]):
                 continue

        best_result = {
            'relevance': float(final_scores[idx]),
            'text': candidate_text,
            'chunk_id': int(idx),
            'type': candidate_type
        }
        break 

    # --- Content Expansion for Title/Link Matches ---
    # If the finding is just a Page Title, grab the actual content of that page
    if best_result and (best_result.get('type') == 'title' or 'Page Title:' in best_result['text']):
        target_url = metadata[best_result['chunk_id']].get('url')
        if target_url:
            # Find all content chunks for this URL
            page_content = []
            for m in metadata:
                if m.get('url') == target_url and m.get('type') != 'title' and m.get('text'):
                    page_content.append(m['text'])
            
            if page_content:
                # Replace the title text with the actual page content
                best_result['text'] = " ".join(page_content)

    if not best_result or best_result['relevance'] < 0.10: 
         return {
            'relevance': 0.0,
            'text': "I apologize, but I couldn't find specific details matching your query on our website. Could you please rephrase your question?",
            'chunk_id': -1,
            'word_count': 0
        }

    # Final Post-Processing (Sentence filtering)
    final_text = best_result['text']
    if subject_to_use:
        # Don't filter sentences for Drone Solutions to avoid over-cleansing short descriptions
        if subject_to_use != 'Drone Solutions':
             final_text = filter_sentences(final_text, subject_to_use)
             
        if not final_text.strip():
             return {
                'relevance': 0.0,
                'text': "This information is not available on the Skylabs website.",
                'chunk_id': -1,
                'word_count': 0
            }
    
    # Enforce Word Count (40-80 words)
    final_text = enforce_word_count(final_text)

    return {
        'relevance': best_result['relevance'],
        'text': final_text,
        'chunk_id': best_result['chunk_id'],
        'word_count': len(final_text.split())
    }

# ============================================================================
# CHAT HISTORY MANAGEMENT
# ============================================================================

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# ============================================================================
# HEADER SECTION
# ============================================================================

st.markdown("""
<div class="header-section">
    <h1>🤖 Skylabs AI Chatbot</h1>
    <p>Ask me anything about Skylabs services!</p>
</div>
""", unsafe_allow_html=True)

# ============================================================================
# DISPLAY CHAT MESSAGES
# ============================================================================

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ============================================================================
# CHAT INPUT
# ============================================================================

if prompt := st.chat_input("Type your question here..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = get_best_answer(prompt)
            full_response = response['text']
            st.markdown(full_response)
    
    st.session_state.messages.append({"role": "assistant", "content": full_response})