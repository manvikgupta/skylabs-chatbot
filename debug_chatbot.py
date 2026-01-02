import numpy as np
import json
from sentence_transformers import SentenceTransformer, util
from rank_bm25 import BM25Okapi
import re

# MOCK DATA LOADING
embeddings = np.load('embeddings.npy')
with open('metadata.json', 'r', encoding='utf-8') as f:
    metadata = json.load(f)
model = SentenceTransformer('all-MiniLM-L6-v2')

SUBJECT_KEYWORDS = {
    'Drone Solutions': ['drone', 'uav', 'unmanned aerial vehicle', 'aerial survey', 'drone solution'],
    'RFID': ['rfid']
}

def preprocess_text_for_word_matching(text):
    text = text.lower()
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\w\s]', '', text)
    words = text.split()
    return [word for word in words if word]

corpus_tokens = [preprocess_text_for_word_matching(doc['text']) for doc in metadata]
bm25 = BM25Okapi(corpus_tokens)

def identify_subject(text):
    text_lower = text.lower()
    found = []
    if 'drone' in text_lower: found.append('Drone Solutions')
    if 'rfid' in text_lower: found.append('RFID')
    return list(set(found))

def get_answer(question):
    print(f"Question: {question}")
    subjects = identify_subject(question)
    subject_to_use = subjects[0] if subjects else None
    print(f"Subject: {subject_to_use}")

    # Search
    q_emb = model.encode(question.lower())
    sem_scores = util.pytorch_cos_sim(q_emb, embeddings)[0].numpy()
    
    tokens = preprocess_text_for_word_matching(question)
    bm25_scores = bm25.get_scores(tokens)
    if bm25_scores.max() > 0: bm25_scores /= bm25_scores.max()
    
    final_scores = 0.4 * bm25_scores + 0.4 * sem_scores
    top_k = np.argsort(final_scores)[::-1][:10]
    
    for idx in top_k:
        md = metadata[idx]
        topic = md.get('topic', '')
        score = final_scores[idx]
        
        # LOGIC CHECK
        mapped_topic = topic
        if 'drone' in topic: mapped_topic = 'Drone Solutions'
        elif 'rfid' in topic: mapped_topic = 'RFID'
        
        print(f"Candidate: {score:.4f} | Topic: {topic} | Mapped: {mapped_topic}")
        
        if mapped_topic == 'general': pass
        elif subject_to_use and subject_to_use.lower() != mapped_topic.lower():
            print("  -> BLOCKED by Subject Filter")
            continue
            
        print("  -> ACCEPTED")
        return md['text']
        
    return "No result"

print("--- TEST ---\n")
print(get_answer("Tell me about drone solutions"))
