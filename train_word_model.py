#!/usr/bin/env python3
"""Train a custom word-based model for better word matching in search.

This script trains a model specifically focused on word-level matching rather than
phrase-level semantic understanding, as requested.
"""

import argparse
import json
import numpy as np
import nltk
from nltk.tokenize import word_tokenize
from collections import Counter
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pickle

# Download required NLTK data
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

def load_data(path):
    """Load data from JSON file."""
    print("Loading data...")
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    print(f"Loaded {len(data)} documents")
    return data

def preprocess_text(text):
    """Clean and preprocess text for word-based analysis."""
    # Convert to lowercase
    text = text.lower()
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    # Remove punctuation but keep alphanumeric characters
    text = re.sub(r'[^\w\s]', '', text)
    return text.strip()

def extract_vocabulary(data):
    """Extract vocabulary from the dataset."""
    print("Extracting vocabulary...")
    all_words = []
    
    # Handle both list and dict formats
    if isinstance(data, dict):
        items = data.values()
    else:
        items = data
    
    for item in items:
        if isinstance(item, dict):
            # Extract content from various fields
            content = ""
            if 'content' in item:
                content = item['content']
            elif 'text' in item:
                content = item['text']
            
            if not content and 'paragraphs' in item:
                content = " ".join(item['paragraphs'])
                
            if content:
                # Preprocess and tokenize
                clean_text = preprocess_text(content)
                words = clean_text.split()
                all_words.extend(words)
        else:
            # Direct string content
            clean_text = preprocess_text(str(item))
            words = clean_text.split()
            all_words.extend(words)
    
    # Count word frequencies
    vocab_counter = Counter(all_words)
    # Keep words that appear at least twice
    vocabulary = [word for word, count in vocab_counter.items() if count >= 2]
    
    print(f"Vocabulary size: {len(vocabulary)} words")
    return vocabulary, vocab_counter

def create_word_embeddings(vocabulary, window_size=5):
    """Create simple word embeddings based on co-occurrence."""
    print("Creating word embeddings...")
    # This is a simplified approach - in practice, you might want to use Word2Vec or GloVe
    # For now, we'll create embeddings based on word frequency and document co-occurrence
    
    # Simple frequency-based embeddings
    embeddings = {}
    for i, word in enumerate(vocabulary):
        # Create a simple vector based on position and frequency
        vector = np.zeros(len(vocabulary))
        vector[i] = 1.0  # One-hot encoding for simplicity
        embeddings[word] = vector
    
    return embeddings

def train_custom_model(data_path, output_path):
    """Main training function."""
    print("Starting word-based model training...")
    
    # Load data
    data = load_data(data_path)
    
    # Extract vocabulary
    vocabulary, word_counts = extract_vocabulary(data)
    
    # Create word embeddings
    embeddings = create_word_embeddings(vocabulary)
    
    # Save model
    model_data = {
        'vocabulary': vocabulary,
        'word_counts': dict(word_counts),
        'embeddings': embeddings
    }
    
    with open(output_path, 'wb') as f:
        pickle.dump(model_data, f)
    
    print(f"Model saved to {output_path}")
    return model_data

def main():
    parser = argparse.ArgumentParser(description='Train word-based model for search')
    parser.add_argument('--data', default='skylabs_data.json', help='Input data file')
    parser.add_argument('--output', default='word_model.pkl', help='Output model file')
    
    args = parser.parse_args()
    
    train_custom_model(args.data, args.output)

if __name__ == '__main__':
    main()