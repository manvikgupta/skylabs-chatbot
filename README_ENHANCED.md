# Enhanced NLP and Semantic Search System

This enhanced version focuses on catching words rather than phrases, as requested. The improvements include:

## Key Enhancements

1. **Word-Based Chunking**: Modified `run_embedding.py` to create chunks based on individual words rather than sentences, enabling better word-level matching.

2. **Adjusted Hybrid Search Weights**: Changed the balance in `simple_chatbot.py` from 40% BM25 + 60% semantic to 70% BM25 + 30% semantic, prioritizing exact word matching.

3. **Improved Text Preprocessing**: Added better normalization and cleaning for word matching in `simple_chatbot.py`.

4. **Custom Word Model Training**: Created `train_word_model.py` to train a model specifically focused on word-level matching.

## How to Use

1. **Train the Custom Word Model**:
   ```
   python train_word_model.py --data skylabs_data.json --output word_model.pkl
   ```
   Or simply run:
   ```
   train_model.bat
   ```

2. **Regenerate Embeddings** (recommended after training):
   ```
   python run_embedding.py
   ```

3. **Run the Enhanced Chatbot**:
   ```
   streamlit run simple_chatbot.py
   ```

## Benefits

- Better matching of individual keywords and terms
- More precise retrieval for specific technical terms
- Reduced reliance on semantic similarity which can sometimes match unrelated phrases
- Improved performance for exact term searches

The system now prioritizes catching words over catching phrases, making it more suitable for technical documentation search where specific terms are important.