@echo off
echo Running Enhanced Skylabs Chatbot with Complete Knowledge Base
echo =================================================================

echo Training word model with updated data...
python train_word_model.py --data skylabs_all_subsites_combined.json --output word_model.pkl

echo.
echo Generating embeddings with complete dataset...
python update_all_knowledge.py

echo.
echo Starting the enhanced chatbot...
echo Note: The chatbot will be available at http://localhost:8501
echo.

python -m streamlit run simple_chatbot.py

echo.
echo Chatbot session ended.
pause