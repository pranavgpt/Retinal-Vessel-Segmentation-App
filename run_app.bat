@echo off
echo Starting Streamlit app with PyTorch compatibility...
python -m streamlit run app/streamlit_app.py --server.fileWatcherType=none
pause
