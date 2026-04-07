# PowerShell script to run Streamlit with PyTorch compatibility
Write-Host "Starting Streamlit app with PyTorch compatibility..." -ForegroundColor Green

# Set environment variable to disable file watcher
$env:STREAMLIT_SERVER_FILE_WATCHER_TYPE = "none"

# Run the app
python -m streamlit run app/streamlit_app.py

# Keep window open
Read-Host "Press Enter to exit"
