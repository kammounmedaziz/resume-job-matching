
import uvicorn
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

if __name__ == "__main__":
    print("""
╔══════════════════════════════════════════════════════════════╗
║           AI-POWERED CV MATCHER v4.0                         ║
║           Clean AI-Only Edition                              ║
╚══════════════════════════════════════════════════════════════╝

🤖 AI Features:
   ✓ Qwen Vision CV Extraction
   ✓ LLM-Powered Analysis & Scoring
   ✓ Video CV Analysis (optional)

📊 Storage: JSON files in storage/ folder

🚀 Starting FastAPI server...
   API Docs: http://localhost:8000/docs
   API Base: http://localhost:8000

Press Ctrl+C to stop
═══════════════════════════════════════════════════════════════
    """)
    
    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
