#!/usr/bin/env python3
"""
Test what the API does exactly
"""
import asyncio
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from ai.qwen_vision_agent import QwenVisionAgent
from ai.llm_client import LLMClient
from ai.cv_parser_agent import CVParserAgent

async def test_api_flow():
    print("Testing API flow...")
    
    # Initialize like the API does
    qwen_agent = QwenVisionAgent(lm_studio_host="http://localhost:1234")
    llm_client = LLMClient()
    cv_parser = CVParserAgent(qwen_agent, llm_client)
    
    # Use the same file the API would use
    cv_path = "uploads/cvs/1b31dd6a-d85_hbib.pdf"
    
    print(f"Testing with: {cv_path}")
    print(f"File exists: {Path(cv_path).exists()}")
    
    try:
        # Call the same method the API calls
        resume_data = await cv_parser.extract_and_parse_cv(cv_path)
        
        print("✅ Success!")
        print(f"Name: {resume_data['personalInformation'].get('fullName', 'N/A')}")
        print(f"Skills: {len(resume_data.get('skills', []))}")
        metadata = resume_data.get('extractionMetadata', {})
        print(f"Method: {metadata.get('extractionMethod')}")
        print(f"Confidence: {metadata.get('confidence', 0):.2%}")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(test_api_flow())