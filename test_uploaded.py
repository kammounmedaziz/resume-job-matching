#!/usr/bin/env python3
from ai.cv_parser_agent import CVParserAgent
from ai.qwen_vision_agent import QwenVisionAgent
from ai.llm_client import LLMClient
import asyncio

async def test_uploaded_file():
    print('Testing extraction on uploaded file...')
    
    qwen_agent = QwenVisionAgent()
    llm_client = LLMClient()
    parser = CVParserAgent(qwen_agent, llm_client)
    
    # Test on the file created by the API
    cv_path = 'uploads/cvs/b7a3b1e2-056_test_cv.pdf'
    
    from pathlib import Path
    if not Path(cv_path).exists():
        print(f'File does not exist: {cv_path}')
        return
    
    print(f'File exists: {cv_path}, size: {Path(cv_path).stat().st_size} bytes')
    
    # Test extraction
    result = parser._extract_pdf_with_pymupdf(cv_path)
    method = result.get('method')
    confidence = result.get('confidence')
    text = result.get('text', '')
    print(f'Method: {method}')
    print(f'Confidence: {confidence}')
    print(f'Text length: {len(text)}')
    if text:
        print('First 200 chars:')
        print(repr(text[:200]))

if __name__ == "__main__":
    asyncio.run(test_uploaded_file())