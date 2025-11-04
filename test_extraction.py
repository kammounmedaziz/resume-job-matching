#!/usr/bin/env python3
import asyncio
from ai.cv_parser_agent import CVParserAgent
from ai.qwen_vision_agent import QwenVisionAgent
from ai.llm_client import LLMClient

async def test_extraction_only():
    print('Testing CV extraction only (no LLM parsing)...')

    qwen_agent = QwenVisionAgent()
    llm_client = LLMClient()
    parser = CVParserAgent(qwen_agent, llm_client)

    cv_path = 'uploads/cvs/1b31dd6a-d85_hbib.pdf'

    # Just test the extraction part
    if cv_path.lower().endswith('.pdf'):
        result = parser._extract_pdf_with_pymupdf(cv_path)
    else:
        result = qwen_agent.extract_cv_data(cv_path)

    print(f'Method: {result.get("method")}')
    print(f'Confidence: {result.get("confidence")}')
    text = result.get('text', '')
    print(f'Text length: {len(text)}')
    print('Text preview:')
    print(text[:300] + '...')

if __name__ == "__main__":
    asyncio.run(test_extraction_only())