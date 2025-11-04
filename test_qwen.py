#!/usr/bin/env python3
from ai.qwen_vision_agent import QwenVisionAgent

agent = QwenVisionAgent()
print(f'Connected: {agent.is_connected}')

# Test with the PDF
result = agent.extract_cv_data('uploads/cvs/1b31dd6a-d85_hbib.pdf')
print(f'Method: {result.get("method")}')
print(f'Confidence: {result.get("confidence")}')
text = result.get('text', '')
print(f'Text length: {len(text)}')
print('Text preview:')
print(text[:200] + '...')