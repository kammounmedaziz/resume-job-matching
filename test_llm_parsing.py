#!/usr/bin/env python3
"""
Test LLM parsing directly
"""
import asyncio
import json
from ai.llm_client import LLMClient

async def test_llm_parsing():
    client = LLMClient()

    # Small test text from the CV
    test_text = '''Mohamed Habib Allah Bibani
Software Engineer | Technical Project Lead
bibani.medhabiballah@gmail.com

+216 58 906 040

Tunis, Tunisia

PROFILE
Experienced Software Engineer, Tech Lead, and Project Manager with a strong track record in delivering over
10 full-stack web, mobile, and AI-powered applications. Skilled in managing cross-functional teams,
mentoring junior developers and project managers, and driving high-impact projects from concept to
deployment.'''

    prompt = f'''Extract this resume into JSON format. Return ONLY valid JSON:

{{
  "personalInformation": {{
    "fullName": "string",
    "email": "string",
    "links": [],
    "summary": "string"
  }},
  "skills": ["array of skills"]
}}

Resume text:
{test_text}

Return ONLY the JSON:'''

    print('Testing LLM parsing...')
    try:
        response = await client.generate(prompt, max_tokens=1000)
        print('LLM Response:')
        print(repr(response))
        print()

        # Try to parse it
        cleaned = response.strip()
        if cleaned.startswith('```json'):
            cleaned = cleaned.replace('```json', '').replace('```', '').strip()
        elif cleaned.startswith('```'):
            cleaned = cleaned.replace('```', '').strip()

        result = json.loads(cleaned)
        print('✅ Valid JSON parsed!')
        print(f'Name: {result.get("personalInformation", {}).get("fullName")}')
        print(f'Email: {result.get("personalInformation", {}).get("email")}')
    except Exception as e:
        print(f'❌ Error: {e}')

if __name__ == "__main__":
    asyncio.run(test_llm_parsing())