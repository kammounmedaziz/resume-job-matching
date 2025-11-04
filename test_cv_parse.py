#!/usr/bin/env python3
"""
Test CV Parsing API Endpoint
"""
import requests
import json

def test_cv_parsing():
    # Test the CV parsing endpoint
    url = 'http://localhost:8000/api/cv/parse'
    file_path = 'uploads/cvs/1b31dd6a-d85_hbib.pdf'

    print('Testing CV parsing endpoint...')
    print(f'URL: {url}')
    print(f'File: {file_path}')

    try:
        with open(file_path, 'rb') as f:
            files = {'cv_file': ('test_cv.pdf', f, 'application/pdf')}
            response = requests.post(url, files=files, timeout=60)

        print(f'Status Code: {response.status_code}')

        if response.status_code == 200:
            result = response.json()
            print('✅ Success!')
            cv_id = result.get('cv_id')
            print(f'CV ID: {cv_id}')
            metadata = result.get('extraction_metadata', {})
            print(f'Extraction Method: {metadata.get("extractionMethod")}')
            print(f'Confidence: {metadata.get("confidence", 0):.2%}')
            print(f'Text Length: {metadata.get("rawTextLength", 0)} chars')

            # Show some resume data
            resume = result.get('resume_data', {})
            personal = resume.get('personalInformation', {})
            print(f'Name: {personal.get("fullName", "N/A")}')
            print(f'Email: {personal.get("email", "N/A")}')
            skills = resume.get('skills', [])
            print(f'Skills: {len(skills)} found')
            if skills:
                print(f'  - {", ".join(skills[:5])}')
        else:
            print('❌ Error:')
            print(response.text)

    except Exception as e:
        print(f'❌ Exception: {e}')

if __name__ == "__main__":
    test_cv_parsing()