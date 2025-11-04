#!/usr/bin/env python3
"""
Quick test of CV parsing API
"""
import requests
import json

def test_api():
    url = 'http://localhost:8000/api/cv/parse'
    file_path = 'uploads/cvs/b7a3b1e2-056_test_cv.pdf'

    print('🔍 Testing CV parsing endpoint...')
    try:
        with open(file_path, 'rb') as f:
            files = {'cv_file': ('test_cv.pdf', f, 'application/pdf')}
            response = requests.post(url, files=files, timeout=60)

        if response.status_code == 200:
            result = response.json()
            resume = result.get('resume_data', {})
            personal = resume.get('personalInformation', {})
            print('✅ API working!')
            print(f'Name: {personal.get("fullName", "N/A")}')
            print(f'Skills: {len(resume.get("skills", []))} found')
            print(f'Experience: {len(resume.get("workExperience", []))} positions')
            return True
        else:
            print(f'❌ API error: {response.status_code}')
            print(response.text)
            return False

    except Exception as e:
        print(f'❌ Error: {e}')
        return False

if __name__ == "__main__":
    test_api()