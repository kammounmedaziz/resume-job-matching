"""Simple web scraping test"""
import requests
from bs4 import BeautifulSoup

url = 'https://github.com/torvalds'
print('Testing GitHub scraping...')
try:
    response = requests.get(url, timeout=10, headers={
        'User-Agent': 'Mozilla/5.0'
    })
    if response.status_code == 200:
        soup = BeautifulSoup(response.content, 'html.parser')
        print('✅ Successfully scraped GitHub page')
        title = soup.find('title')
        print(f'Page title: {title.get_text() if title else "N/A"}')
        print('\nWeb scraping is working!')
    else:
        print(f'❌ HTTP {response.status_code}')
except Exception as e:
    print(f'❌ Error: {e}')
