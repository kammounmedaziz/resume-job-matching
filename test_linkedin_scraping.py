"""
Test LinkedIn scraping functionality
"""
import asyncio
from ai.web_scraper import WebScraper

def test_linkedin_scraping():
    """Test LinkedIn scraping to show how it works"""

    print("🧪 Testing LinkedIn Scraping Functionality")
    print("=" * 50)

    scraper = WebScraper()

    # Test LinkedIn URL
    linkedin_url = "https://www.linkedin.com/in/williamhgates"  # Bill Gates' LinkedIn

    print(f"🔗 Testing LinkedIn URL: {linkedin_url}")
    print()

    # Scrape LinkedIn
    result = scraper.scrape_linkedin(linkedin_url)

    print("📊 SCRAPING RESULTS:")
    print(f"Success: {result.success}")
    print(f"Title: {result.title}")
    print(f"Content Length: {len(result.content)} characters")
    print()

    if result.success:
        print("✅ LinkedIn scraping succeeded!")
        print("📝 What was extracted:")
        print(f"  - Page Title: {result.title}")
        print(f"  - Content Preview: {result.content[:200]}...")
        print()

        if result.scraped_data:
            print("🔍 Scraped Data:")
            for key, value in result.scraped_data.items():
                print(f"  - {key}: {value}")
    else:
        print("❌ LinkedIn scraping failed!")
        print(f"Error: {result.error_message}")

    print()
    print("💡 LinkedIn Scraping Limitations:")
    print("  • LinkedIn heavily restricts automated access")
    print("  • May require login/authentication")
    print("  • Content is often loaded dynamically via JavaScript")
    print("  • Anti-bot measures block most scraping attempts")
    print("  • Success depends on LinkedIn's current restrictions")

if __name__ == "__main__":
    test_linkedin_scraping()