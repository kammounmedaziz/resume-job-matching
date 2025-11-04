"""Test job matcher with web scraping"""
import asyncio
import json
from ai.job_matcher_agent import JobMatcherAgent
from ai.llm_client import LLMClient

# Sample resume with GitHub link
resume_data = {
    'personalInformation': {
        'fullName': 'Test Developer',
        'email': 'test@example.com',
        'links': ['https://github.com/torvalds']  # Linus Torvalds GitHub as example
    },
    'skills': ['Python', 'C', 'Linux', 'Git'],
    'workExperience': [
        {'jobTitle': 'Senior Developer', 'company': 'Tech Corp', 'startDate': '2018', 'endDate': 'Present'}
    ],
    'education': [
        {'degree': 'Bachelor of Science in Computer Science'}
    ]
}

# Job details
job_title = 'Senior Software Engineer'
job_description = 'We need a senior developer with 5+ years experience in systems programming and Linux'
job_requirements = 'Bachelor degree required. Skills: C, Linux, Git, Python'

async def test():
    # Initialize matcher with web scraping enabled
    llm_client = LLMClient()
    matcher = JobMatcherAgent(llm_client, enable_web_scraping=True)

    print('Testing job matcher with web scraping...')
    print('=' * 70)

    result = await matcher.match_cv_to_job(resume_data, job_title, job_description, job_requirements)

    print(f'Candidate: {result["candidate_name"]}')
    print(f'Overall Score: {result["overall_score"]:.1f}%')
    print(f'Web Score Boost: +{result["web_score_boost"]:.1f}%')

    web_results = result.get('web_scraping_results')
    if web_results:
        print(f'\nWeb Scraping Results:')
        print(f'  Successful scrapes: {web_results["successful_scrapes"]}')
        print(f'  Failed scrapes: {web_results["failed_scrapes"]}')
        print(f'  Repositories: {web_results.get("repositories_count", 0)}')
        print(f'  Additional skills: {web_results.get("additional_skills", [])}')
        
        for profile in web_results.get('profiles', []):
            print(f'\n  {profile["platform"]} scraped successfully')

    print('\nRecommendations:')
    for rec in result['recommendations']:
        print(f'  {rec}')

    print('\nTest complete!')

if __name__ == "__main__":
    asyncio.run(test())
