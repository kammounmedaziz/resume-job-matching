"""
Test script for GitHub URL input in job matching
"""
import asyncio
import json
from ai.job_matcher_agent import JobMatcherAgent

async def test_github_url_input():
    """Test job matching with direct GitHub URL input"""

    print("🧪 Testing Job Matching with Direct GitHub URL Input")
    print("=" * 60)

    # Sample resume data (without GitHub URL in links)
    resume_data = {
        "personalInformation": {
            "fullName": "John Doe",
            "email": "john.doe@example.com",
            "links": []  # No links in CV
        },
        "skills": ["Python", "Django", "React", "SQL", "AWS"],
        "workExperience": [
            {
                "jobTitle": "Senior Software Engineer",
                "company": "Tech Corp",
                "startDate": "2020",
                "endDate": "Present"
            }
        ],
        "education": [
            {
                "degree": "Bachelor of Science in Computer Science",
                "institution": "State University"
            }
        ]
    }

    # Sample job
    job_title = "Full Stack Developer"
    job_description = "We need a full stack developer with Python and React experience"
    job_requirements = "Python, React, SQL, AWS experience required"

    # Test with direct GitHub URL
    github_url = "https://github.com/torvalds"  # Linus Torvalds' GitHub

    print(f"📋 Job Title: {job_title}")
    print(f"🔗 GitHub URL: {github_url}")
    print(f"📄 CV Links: {resume_data['personalInformation']['links']}")
    print()

    # Initialize matcher
    matcher = JobMatcherAgent(enable_web_scraping=True)

    # Run matching
    print("🎯 Running job matching with direct GitHub URL...")
    result = await matcher.match_cv_to_job(
        resume_data,
        job_title,
        job_description,
        job_requirements,
        github_url=github_url
    )

    print("✅ Matching complete!")
    print()

    # Display results
    print("📊 RESULTS:")
    print(f"Candidate: {result['candidate_name']}")
    print(f"Overall Score: {result['overall_score']:.1f}%")
    print(f"Web Score Boost: +{result.get('web_score_boost', 0):.1f}%")
    print()

    # Web scraping results
    web_results = result.get("web_scraping_results")
    if web_results:
        print("🌐 WEB SCRAPING RESULTS:")
        print(f"Total Links Processed: {web_results['total_links']}")
        print(f"Successful Scrapes: {web_results['successful_scrapes']}")
        print(f"Failed Scrapes: {web_results['failed_scrapes']}")
        print(f"Direct GitHub Provided: {web_results.get('direct_github_provided', False)}")
        print(f"Repositories Found: {web_results.get('repositories_count', 0)}")

        if web_results.get("additional_skills"):
            print(f"Additional Skills: {web_results['additional_skills']}")

        print()

    # Recommendations
    print("💡 RECOMMENDATIONS:")
    for rec in result['recommendations']:
        print(f"  {rec}")

    print("\n✅ Test complete!")

if __name__ == "__main__":
    asyncio.run(test_github_url_input())