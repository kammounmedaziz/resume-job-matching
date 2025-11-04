# AI-Powered CV Matcher

Clean, AI-focused CV matching platform using Qwen Vision and LLM analysis.

## 🏗️ Structure

```
cv_matcher/
├── ai/                          # Core AI agents
│   ├── qwen_vision_agent.py     # CV text extraction (Qwen2.5-VL)
│   ├── cv_analyzer.py           # CV analysis & scoring
│   └── video_analyzer.py        # Video CV analysis
├── api/                         # FastAPI backend
│   └── main.py                  # REST API endpoints
├── storage/                     # JSON data storage
│   ├── candidates/              # Candidate records
│   ├── jobs/                    # Job postings
│   ├── applications/            # Application history
│   └── assessments/             # Assessment results
└── uploads/                     # File uploads
    ├── cvs/                     # CV files
    └── videos/                  # Video CV files
```

## 🚀 Quick Start

### 1. Prerequisites
- Python 3.11+
- LM Studio running on localhost:1234 with Qwen2.5-VL-7B-Instruct model
- Tesseract OCR (optional, for fallback)

### 2. Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Run the API server
python api/main.py
```

### 3. Access the API
- API Docs: http://localhost:8000/docs
- API Base: http://localhost:8000

## 🤖 AI Features

### CV Analysis
- **Qwen Vision**: Extracts text from CV images/PDFs
- **LLM Analysis**: Analyzes skills, experience, qualifications
- **Smart Scoring**: Matches candidates to job requirements

### Video CV (Optional)
- Video transcription using Whisper
- Multi-modal analysis

## 📊 Data Storage

All data stored in simple JSON files in `storage/`:
- No database required
- Human-readable format
- Easy backup and transfer
- Portable across systems

## 🔧 Configuration

The system auto-detects LM Studio:
- **LM Studio URL**: http://localhost:1234
- **Model**: Qwen2.5-VL-7B-Instruct (recommended)
- **Fallback**: Basic OCR if LLM unavailable

## 📝 API Endpoints

### Jobs
- `POST /api/jobs` - Create job posting
- `GET /api/jobs` - List all jobs

### Applications
- `POST /api/applications` - Submit CV application
- `GET /api/applications` - List all applications
- `GET /api/applications/{job_id}` - Get applications for specific job

### Candidates
- `GET /api/candidates` - List all candidates

### Assessments
- `GET /api/assessments` - List all assessments
- `GET /api/assessments/{candidate_id}` - Get candidate's assessments

### Stats
- `GET /api/stats` - Get system statistics

## 🎯 Usage Example

```python
import requests

# 1. Create a job posting
job = {
    "title": "Senior Python Developer",
    "department": "Engineering",
    "requirements": "5+ years Python, FastAPI, AI/ML experience"
}
response = requests.post("http://localhost:8000/api/jobs", json=job)
job_id = response.json()["job_id"]

# 2. Submit a CV
files = {"cv": open("candidate_cv.pdf", "rb")}
data = {
    "job_id": job_id,
    "candidate_name": "John Doe",
    "candidate_email": "john@example.com"
}
response = requests.post("http://localhost:8000/api/applications", files=files, data=data)

# 3. Get analysis results
print(response.json())
```

## 🧹 Clean Architecture

- **No Database**: JSON file storage only
- **No Email**: Removed SMTP dependencies
- **No Frontend**: API-only backend
- **AI-First**: Focus on CV analysis and matching
- **Minimal Dependencies**: Only essential packages

## 📦 Version

**v4.0** - Clean AI-Only Edition
- Removed: Database, email, HTML frontend
- Added: JSON storage, streamlined AI pipeline
- Focus: Pure AI CV analysis

## 🛠️ Development

```bash
# Run in development mode with auto-reload
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

## 📄 License

MIT License - Feel free to use and modify
