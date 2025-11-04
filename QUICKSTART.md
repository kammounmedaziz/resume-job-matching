# Quick Start Guide - AI CV Matcher

## ⚡ 3-Step Setup

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Start LM Studio
- Open LM Studio
- Load model: **Qwen2.5-VL-7B-Instruct**
- Start server on port **1234**

### Step 3: Run the Application
```bash
python run.py
```

🎉 **Done!** API running at: http://localhost:8000/docs

---

## 📋 Project Structure

```
cv_matcher/
├── ai/                    # AI Agents
│   ├── qwen_vision_agent.py   # CV text extraction
│   ├── cv_analyzer.py         # CV analysis & scoring  
│   └── video_analyzer.py      # Video CV analysis
│
├── api/                   # Backend API
│   └── main.py               # FastAPI endpoints
│
├── storage/               # JSON Storage
│   ├── candidates/           # Candidate records
│   ├── jobs/                 # Job postings
│   ├── applications/         # Applications
│   └── assessments/          # Assessments
│
├── uploads/               # File Uploads
│   ├── cvs/                  # CV files
│   └── videos/               # Video files
│
├── run.py                 # Launcher script
├── requirements.txt       # Dependencies
└── README.md             # Full documentation
```

---

## 🧪 Test the API

### 1. Create a Job
```bash
curl -X POST "http://localhost:8000/api/jobs" \
  -H "Content-Type: application/json" \
  -d '{
    "title": "Python Developer",
    "department": "Engineering",
    "requirements": "Python, FastAPI, AI experience"
  }'
```

### 2. Submit a CV
```bash
curl -X POST "http://localhost:8000/api/applications" \
  -F "cv=@path/to/resume.pdf" \
  -F "job_id=1" \
  -F "candidate_name=John Doe" \
  -F "candidate_email=john@example.com"
```

### 3. View Results
Open http://localhost:8000/docs and explore all endpoints

---

## 🔧 Configuration

### LM Studio Connection
- **URL**: http://localhost:1234
- **Model**: Qwen2.5-VL-7B-Instruct
- **Auto-detected**: System checks on startup

### Storage Location
All data stored in `storage/` folder as JSON files:
- Portable and human-readable
- No database needed
- Easy backup: just copy the folder

---

## 🎯 Key Features

✅ **AI-Powered CV Extraction** - Qwen Vision extracts text from images/PDFs
✅ **Smart Matching** - LLM analyzes and scores candidates  
✅ **Video CV Support** - Optional transcription and analysis
✅ **JSON Storage** - Simple, portable data files
✅ **REST API** - Full CRUD operations
✅ **Auto-Documentation** - Swagger UI at /docs

---

## 🐛 Troubleshooting

### "No LLM provider configured"
- Start LM Studio
- Load Qwen2.5-VL-7B-Instruct model
- Verify server running on port 1234

### "Whisper not available"
- Video CV analysis will have limited features
- Install Whisper: `pip install openai-whisper`
- Optional - CV analysis still works fine

### API not starting
- Check if port 8000 is free
- Try: `python -m uvicorn api.main:app --port 8001`

---

## 📞 Need Help?

See full documentation in `README.md`
