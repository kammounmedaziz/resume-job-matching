# 🧪 COMPLETE TESTING GUIDE - AI CV MATCHER

## 📋 What You Need to Run

### Two Commands in Two Separate Terminals:

**Terminal 1 - API Backend:**
```bash
python run.py
```

**Terminal 2 - Gradio Interface:**
```bash
python test_interface.py
```

---

## 🚀 STEP-BY-STEP INSTRUCTIONS

### Step 1: Start the API Backend

1. Open **PowerShell** or **CMD**
2. Navigate to project folder:
   ```bash
   cd C:\Users\pc\Desktop\cv_matcher
   ```
3. Run the API:
   ```bash
   python run.py
   ```
4. You should see:
   ```
   INFO:     Uvicorn running on http://0.0.0.0:8000
   INFO:     Application startup complete.
   ```
5. **✅ KEEP THIS TERMINAL OPEN!**

---

### Step 2: Start the Gradio Interface

1. Open a **NEW** terminal (PowerShell or CMD)
2. Navigate to project folder:
   ```bash
   cd C:\Users\pc\Desktop\cv_matcher
   ```
3. Run Gradio:
   ```bash
   python test_interface.py
   ```
4. You should see:
   ```
   Running on local URL:  http://127.0.0.1:7860
   To create a public link, set `share=True`
   ```
5. **Browser will open automatically at http://localhost:7860**

---

### Step 3: Use the Gradio Interface

#### 📝 Tab 1: Create a Job Posting

1. **Job Title:** Enter job title (e.g., "Senior Python Developer")
2. **Job Description:** Describe the role
3. **Requirements:** List required skills (e.g., "Python, FastAPI, Docker, AWS, 5+ years")
4. **Threshold:** Set to 70% (candidates scoring above this are auto-accepted)
5. Click **"✅ Create Job"**
6. **IMPORTANT:** Copy the **Job ID** that appears (e.g., "job_123456")

#### 📤 Tab 2: Submit a CV Application

1. **Job ID:** Paste the Job ID from Tab 1
2. **Candidate Name:** Enter name (e.g., "John Smith")
3. **Email:** Enter email (e.g., "john@example.com")
4. **Phone:** (Optional) Enter phone number
5. **Upload CV:** Click and upload a PDF or image file of a resume
6. **Upload Video:** (Optional) Upload a video CV to test video analysis
7. **LinkedIn/GitHub/Portfolio:** (Optional) Add URLs to test web scraping
8. Click **"🚀 Submit & Analyze"**
9. **Wait 10-30 seconds** for AI processing
10. See the complete analysis with:
    - ✅ Match score (0-100)
    - ✅ CV data extracted by Qwen Vision
    - ✅ Skills matching
    - ✅ LLM analysis
    - ✅ Web scraping results
    - ✅ Video analysis (if uploaded)

#### 📊 Tab 3: View All Applications

- Click **"🔄 Refresh Applications"** to see all submitted applications
- View scores, statuses, and candidate details

#### 📈 Tab 4: System Statistics

- Click **"🔄 Refresh Statistics"** to see:
  - Total jobs, candidates, applications
  - Average score
  - Top 10 candidates

---

## ✨ What Each Feature Tests

| Feature | What It Does | How to Test |
|---------|--------------|-------------|
| **Qwen Vision AI** | Extracts text from CV images/PDFs | Upload any CV (PDF/image) in Tab 2 |
| **LLM Analysis** | Scores candidates intelligently | Submit application and check score |
| **Video Analysis** | Transcribes + analyzes video | Upload MP4 video in Tab 2 |
| **Web Scraping** | Scrapes LinkedIn, GitHub, Portfolio | Add URLs in Tab 2 |
| **JSON Storage** | Saves data to files | Check `storage/` folder after submission |
| **FastAPI Backend** | RESTful API | Visit http://localhost:8000/docs |

---

## 🎯 Quick Test Workflow

```
1. Terminal 1: python run.py          → API starts on port 8000
2. Terminal 2: python test_interface.py → Gradio opens on port 7860
3. Browser: http://localhost:7860      → Interface loads
4. Tab 1: Create job → Get Job ID
5. Tab 2: Upload CV → Submit → Wait 10-30s → See results! 🎉
```

---

## 🔧 Troubleshooting

### ❌ "Port already in use"
**Solution:** Close any Python processes and restart
```bash
# Windows: Check what's using the port
netstat -ano | findstr ":7860"
netstat -ano | findstr ":8000"

# Kill the process (replace PID with actual number)
taskkill /F /PID <PID>
```

### ❌ "API not running"
**Solution:** Make sure Terminal 1 (API backend) is running first

### ❌ "Slow processing"
**Normal!** AI analysis takes 10-30 seconds per CV (up to 2 minutes with video)

### ❌ Can't see Gradio interface
1. Check Terminal 2 for the URL (should be http://127.0.0.1:7860)
2. Manually open browser and go to http://localhost:7860

---

## 📁 Where is My Data Stored?

All data is in JSON files (no database):

```
storage/
├── jobs.json          → All job postings
├── candidates.json    → All candidate profiles
├── applications.json  → All applications with scores
└── assessments.json   → Assessment records
```

---

## 🎬 Sample Test Data

Use these if you need quick test values:

**Job Posting:**
```
Title: Senior Python Developer
Description: Build scalable web applications with FastAPI
Requirements: Python, FastAPI, Docker, PostgreSQL, AWS, Git, 5+ years
Threshold: 70%
```

**Candidate:**
```
Name: John Smith
Email: john.smith@example.com
Phone: +1-555-0123
CV: Upload any resume PDF
LinkedIn: https://linkedin.com/in/johnsmith
GitHub: https://github.com/johnsmith
```

---

## 📡 API Endpoints (for advanced testing)

Visit **http://localhost:8000/docs** for interactive API documentation

Main endpoints:
- `POST /api/jobs` - Create job
- `POST /api/jobs/{id}/apply` - Submit application
- `GET /api/applications` - List applications
- `GET /api/stats` - Get statistics

---

## 💡 Tips

✅ **Start API first**, then Gradio  
✅ **Keep both terminals open** while testing  
✅ **Wait for processing** - AI takes time!  
✅ **Use the browser** that auto-opens (usually at http://localhost:7860)  
✅ **Check JSON files** in `storage/` folder to see saved data  

---

## 🎉 Success Checklist

- [ ] API running (Terminal 1 shows "Uvicorn running on http://0.0.0.0:8000")
- [ ] Gradio running (Terminal 2 shows "Running on local URL")
- [ ] Browser opened at http://localhost:7860
- [ ] Created a job in Tab 1
- [ ] Got Job ID
- [ ] Uploaded CV in Tab 2
- [ ] Saw analysis results with score
- [ ] Checked applications in Tab 3
- [ ] Viewed statistics in Tab 4

**All checked?** 🎊 Congratulations! All features are working!
