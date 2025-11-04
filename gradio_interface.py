#!/usr/bin/env python3
"""
Simple Gradio Interface for AI CV Matcher
Upload Resume PDF + Job Description → Get AI Analysis
"""
import gradio as gr
import requests
import json
import os
from datetime import datetime

# API Configuration
API_BASE_URL = "http://localhost:8000"


# ============================================================================
# MAIN ANALYSIS FUNCTION
# ============================================================================

def analyze_resume(cv_file, job_title, job_description, job_requirements, candidate_name, candidate_email):
    """Complete flow: Upload CV + Job Description → Get AI Analysis"""
    try:
        # Validate inputs
        if not cv_file:
            return "❌ Error: Please upload a resume PDF!", None, None
        
        if not job_title or not job_description or not job_requirements:
            return "❌ Error: Please fill in all job details!", None, None
        
        if not candidate_name or not candidate_email:
            return "❌ Error: Please provide candidate name and email!", None, None
        
        # Step 1: Create the job
        print("📋 Creating job posting...")
        job_payload = {
            "title": job_title,
            "description": job_description,
            "requirements": job_requirements,
            "auto_accept_threshold": 70
        }
        
        job_response = requests.post(
            f"{API_BASE_URL}/api/jobs",
            json=job_payload,
            timeout=10
        )
        
        if job_response.status_code != 200:
            return f"❌ Error creating job: {job_response.text}", None, None
        
        job_data = job_response.json()
        job_id = job_data.get("job_id")
        
        # Step 2: Submit the CV application
        print(f"📤 Submitting CV application for job {job_id}...")
        
        form_data = {
            "candidate_name": candidate_name,
            "candidate_email": candidate_email,
            "cv_type": "pdf" if cv_file.name.endswith('.pdf') else "image"
        }
        
        files = {
            "cv_file": (os.path.basename(cv_file.name), open(cv_file.name, "rb"), "application/pdf")
        }
        
        app_response = requests.post(
            f"{API_BASE_URL}/api/jobs/{job_id}/apply",
            data=form_data,
            files=files,
            timeout=180  # 3 minutes for AI processing
        )
        
        # Close file
        files["cv_file"][1].close()
        
        if app_response.status_code != 200:
            return f"❌ Error submitting application: {app_response.text}", None, None
        
        result_data = app_response.json()
        score = result_data.get("score", 0)
        status = result_data.get("status", "N/A")
        analysis = result_data.get("analysis", {})
        
        # Step 3: Format the complete analysis
        cv_data = analysis.get("cv_data", {})
        matched_skills = analysis.get("matched_skills", [])
        skills_gap = analysis.get("skills_gap", [])
        detailed_analysis = analysis.get("detailed_analysis", "N/A")
        recommendation = analysis.get("recommendation", "N/A")
        
        # Build the result display
        result_md = f"""
# ✅ CV ANALYSIS COMPLETE!

---

## 📊 MATCHING SCORE: {score}/100

### Status: **{status}**

---

## 👤 Candidate Information

- **Name:** {candidate_name}
- **Email:** {candidate_email}
- **Extracted Name:** {cv_data.get('name', 'N/A')}
- **Extracted Email:** {cv_data.get('email', 'N/A')}
- **Phone:** {cv_data.get('phone', 'N/A')}

---

## 🎯 Job Position

- **Title:** {job_title}
- **Job ID:** {job_id}

---

## 🤖 AI VISION EXTRACTION (Qwen2.5-VL)

### Skills Extracted from CV:
{', '.join(cv_data.get('skills', [])) if cv_data.get('skills') else 'No skills extracted'}

### Experience:
{cv_data.get('experience', 'N/A')}

### Education:
{cv_data.get('education', 'N/A')}

---

## ✅ SKILLS MATCHING ANALYSIS

### ✓ Matched Skills ({len(matched_skills)}):
{', '.join(matched_skills) if matched_skills else 'None'}

### ✗ Missing Skills ({len(skills_gap)}):
{', '.join(skills_gap) if skills_gap else 'None'}

---

## 🧠 LLM DETAILED ANALYSIS

{detailed_analysis}

---

## 💡 RECOMMENDATION

{recommendation}

---

## 📈 SUMMARY

- **Overall Score:** {score}/100
- **Skills Match:** {len(matched_skills)} / {len(matched_skills) + len(skills_gap)} required skills
- **Decision:** {'✅ ACCEPTED - Candidate meets threshold' if score >= 70 else '❌ NEEDS REVIEW - Below acceptance threshold'}

---

*Analysis completed at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
        """
        
        # Return formatted result, full JSON, and score
        full_json = json.dumps(result_data, indent=2)
        score_display = f"Score: {score}/100"
        
        return result_md, full_json, score_display
        
    except Exception as e:
        error_msg = f"""
❌ **ERROR OCCURRED**

{str(e)}

**Troubleshooting:**
1. Make sure API is running: `python run.py`
2. Check that port 8000 is available
3. Verify the CV file is a valid PDF
4. Ensure all fields are filled
        """
        return error_msg, None, "Error"


# ============================================================================
# CREATE GRADIO INTERFACE
# ============================================================================

# Create the interface
with gr.Blocks(
    title="AI CV Matcher - Simple Testing",
    theme=gr.themes.Soft()
) as app:
    
    gr.Markdown("""
    # 🤖 AI CV MATCHER - Complete Analysis
    ### Upload Resume + Job Description → Get Instant AI Analysis
    
    **Powered by:** Qwen2.5-VL Vision AI + LLM Scoring
    """)
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 📄 Upload Resume")
            
            cv_file_input = gr.File(
                label="Upload CV (PDF or Image)",
                file_types=[".pdf", ".jpg", ".png", ".jpeg"],
                type="filepath"
            )
            
            gr.Markdown("### 👤 Candidate Info")
            
            candidate_name_input = gr.Textbox(
                label="Candidate Name",
                placeholder="e.g., John Smith",
                value="John Smith"
            )
            
            candidate_email_input = gr.Textbox(
                label="Email",
                placeholder="e.g., john@example.com",
                value="john.smith@example.com"
            )
            
            gr.Markdown("### 💼 Job Details")
            
            job_title_input = gr.Textbox(
                label="Job Title",
                placeholder="e.g., Senior Python Developer",
                value="Senior Python Developer"
            )
            
            job_description_input = gr.Textbox(
                label="Job Description",
                placeholder="Describe the role and responsibilities...",
                lines=6,
                value="We are looking for an experienced Python developer to build scalable web applications using FastAPI and modern cloud technologies."
            )
            
            job_requirements_input = gr.Textbox(
                label="Required Skills",
                placeholder="List required skills and experience...",
                lines=4,
                value="Python, FastAPI, Docker, PostgreSQL, AWS, Git, REST APIs, 5+ years experience"
            )
            
            analyze_btn = gr.Button(
                "🚀 ANALYZE CV",
                variant="primary",
                size="lg"
            )
        
        with gr.Column(scale=2):
            gr.Markdown("### 📊 Analysis Results")
            
            score_output = gr.Textbox(
                label="Match Score",
                interactive=False,
                show_label=True
            )
            
            result_output = gr.Markdown(
                value="👈 Fill in the details and click 'ANALYZE CV' to start",
                label="Detailed Analysis"
            )
    
    with gr.Accordion("� View Full JSON Response", open=False):
        json_output = gr.JSON(label="Complete API Response")
    
    # Connect the button
    analyze_btn.click(
        fn=analyze_resume,
        inputs=[
            cv_file_input,
            job_title_input,
            job_description_input,
            job_requirements_input,
            candidate_name_input,
            candidate_email_input
        ],
        outputs=[result_output, json_output, score_output]
    )
    
    gr.Markdown("""
    ---
    ## 🔍 What This Tests
    
    ✅ **Qwen Vision AI** - Extracts text from CV (PDF/Image)  
    ✅ **LLM Analysis** - Intelligent scoring and matching  
    ✅ **Skills Matching** - Compares CV skills vs job requirements  
    ✅ **Smart Recommendations** - AI-powered hiring suggestions  
    ✅ **JSON Storage** - Data saved in `storage/` folder  
    
    ## � API Server
    
    Make sure to run: `python run.py` (API must be running on port 8000)
    
    **API Documentation:** http://localhost:8000/docs
    """)


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("""
╔══════════════════════════════════════════════════════════════════════════╗
║                                                                          ║
║              🤖 AI CV MATCHER - GRADIO INTERFACE                         ║
║                   Simple Testing Interface                               ║
║                                                                          ║
╚══════════════════════════════════════════════════════════════════════════╝

🎯 Simple Workflow:
   1. Upload Resume PDF
   2. Enter Job Description
   3. Click Analyze
   4. See Complete AI Analysis!

🚀 Starting Gradio interface on http://localhost:7860

⚡ Make sure API is running: python run.py

🌐 Opening in your browser...
    """)
    
    app.launch(
        server_name="127.0.0.1",
        server_port=7861,
        share=False,
        show_error=True
    )
