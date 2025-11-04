#!/usr/bin/env python3
"""
Complete CV Matching Platform Backend
FINAL VERSION with Gradio Assessment Integration
- Dynamic question generation by Qwen per job
- Automated answer evaluation by Qwen
- Smart scoring: 60% CV + 40% Assessment
"""
from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import os
import json
import uuid
import shutil
from datetime import datetime
from pathlib import Path
import logging
import sys

# Add parent directory to path to import ai modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import Qwen Vision Agent and CV Parser
from ai.qwen_vision_agent import QwenVisionAgent, EnhancedOCRProcessor
from ai.cv_parser_agent import CVParserAgent

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================================================
# JSON STORAGE CONFIGURATION
# ============================================================================

# Get base directory (parent of api/)
BASE_DIR = Path(__file__).parent.parent

# Create storage directories
STORAGE_DIR = BASE_DIR / "storage"
STORAGE_DIR.mkdir(exist_ok=True)
(STORAGE_DIR / "candidates").mkdir(exist_ok=True)
(STORAGE_DIR / "jobs").mkdir(exist_ok=True)
(STORAGE_DIR / "applications").mkdir(exist_ok=True)
(STORAGE_DIR / "assessments").mkdir(exist_ok=True)

CANDIDATES_FILE = STORAGE_DIR / "candidates" / "candidates.json"
JOBS_FILE = STORAGE_DIR / "jobs" / "jobs.json"
APPLICATIONS_FILE = STORAGE_DIR / "applications" / "applications.json"
ASSESSMENTS_FILE = STORAGE_DIR / "assessments" / "assessments.json"

# Initialize JSON files if they don't exist
for json_file in [CANDIDATES_FILE, JOBS_FILE, APPLICATIONS_FILE, ASSESSMENTS_FILE]:
    if not json_file.exists():
        json_file.write_text("[]")
        logger.info(f"✓ Created storage file: {json_file}")


def load_json(file_path: Path) -> List[Dict]:
    """Load data from JSON file"""
    try:
        return json.loads(file_path.read_text())
    except:
        return []


def save_json(file_path: Path, data: List[Dict]):
    """Save data to JSON file"""
    file_path.write_text(json.dumps(data, indent=2, default=str))


def get_next_id(file_path: Path) -> int:
    """Get next available ID"""
    data = load_json(file_path)
    if not data:
        return 1
    return max(item.get("id", 0) for item in data) + 1

# Create necessary directories
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)
(UPLOAD_DIR / "cvs").mkdir(exist_ok=True)
(UPLOAD_DIR / "videos").mkdir(exist_ok=True)


# ============================================================================
# LLM CLIENT
# ============================================================================

class LLMClient:
    """LLM Client for connecting to LM Studio with Qwen"""

    def __init__(self):
        import requests
        self.lm_studio_url = "http://localhost:1234/v1/chat/completions"
        self.provider = None

        # Check LM Studio connection
        try:
            response = requests.get("http://localhost:1234/v1/models", timeout=2)
            if response.status_code == 200:
                self.provider = "lm_studio"
                logger.info("✅ LM Studio connected at localhost:1234")
        except:
            logger.warning("⚠ No LLM provider configured - using fallback")

    async def generate(self, prompt: str, max_tokens: int = 2000) -> str:
        """Generate response using LM Studio or fallback"""
        if self.provider == "lm_studio":
            return await self._generate_lm_studio(prompt, max_tokens)
        return self._mock_response(prompt)

    async def _generate_lm_studio(self, prompt: str, max_tokens: int) -> str:
        """Generate using LM Studio API"""
        import requests
        try:
            payload = {
                "model": "qwen2.5-vl-7b-instruct",
                "messages": [
                    {"role": "system", "content": "You are a helpful AI assistant for CV analysis and recruitment."},
                    {"role": "user", "content": prompt}
                ],
                "max_tokens": max_tokens,
                "temperature": 0.7
            }
            response = requests.post(self.lm_studio_url, json=payload, timeout=120)
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"]
        except Exception as e:
            logger.error(f"LM Studio error: {e}")
            return self._mock_response(prompt)

    def _mock_response(self, prompt: str) -> str:
        """Fallback response when LM Studio unavailable"""
        if "matching score" in prompt.lower():
            return json.dumps({
                "score": 75.0,
                "strengths": ["Relevant experience", "Good technical skills"],
                "weaknesses": ["More specific examples needed"],
                "summary": "Candidate shows potential for the role."
            })
        return "Response generated"


# Initialize LLM and Vision Agents
llm_client = LLMClient()
qwen_agent = QwenVisionAgent(lm_studio_host="http://localhost:1234")
ocr_processor = EnhancedOCRProcessor(lm_studio_host="http://localhost:1234")
cv_parser = CVParserAgent(qwen_agent, llm_client)
logger.info(f"🤖 Vision Agent: {'✅ Qwen2.5-VL' if qwen_agent.is_connected else '⚠️ Fallback Mode'}")
logger.info(f"📄 CV Parser: ✅ Initialized with structured JSON output")


# ============================================================================
# VIDEO ANALYZER
# ============================================================================

class VideoAnalyzer:
    """Video CV analysis using Whisper"""

    def __init__(self):
        self.whisper_available = False
        try:
            import whisper
            self.whisper_model = whisper.load_model("base")
            self.whisper_available = True
            logger.info("✓ Whisper available for video transcription")
        except:
            logger.warning("⚠ Whisper not available - video CVs will have limited analysis")

    async def analyze_video(self, video_path: str) -> Dict[str, Any]:
        """Transcribe video CV using Whisper"""
        if not self.whisper_available:
            return {"transcript": "Video analysis not available", "confidence": 0.0}
        try:
            result = self.whisper_model.transcribe(video_path)
            return {
                "transcript": result.get("text", ""),
                "confidence": 0.8
            }
        except Exception as e:
            logger.error(f"Video analysis error: {e}")
            return {"transcript": f"Error: {str(e)}", "confidence": 0.0}


video_analyzer = VideoAnalyzer()


# ============================================================================
# CV ANALYSIS
# ============================================================================

async def analyze_cv(cv_path: str, job_description: str, video_data: Dict = None) -> Dict[str, Any]:
    """
    Analyze CV using PyMuPDF/Qwen2.5-VL and LLM
    Returns comprehensive analysis with score, strengths, weaknesses
    """
    try:
        logger.info(f"📄 Analyzing CV: {cv_path}")

        # Extract text directly using PyMuPDF for PDFs
        if cv_path.lower().endswith('.pdf'):
            try:
                import fitz  # PyMuPDF
                
                logger.info("� Extracting text from PDF with PyMuPDF...")
                
                # Open PDF and extract all text
                doc = fitz.open(cv_path)
                cv_text = ""
                for page in doc:
                    cv_text += page.get_text() + "\n\n"
                doc.close()
                
                cv_text = cv_text.strip()
                
                if len(cv_text) < 50:
                    logger.warning("⚠️ Little text extracted, trying Qwen Vision...")
                    # Fallback to image-based extraction
                    result = qwen_agent.extract_cv_data(cv_path)
                    cv_text = result.get("text", "")
                    structured_data = result.get("structured_data", {})
                    confidence = result.get("confidence", 0.0)
                else:
                    logger.info(f"✅ PyMuPDF extracted {len(cv_text)} characters")
                    structured_data = {}
                    confidence = 0.95
                    
            except Exception as pdf_error:
                logger.error(f"PDF extraction failed: {pdf_error}")
                # Fallback to Qwen Vision
                result = qwen_agent.extract_cv_data(cv_path)
                cv_text = result.get("text", "")
                structured_data = result.get("structured_data", {})
                confidence = result.get("confidence", 0.0)
        else:
            # For images, use Qwen Vision directly
            result = qwen_agent.extract_cv_data(cv_path)
            cv_text = result.get("text", "")
            structured_data = result.get("structured_data", {})
            confidence = result.get("confidence", 0.0)

        # Extract skills
        skills = structured_data.get("skills", [])
        if not skills and cv_text:
            skills = extract_skills_from_text(cv_text)

        # Add video transcript if available
        if video_data and video_data.get("transcript"):
            cv_text += "\n\n[Video Presentation]\n" + video_data["transcript"]

        # Create analysis prompt for LLM
        prompt = f"""Analyze this CV for the job position. Provide a matching score from 0-100.

Job Description:
{job_description[:1000]}

CV Content:
{cv_text[:2000]}

Identified Skills: {', '.join(skills[:15])}

Provide analysis in JSON format:
{{
    "score": <number 0-100>,
    "strengths": [<list of strengths>],
    "weaknesses": [<list of areas for improvement>],
    "summary": "<brief summary>"
}}"""

        # Get LLM analysis
        llm_response = await llm_client.generate(prompt)

        try:
            analysis = json.loads(llm_response)
        except:
            # Fallback if JSON parsing fails
            analysis = {
                "score": 70.0,
                "strengths": ["Relevant skills identified", "Good background"],
                "weaknesses": ["More specific experience needed"],
                "summary": "Candidate shows potential for the position"
            }

        # Add metadata
        analysis.update({
            "candidate_name": structured_data.get("name", "Unknown"),
            "candidate_email": structured_data.get("email", ""),
            "skills": skills[:30],
            "extraction_method": result.get("method", "unknown"),
            "extraction_confidence": confidence
        })

        return analysis

    except Exception as e:
        logger.error(f"CV analysis error: {e}")
        return {
            "score": 50.0,
            "strengths": [],
            "weaknesses": ["Analysis error occurred"],
            "summary": f"Error during analysis: {str(e)}",
            "candidate_name": "Unknown",
            "candidate_email": "",
            "skills": []
        }


def extract_skills_from_text(text: str) -> List[str]:
    """Extract common technical skills from text"""
    common_skills = [
        'python', 'java', 'javascript', 'typescript', 'react', 'angular', 'vue',
        'node.js', 'django', 'fastapi', 'flask', 'spring', 'sql', 'postgresql',
        'mongodb', 'docker', 'kubernetes', 'aws', 'azure', 'gcp', 'git',
        'machine learning', 'deep learning', 'nlp', 'computer vision',
        'data science', 'statistics', 'pandas', 'numpy', 'tensorflow', 'pytorch'
    ]
    text_lower = text.lower()
    return [skill for skill in common_skills if skill in text_lower]


# ============================================================================
# PYDANTIC MODELS (Request/Response)
# ============================================================================

class JobCreate(BaseModel):
    title: str
    description: str
    requirements: str
    auto_accept_threshold: float = 75.0


# ============================================================================
# FASTAPI APPLICATION
# ============================================================================

app = FastAPI(
    title="CV Matching Platform - JSON Storage",
    description="AI-Powered Recruitment System with Qwen2.5-VL (No Database - JSON Files)",
    version="4.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# ROUTES
# ============================================================================

@app.get("/")
async def root():
    """API root - Returns API information"""
    return {
        "message": "CV Matching Platform API - JSON Storage (No Database)",
        "version": "4.0",
        "storage": "JSON Files in storage/ folder",
        "docs": "/docs",
        "gradio_interfaces": {
            "assessment": "Run: python modules/interview_system/assessment/gradio_ui.py",
            "interview_prep": "Run: python modules/interview_system/preparation/gradio_ui.py"
        }
    }


@app.post("/api/jobs")
async def create_job(job: JobCreate):
    """Create new job posting - Saved to JSON"""
    jobs = load_json(JOBS_FILE)
    
    job_id = str(uuid.uuid4())[:12]
    new_job = {
        "id": get_next_id(JOBS_FILE),
        "job_id": job_id,
        "title": job.title,
        "description": job.description,
        "requirements": job.requirements,
        "auto_accept_threshold": job.auto_accept_threshold,
        "status": "active",
        "created_at": datetime.utcnow().isoformat()
    }
    
    jobs.append(new_job)
    save_json(JOBS_FILE, jobs)
    
    logger.info(f"✅ Job created: {job_id} - {job.title}")
    
    return {
        "message": "Job created successfully",
        "job_id": job_id,
        "job": new_job
    }


@app.get("/api/jobs")
async def list_jobs():
    """List all active jobs - From JSON"""
    jobs = load_json(JOBS_FILE)
    active_jobs = [j for j in jobs if j.get("status") == "active"]
    
    return {
        "jobs": active_jobs
    }


@app.post("/api/cv/parse")
async def parse_cv_endpoint(cv_file: UploadFile = File(...)):
    """
    PHASE 1: Parse CV into structured JSON
    Independent endpoint for CV extraction and parsing
    Uses PyMuPDF for PDFs, Qwen Vision for images
    """
    try:
        # Generate unique ID for this CV
        cv_id = str(uuid.uuid4())[:12]
        
        # Save uploaded file
        cv_path = UPLOAD_DIR / "cvs" / f"{cv_id}_{cv_file.filename}"
        with open(cv_path, "wb") as buffer:
            shutil.copyfileobj(cv_file.file, buffer)
        
        print(f"📄 CV uploaded for parsing: {cv_path}")
        logger.info(f"📄 CV uploaded for parsing: {cv_path}")
        
        # Parse CV using dedicated parser (handles PDF/image automatically)
        print("🤖 Parsing CV with CVParserAgent...")
        logger.info("🤖 Parsing CV with CVParserAgent...")
        resume_data = await cv_parser.extract_and_parse_cv(str(cv_path))
        
        print(f"✅ CV parsing completed. Method: {resume_data.get('extractionMetadata', {}).get('extractionMethod')}")
        
        # Add debug info to response
        debug_info = {
            "cv_path": str(cv_path),
            "file_size": cv_path.stat().st_size if cv_path.exists() else 0,
            "extraction_method": resume_data.get('extractionMetadata', {}).get('extractionMethod'),
            "text_length": resume_data.get('extractionMetadata', {}).get('rawTextLength', 0)
        }
        
        return {
            "success": True,
            "cv_id": cv_id,
            "resume_data": resume_data,
            "json_path": str(json_path),
            "extraction_metadata": resume_data.get("extractionMetadata", {}),
            "debug_info": debug_info
        }
        
    except Exception as e:
        print(f"❌ CV parsing failed: {e}")
        logger.error(f"❌ CV parsing failed: {e}")
        raise HTTPException(status_code=500, detail=f"CV parsing error: {str(e)}")


@app.post("/api/jobs/{job_id}/apply")
async def submit_application(
        job_id: str,
        candidate_name: str = Form(...),
        candidate_email: str = Form(...),
        candidate_phone: str = Form(None),
        cv_file: UploadFile = File(None),
        video_file: UploadFile = File(None),
        cv_type: str = Form("pdf")
):
    """
    Submit job application with CV - Saved to JSON
    - Analyzes CV with Qwen2.5-VL
    - Creates assessment if score >= threshold
    """
    # Get job from JSON
    jobs = load_json(JOBS_FILE)
    job = next((j for j in jobs if j["job_id"] == job_id), None)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    # Get or create candidate
    candidates = load_json(CANDIDATES_FILE)
    candidate = next((c for c in candidates if c["email"] == candidate_email), None)
    if not candidate:
        candidate = {
            "id": get_next_id(CANDIDATES_FILE),
            "email": candidate_email,
            "full_name": candidate_name,
            "phone": candidate_phone,
            "created_at": datetime.utcnow().isoformat()
        }
        candidates.append(candidate)
        save_json(CANDIDATES_FILE, candidates)
        logger.info(f"✅ New candidate created: {candidate_email}")

    # Generate application ID
    application_id = str(uuid.uuid4())[:12]

    # Handle file upload
    cv_path = None
    video_analysis_data = None

    if cv_type == "pdf" and cv_file:
        cv_path = UPLOAD_DIR / "cvs" / f"{application_id}_{cv_file.filename}"
        with open(cv_path, "wb") as buffer:
            shutil.copyfileobj(cv_file.file, buffer)
        logger.info(f"📄 CV uploaded: {cv_path}")
    elif cv_type == "video" and video_file:
        video_path = UPLOAD_DIR / "videos" / f"{application_id}_{video_file.filename}"
        with open(video_path, "wb") as buffer:
            shutil.copyfileobj(video_file.file, buffer)
        cv_path = str(video_path)
        video_analysis_data = await video_analyzer.analyze_video(str(video_path))
        logger.info(f"🎥 Video uploaded: {video_path}")

    # Analyze CV with Qwen
    job_desc = f"{job['title']}\n{job['description']}\n{job['requirements']}"
    analysis = await analyze_cv(str(cv_path), job_desc, video_analysis_data)
    initial_score = analysis.get("score", 0.0)

    # Create application
    new_application = {
        "id": get_next_id(APPLICATIONS_FILE),
        "application_id": application_id,
        "job_id": job["job_id"],
        "candidate_id": candidate["id"],
        "candidate_email": candidate_email,
        "candidate_name": candidate_name,
        "cv_path": str(cv_path) if cv_path else "",
        "cv_type": cv_type,
        "initial_score": initial_score,
        "final_score": initial_score,
        "analysis_data": analysis,
        "status": "pending",
        "assessment_sent": False,
        "assessment_id": None,
        "created_at": datetime.utcnow().isoformat()
    }

    # Save application
    applications = load_json(APPLICATIONS_FILE)
    applications.append(new_application)
    save_json(APPLICATIONS_FILE, applications)
    
    logger.info(f"✅ Application created: {application_id} - Score: {initial_score:.1f}")

    # If score meets threshold, create assessment
    if initial_score >= job.get("auto_accept_threshold", 75.0):
        assessment_id = str(uuid.uuid4())[:12]

        # Create assessment record
        assessment = {
            "id": get_next_id(ASSESSMENTS_FILE),
            "assessment_id": assessment_id,
            "application_id": application_id,
            "job_id": job["job_id"],
            "candidate_email": candidate_email,
            "questions": [],  # Will be generated by Qwen in Gradio
            "answers": {},
            "score": None,
            "status": "pending",
            "created_at": datetime.utcnow().isoformat(),
            "completed_at": None
        }

        # Save assessment
        assessments = load_json(ASSESSMENTS_FILE)
        assessments.append(assessment)
        save_json(ASSESSMENTS_FILE, assessments)

        # Update application with assessment info
        new_application["assessment_sent"] = True
        new_application["assessment_id"] = assessment_id
        new_application["status"] = "assessment_sent"
        save_json(APPLICATIONS_FILE, applications)

        logger.info(f"✅ Assessment created: {assessment_id}")

    return {
        "message": "Application submitted successfully",
        "application_id": application_id,
        "initial_score": initial_score,
        "status": new_application["status"],
        "assessment_id": new_application.get("assessment_id"),
        "extraction_method": analysis.get("extraction_method", "unknown")
    }


@app.get("/api/applications")
async def list_applications():
    """List all applications - From JSON"""
    applications = load_json(APPLICATIONS_FILE)
    
    return {
        "applications": [
            {
                "application_id": a["application_id"],
                "job_id": a.get("job_id"),
                "candidate_email": a.get("candidate_email"),
                "candidate_name": a.get("candidate_name"),
                "initial_score": a.get("initial_score"),
                "final_score": a.get("final_score"),
                "status": a.get("status"),
                "created_at": a.get("created_at")
            }
            for a in applications
        ]
    }


@app.get("/api/assessments")
async def list_assessments():
    """List all assessments - From JSON"""
    assessments = load_json(ASSESSMENTS_FILE)
    
    return {
        "assessments": [
            {
                "assessment_id": a["assessment_id"],
                "application_id": a.get("application_id"),
                "candidate_email": a.get("candidate_email"),
                "score": a.get("score"),
                "status": a.get("status"),
                "created_at": a.get("created_at")
            }
            for a in assessments
        ]
    }


@app.get("/api/candidates")
async def list_candidates():
    """List all candidates - From JSON"""
    candidates = load_json(CANDIDATES_FILE)
    
    return {
        "candidates": [
            {
                "id": c["id"],
                "email": c["email"],
                "full_name": c["full_name"],
                "phone": c.get("phone"),
                "created_at": c.get("created_at")
            }
            for c in candidates
        ]
    }


@app.get("/api/stats")
async def get_stats():
    """Get dashboard statistics - From JSON"""
    jobs = load_json(JOBS_FILE)
    applications = load_json(APPLICATIONS_FILE)
    candidates = load_json(CANDIDATES_FILE)
    assessments = load_json(ASSESSMENTS_FILE)
    
    return {
        "total_jobs": len(jobs),
        "active_jobs": len([j for j in jobs if j.get("status") == "active"]),
        "total_applications": len(applications),
        "pending_applications": len([a for a in applications if a.get("status") == "pending"]),
        "total_candidates": len(candidates),
        "total_assessments": len(assessments),
        "completed_assessments": len([a for a in assessments if a.get("status") == "completed"])
    }



if __name__ == "__main__":
    import uvicorn

    print("=" * 70)
    print("🚀 CV MATCHING PLATFORM - JSON STORAGE")
    print("=" * 70)
    print(f"📊 API Documentation: http://localhost:8000/docs")
    print(f"🔌 API Root: http://localhost:8000")
    print(f"💾 Storage: JSON files in storage/ folder")
    print(f"🤖 LLM: {llm_client.provider.upper() if llm_client.provider else 'MOCK MODE'}")
    print(f"👁️  Vision: {'✅ Qwen2.5-VL' if qwen_agent.is_connected else '⚠️ Fallback Mode'}")
    print(f"🎥 Video: {'✅ Whisper' if video_analyzer.whisper_available else '❌ Not Available'}")
    print("=" * 70)
    print("📱 GRADIO INTERFACES (Run separately):")
    print("   • Assessment: python modules/interview_system/assessment/gradio_ui.py")
    print("   • Interview:  python modules/interview_system/preparation/gradio_ui.py")
    print("=" * 70)

    uvicorn.run(app, host="0.0.0.0", port=8000)