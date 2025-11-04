"""
Quick test to check if CV parsing works locally
Tests the CVParserAgent without the API
"""
import sys
import asyncio
import logging
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from ai.qwen_vision_agent import QwenVisionAgent
from ai.llm_client import LLMClient
from ai.cv_parser_agent import CVParserAgent

logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')

async def test_parser():
    print("="*70)
    print("🧪 CV PARSER DIRECT TEST")
    print("="*70)
    
    # Initialize components
    print("\n1️⃣ Initializing Qwen Vision Agent...")
    qwen_agent = QwenVisionAgent(lm_studio_host="http://localhost:1234")
    
    if not qwen_agent.is_connected:
        print("❌ LM Studio not connected! Please start LM Studio first.")
        return
    
    print("✅ Qwen Vision connected")
    
    print("\n2️⃣ Initializing LLM Client...")
    llm_client = LLMClient()
    print("✅ LLM Client initialized")
    
    print("\n3️⃣ Creating CV Parser...")
    parser = CVParserAgent(qwen_agent, llm_client)
    print("✅ CV Parser ready")
    
    # Find a test CV
    test_cv = None
    possible_paths = [
        "uploads/cvs",
        "sample_data/cvs",
        "."
    ]
    
    for path in possible_paths:
        cv_dir = Path(path)
        if cv_dir.exists():
            pdfs = list(cv_dir.glob("*.pdf"))
            if pdfs:
                test_cv = pdfs[0]
                break
    
    if not test_cv:
        print("\n⚠️ No CV found in uploads/cvs or sample_data/cvs")
        print("Please place a CV PDF in one of these folders and try again.")
        return
    
    print(f"\n4️⃣ Testing with CV: {test_cv.name}")
    print(f"   File size: {test_cv.stat().st_size / 1024:.2f} KB")
    
    # Convert PDF to image first (test PyMuPDF)
    try:
        import fitz
        print("\n5️⃣ Converting PDF to image with PyMuPDF...")
        
        pdf_doc = fitz.open(str(test_cv))
        first_page = pdf_doc[0]
        zoom = 2.0
        mat = fitz.Matrix(zoom, zoom)
        pix = first_page.get_pixmap(matrix=mat)
        
        temp_image = Path("test_cv_image.png")
        pix.save(str(temp_image))
        pdf_doc.close()
        
        print(f"✅ PDF converted to: {temp_image}")
        cv_path_to_parse = str(temp_image)
        
    except Exception as e:
        print(f"⚠️ PDF conversion failed: {e}")
        print("   Using PDF directly...")
        cv_path_to_parse = str(test_cv)
    
    # Parse the CV
    print("\n6️⃣ Parsing CV (this may take 30-60 seconds)...")
    print("   - Extracting text with Qwen Vision...")
    print("   - Parsing structure with LLM...")
    
    resume_data = await parser.extract_and_parse_cv(cv_path_to_parse)
    
    # Display results
    print("\n" + "="*70)
    print("📊 PARSING RESULTS")
    print("="*70)
    
    personal = resume_data.get('personalInformation', {})
    metadata = resume_data.get('extractionMetadata', {})
    
    print(f"\n✓ Name: {personal.get('fullName', 'N/A')}")
    print(f"✓ Email: {personal.get('email', 'N/A')}")
    print(f"✓ Skills: {len(resume_data.get('skills', []))} found")
    print(f"✓ Experience: {len(resume_data.get('workExperience', []))} positions")
    print(f"✓ Education: {len(resume_data.get('education', []))} degrees")
    print(f"✓ Projects: {len(resume_data.get('projects', []))}")
    print(f"✓ Certifications: {len(resume_data.get('certifications', []))}")
    
    print(f"\n📊 Extraction Metadata:")
    print(f"   Method: {metadata.get('extractionMethod', 'N/A')}")
    print(f"   Confidence: {metadata.get('confidence', 0):.2%}")
    print(f"   Text Length: {metadata.get('rawTextLength', 0)} chars")
    
    if metadata.get('error'):
        print(f"\n⚠️ Error: {metadata.get('error')}")
    
    # Show some skills
    if resume_data.get('skills'):
        print(f"\n🛠️ Skills Found:")
        for i, skill in enumerate(resume_data['skills'][:10], 1):
            print(f"   {i}. {skill}")
        if len(resume_data['skills']) > 10:
            print(f"   ... and {len(resume_data['skills']) - 10} more")
    
    # Save result
    output_file = Path("test_parsed_resume.json")
    parser.save_resume_json(resume_data, str(output_file))
    print(f"\n✅ Full results saved to: {output_file}")
    
    print("\n" + "="*70)
    print("✅ TEST COMPLETE!")
    print("="*70)

if __name__ == "__main__":
    asyncio.run(test_parser())
