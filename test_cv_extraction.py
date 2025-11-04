"""
Quick test script for CV extraction
Tests the complete flow: PDF -> Image -> Qwen Vision -> Text
"""
import sys
from pathlib import Path
from ai.qwen_vision_agent import QwenVisionAgent
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

def test_cv_extraction(cv_path: str):
    """Test CV extraction with a real CV file"""
    
    print("=" * 70)
    print("🧪 CV EXTRACTION TEST")
    print("=" * 70)
    
    # Initialize Qwen Vision Agent
    print("\n1️⃣ Initializing Qwen Vision Agent...")
    agent = QwenVisionAgent(lm_studio_host="http://localhost:1234")
    
    if not agent.is_connected:
        print("❌ LM Studio not connected!")
        print("   Please ensure LM Studio is running on port 1234")
        return
    
    print("✅ Qwen Vision Agent connected!")
    
    # Check if file exists
    cv_file = Path(cv_path)
    if not cv_file.exists():
        print(f"\n❌ File not found: {cv_path}")
        return
    
    print(f"\n2️⃣ Processing CV: {cv_file.name}")
    print(f"   File type: {cv_file.suffix}")
    print(f"   File size: {cv_file.stat().st_size / 1024:.2f} KB")
    
    # PDF to Image conversion (if needed)
    image_path = cv_path
    if cv_path.lower().endswith('.pdf'):
        try:
            from pdf2image import convert_from_path
            import tempfile
            
            print("\n3️⃣ Converting PDF to image...")
            pages = convert_from_path(cv_path, first_page=1, last_page=1, dpi=200)
            
            # Save as temporary image
            temp_dir = Path("uploads/temp")
            temp_dir.mkdir(exist_ok=True, parents=True)
            image_path = str(temp_dir / f"{cv_file.stem}_test.jpg")
            pages[0].save(image_path, 'JPEG')
            
            print(f"✅ PDF converted: {image_path}")
            
        except Exception as e:
            print(f"⚠️ PDF conversion failed: {e}")
            print("   Continuing with original file...")
    
    # Extract CV data
    print("\n4️⃣ Extracting CV data with Qwen Vision...")
    result = agent.extract_cv_data(image_path)
    
    # Display results
    print("\n" + "=" * 70)
    print("📊 EXTRACTION RESULTS")
    print("=" * 70)
    
    print(f"\n✓ Method Used: {result.get('method', 'unknown')}")
    print(f"✓ Confidence: {result.get('confidence', 0):.2%}")
    
    extracted_text = result.get('text', '')
    if extracted_text:
        print(f"\n✓ Extracted Text ({len(extracted_text)} characters):")
        print("-" * 70)
        print(extracted_text[:500])  # First 500 chars
        if len(extracted_text) > 500:
            print(f"\n... ({len(extracted_text) - 500} more characters)")
    else:
        print("\n❌ No text extracted!")
        if 'error' in result:
            print(f"   Error: {result['error']}")
    
    # Check structured data
    structured = result.get('structured_data', {})
    if structured:
        print("\n✓ Structured Data:")
        print(f"   - Name: {structured.get('name', 'N/A')}")
        print(f"   - Email: {structured.get('email', 'N/A')}")
        print(f"   - Phone: {structured.get('phone', 'N/A')}")
        print(f"   - Skills: {len(structured.get('skills', []))} found")
    
    print("\n" + "=" * 70)
    print("✅ TEST COMPLETE")
    print("=" * 70)
    
    return result


if __name__ == "__main__":
    if len(sys.argv) > 1:
        cv_path = sys.argv[1]
    else:
        print("Usage: python test_cv_extraction.py <path_to_cv_file>")
        print("\nExample:")
        print("  python test_cv_extraction.py uploads/cvs/sample_cv.pdf")
        print("  python test_cv_extraction.py sample_data/cvs/resume.pdf")
        sys.exit(1)
    
    test_cv_extraction(cv_path)
