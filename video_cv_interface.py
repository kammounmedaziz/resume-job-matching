#!/usr/bin/env python3
"""
Video CV Analysis Interface
Upload and analyze video CVs using Qwen Vision + Whisper
"""
import gradio as gr
import json
import os
import asyncio
from datetime import datetime
from pathlib import Path

# Import video analyzer
import sys
sys.path.insert(0, str(Path(__file__).parent))

from ai.video_analyzer import QwenVideoCVAgent

# Initialize video analyzer
video_agent = None

def get_video_agent():
    """Lazy initialization of video analyzer"""
    global video_agent
    if video_agent is None:
        try:
            video_agent = QwenVideoCVAgent()
            print("✓ Video analyzer initialized")
        except Exception as e:
            print(f"⚠️ Warning: Could not initialize video analyzer: {e}")
            video_agent = None
    return video_agent

async def analyze_video_cv(video_file, job_description=""):
    """Analyze uploaded video CV"""
    if not video_file:
        return "❌ Error: Please upload a video file!", None

    agent = get_video_agent()
    if not agent:
        return "❌ Error: Video analyzer not available. Check LM Studio connection.", None

    try:
        print(f"📹 Processing video: {video_file}")

        # Analyze video
        result = await agent.execute_task({
            "video_path": video_file,
            "job_description": job_description or "General job candidate analysis"
        })

        # Format results
        if hasattr(result, 'to_dict'):
            analysis_data = result.to_dict()
        else:
            analysis_data = result

        # Create readable output
        output = f"""
# 📹 Video CV Analysis Results

## 📊 Basic Info
- **File:** {Path(video_file).name}
- **Size:** {os.path.getsize(video_file) / (1024*1024):.1f} MB
- **Confidence:** {analysis_data.get('confidence', 0.0) * 100:.1f}%

## 🎬 Video Metadata
- **Duration:** {analysis_data.get('duration_seconds', 0):.1f} seconds
- **Resolution:** {analysis_data.get('resolution', 'Unknown')}
- **FPS:** {analysis_data.get('fps', 0):.1f}
- **Format:** {analysis_data.get('format', 'Unknown')}

## 👁️ Visual Analysis
{analysis_data.get('frames_analysis', {}).get('summary', 'No visual analysis available')}

## 🎤 Audio Transcript
{analysis_data.get('transcript', 'No transcript available')}

## 🧠 Combined Assessment
{analysis_data.get('overall_assessment', 'No assessment available')}

## 🛠️ Extracted Skills
{', '.join(analysis_data.get('skills', [])) or 'No skills detected'}

## 📈 Experience Estimate
{analysis_data.get('experience_years', 0):.1f} years
"""

        # JSON output for advanced users
        json_output = json.dumps(analysis_data, indent=2, default=str)

        return output, json_output

    except Exception as e:
        error_msg = f"❌ Analysis failed: {str(e)}"
        print(error_msg)
        return error_msg, None

def create_interface():
    """Create the Video CV Analysis interface"""

    with gr.Blocks(title="Video CV Analyzer", theme=gr.themes.Soft()) as app:

        gr.Markdown("""
        # 🎬 Video CV Analyzer

        Upload a video CV/resume and get AI-powered analysis using **Qwen Vision** for visual analysis and **Whisper** for audio transcription.

        ## Features:
        - ✅ **Visual Analysis:** Analyzes appearance, body language, and setting
        - ✅ **Audio Transcription:** Transcribes spoken content using Whisper
        - ✅ **Skill Extraction:** Identifies technical skills mentioned
        - ✅ **Experience Estimation:** Estimates years of experience
        - ✅ **Combined Assessment:** Overall candidate evaluation
        """)

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 📤 Upload Video")
                video_upload = gr.Video(
                    label="Video CV"
                )

                job_desc = gr.Textbox(
                    label="Job Description (Optional)",
                    placeholder="Describe the target job role for better analysis...",
                    lines=3,
                    info="Helps tailor the analysis to specific job requirements"
                )

                analyze_btn = gr.Button(
                    "🎬 ANALYZE VIDEO CV",
                    variant="primary",
                    size="lg"
                )

            with gr.Column(scale=2):
                gr.Markdown("### 📊 Analysis Results")
                analysis_output = gr.Markdown(
                    label="Analysis Report",
                    value="Upload a video and click 'ANALYZE VIDEO CV' to begin..."
                )

                with gr.Accordion("🔧 Raw JSON Data", open=False):
                    json_output = gr.Textbox(
                        label="Technical Details",
                        lines=15,
                        show_copy_button=True
                    )

        # Event handlers
        analyze_btn.click(
            fn=analyze_video_cv,
            inputs=[video_upload, job_desc],
            outputs=[analysis_output, json_output]
        )

        # Footer
        gr.Markdown("""
        ---
        **Requirements:**
        - Video file (MP4 recommended)
        - LM Studio running with Qwen2.5-VL model loaded
        - Whisper installed (optional, for audio transcription)

        **Tips:**
        - Videos under 5 minutes work best
        - Clear audio improves transcription quality
        - Good lighting helps visual analysis

        *Powered by Qwen2.5-VL + Whisper (via LM Studio)*
        """)

    return app

if __name__ == "__main__":
    import sys

    # Check for port argument
    port = 7862  # Different port from main interface
    if len(sys.argv) > 1 and sys.argv[1].startswith('--server_port='):
        try:
            port = int(sys.argv[1].split('=')[1])
        except:
            pass

    print("\n" + "="*70)
    print("🎬 Starting Video CV Analyzer Interface")
    print("="*70)
    print("\n📹 Features:")
    print("  ✓ Visual analysis with Qwen Vision")
    print("  ✓ Audio transcription with Whisper")
    print("  ✓ Skill extraction and experience estimation")
    print(f"\n🌐 Interface will open at: http://localhost:{port}")
    print("="*70 + "\n")

    app = create_interface()
    app.launch(
        server_name="127.0.0.1",
        server_port=port,
        share=False
    )