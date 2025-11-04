#!/usr/bin/env python3
"""
Quick model health check for Whisper and Qwen Vision
"""
import sys
from pathlib import Path

# Add project to path
sys.path.insert(0, str(Path(__file__).parent))

print("=" * 70)
print("🔍 Testing Model Availability and Health")
print("=" * 70)

# Test 1: Whisper
print("\n[1/2] Testing Whisper Model...")
try:
    import whisper
    print("  ✓ Whisper package imported")
    
    model = whisper.load_model("base")
    print(f"  ✓ Whisper 'base' model loaded: {type(model)}")
    print("  ✓ Whisper is ready for audio transcription")
    
except ImportError as e:
    print(f"  ❌ Whisper not installed: {e}")
    print("     Install with: pip install openai-whisper")
except Exception as e:
    print(f"  ❌ Whisper error: {e}")

# Test 2: Qwen Vision (LM Studio)
print("\n[2/2] Testing Qwen Vision Agent (LM Studio)...")
try:
    from ai.qwen_vision_agent import QwenVisionAgent
    
    print("  ✓ QwenVisionAgent imported")
    
    agent = QwenVisionAgent("http://localhost:1234")
    print(f"  ✓ Agent created, connected: {agent.is_connected}")
    
    if agent.is_connected:
        print("  ✓ LM Studio is reachable and Qwen2.5-VL is available")
        print(f"  ✓ Using model: {agent.model_name}")
    else:
        print("  ⚠️  LM Studio not connected")
        print("     Make sure LM Studio is running at http://localhost:1234")
        print("     and Qwen2.5-VL model is loaded")
        
except ImportError as e:
    print(f"  ❌ Import error: {e}")
except Exception as e:
    print(f"  ❌ Qwen Vision error: {e}")

print("\n" + "=" * 70)
print("✅ Model Health Check Complete")
print("=" * 70)
print("\nNotes:")
print("  - FP16 warning on Whisper (CPU) is normal - transcription will work")
print("  - If Qwen not connected, start LM Studio and load Qwen2.5-VL")
print("  - Both models are optional but enable full Video CV analysis")
print("=" * 70 + "\n")
