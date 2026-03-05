"""
Test runner for the normalization pipeline.
Runs the pipeline on the uploaded test images and prints results.
"""
import sys
import os
import logging

# Add backend to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Setup logging to see all step-by-step output
logging.basicConfig(
    level=logging.INFO,
    format='%(message)s',
)

from normalization.normalizer import run_normalization_pipeline

def main():
    print("=" * 60)
    print("  NORMALIZATION PIPELINE TEST")
    print("=" * 60)

    # Test 1: AI-generated image (white background → luminance fallback)
    print("\n\n▶ TEST 1: AI-generated avatar (ai_img.png)")
    print("-" * 60)
    try:
        result1 = run_normalization_pipeline(
            raw_image_path="ai/ai_img.png",
            output_path="/tmp/normalization_test/test1_normalized.png",
            height_cm=178,
            weight_kg=75,
            chest_cm=96,
            waist_cm=82,
            hip_cm=94,
            debug=True,
        )
        print(f"\n✅ SUCCESS!")
        print(f"   Scale factor:     {result1.scale_factor:.4f}")
        print(f"   Ankle locked at:  y={result1.ankle_y}")
        print(f"   Head derived at:  y={result1.derived_head_y}")
        print(f"   X offset:         {result1.x_offset}")
        print(f"   Rotation:         {result1.rotation_applied:.2f}°")
        print(f"   Body type:        {result1.reference_body_type}")
        print(f"   Output:           {result1.output_path}")
    except Exception as e:
        print(f"\n❌ FAILED: {e}")
        import traceback
        traceback.print_exc()

    # Test 2: DB reference image (black background)
    print("\n\n▶ TEST 2: DB reference image (normalisation_img.png)")
    print("-" * 60)
    try:
        result2 = run_normalization_pipeline(
            raw_image_path="normalization/normalisation_img.png",
            output_path="/tmp/normalization_test/test2_normalized.png",
            height_cm=178,
            weight_kg=75,
            chest_cm=96,
            waist_cm=82,
            hip_cm=94,
            debug=True,
        )
        print(f"\n✅ SUCCESS!")
        print(f"   Scale factor:     {result2.scale_factor:.4f}")
        print(f"   Ankle locked at:  y={result2.ankle_y}")
        print(f"   Head derived at:  y={result2.derived_head_y}")
        print(f"   X offset:         {result2.x_offset}")
        print(f"   Rotation:         {result2.rotation_applied:.2f}°")
        print(f"   Body type:        {result2.reference_body_type}")
        print(f"   Output:           {result2.output_path}")
    except Exception as e:
        print(f"\n❌ FAILED: {e}")
        import traceback
        traceback.print_exc()

    # Comparison
    if 'result1' in dir() and 'result2' in dir():
        print("\n\n▶ COMPARISON")
        print("-" * 60)
        print(f"   Both ankles at y=1884?  Test1={result1.ankle_y}, Test2={result2.ankle_y}")
        print(f"   Scale factors:          Test1={result1.scale_factor:.4f}, Test2={result2.scale_factor:.4f}")
        print(f"   Head positions:         Test1=y{result1.derived_head_y}, Test2=y{result2.derived_head_y}")

    print("\n\n📁 Debug images saved to: /tmp/normalization_debug/")
    print("📁 Normalized outputs saved to: /tmp/normalization_test/")
    print("\nInspect the debug images to verify visual correctness!")

if __name__ == "__main__":
    main()
