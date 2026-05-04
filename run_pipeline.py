#!/usr/bin/env python
"""
Quick Start Script - Execute entire crack detection pipeline
Run this to generate all results for interview presentation
"""

import sys
import os

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("=" * 80)
print("CRACK DETECTION - INTERVIEW PREPARATION PIPELINE")
print("=" * 80)
print()

# Step 1: Show instructions
print("STEP 1: Installing dependencies...")
print("-" * 80)
print("Required packages: tensorflow, opencv-python, scikit-image, scipy, etc.")
print("Install with: pip install -r requirements.txt")
print()

# Step 2: Show theoretical content
print("\nSTEP 2: Theoretical Overview")
print("-" * 80)
print("View comprehensive theoretical background:")
print("  python theoretical_overview.py")
print()

# Step 3: Show presentation outline
print("\nSTEP 3: Presentation Outline")
print("-" * 80)
print("View 25-30 minute presentation structure:")
print("  python presentation.py")
print()

# Step 4: Run main pipeline
print("\nSTEP 4: Running Main Pipeline (This generates all results)")
print("-" * 80)
print("This will:")
print("  ✓ Load training and test data")
print("  ✓ Visualize sample images and masks")
print("  ✓ Analyze class distribution (imbalance)")
print("  ✓ Fit mathematical functions to real cracks")
print("  ✓ Generate 10 synthetic crack images")
print("  ✓ Fit functions to synthetic cracks (inverse problem)")
print("  ✓ Train U-Net model with Dice-BCE loss")
print("  ✓ Evaluate model on test set")
print("  ✓ Create prediction visualizations")
print()
print("Expected time: 30-60 minutes depending on GPU availability")
print()

try:
    from train_pipeline import CrackDetectionPipeline
    from pathlib import Path

    # Run pipeline
    data_dir = "Conglomerate Concrete Crack Detection"
    output_dir = "results"

    pipeline = CrackDetectionPipeline(data_dir, output_dir)

    print("\n" + "=" * 80)
    print("RUNNING PIPELINE...")
    print("=" * 80 + "\n")

    # Practical tasks
    pipeline.prepare_data(image_size=256)
    pipeline.visualize_data(num_samples=6)
    pipeline.analyze_class_distribution()
    pipeline.analyze_sample_cracks(num_samples=3)

    synthetic_imgs, synthetic_masks, descriptions = pipeline.generate_synthetic_cracks()
    pipeline.fit_functions_to_synthetic(synthetic_masks, descriptions)

    pipeline.train_model(epochs=50, batch_size=16)
    pipeline.plot_training_history()
    pipeline.evaluate_model()
    pipeline.visualize_predictions(num_samples=6)

    print("\n" + "=" * 80)
    print("✓ PIPELINE COMPLETE!")
    print("=" * 80)
    print(f"\nAll results saved to: {output_dir}/")
    print("\nGenerated files:")
    results_path = Path(output_dir)
    for file in sorted(results_path.glob("*")):
        print(f"  ✓ {file.name}")

    print("\n" + "=" * 80)
    print("NEXT STEPS FOR INTERVIEW")
    print("=" * 80)
    print("\n1. Review all generated PNG images in results/ folder")
    print("2. Read the evaluation metrics in results/07_evaluation_metrics.txt")
    print("3. Prepare presentation using theoretical_overview.py content")
    print("4. Practice explaining each visualization")
    print("5. Prepare for common questions:")
    print("   - Why U-Net?")
    print("   - Why Dice-BCE loss?")
    print("   - How to improve the model?")
    print("   - What does class imbalance mean?")
    print("6. Time yourself: theoretical (10-15 min) + practical (15-20 min)")
    print()

except Exception as e:
    print(f"\n❌ ERROR: {e}")
    print("\nTroubleshooting:")
    print("1. Make sure you're in the correct directory")
    print("2. Install dependencies: pip install -r requirements.txt")
    print("3. Check that dataset folder exists: Conglomerate Concrete Crack Detection/")
    print("4. Try running components separately:")
    print("   - python theoretical_overview.py")
    print("   - python presentation.py")
    sys.exit(1)
