"""
=============================================================
RUN_ALL.py — End-to-End Pipeline Runner
Snitch Fashion | Predictive Inventory Analysis
=============================================================
Runs all 5 steps in sequence:
  Step 1: EDA
  Step 2: Feature Engineering
  Step 3: Forecasting Models
  Step 4: Predictions
  Step 5: Inventory Recommendations
=============================================================
"""

import subprocess
import sys
import time
import os

STEPS = [
    ("step1_eda.py",                    "📊  EDA Phase"),
    ("step2_feature_engineering.py",    "⚙️   Feature Engineering"),
    ("step3_forecasting_models.py",     "🤖  Forecasting Models"),
    ("step4_predictions.py",            "🔮  Predictions"),
    ("step5_inventory_recommendations.py","📦  Inventory Recommendations"),
]

def run_step(script, title):
    print(f"\n{'='*60}")
    print(f"  RUNNING: {title}")
    print(f"  Script : {script}")
    print(f"{'='*60}")
    t0 = time.time()
    result = subprocess.run([sys.executable, script], capture_output=False, text=True)
    elapsed = time.time() - t0
    if result.returncode == 0:
        print(f"\n  ✅ {title} completed in {elapsed:.1f}s")
        return True
    else:
        print(f"\n  ❌ {title} FAILED (returncode={result.returncode})")
        return False

def main():
    print("\n" + "🏪" * 30)
    print("  SNITCH FASHION — FULL PIPELINE START")
    print("🏪" * 30)

    # Ensure output dirs exist
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("plots",   exist_ok=True)
    os.makedirs("data",    exist_ok=True)

    total_start = time.time()
    results = {}

    for script, title in STEPS:
        success = run_step(script, title)
        results[title] = "✅ Pass" if success else "❌ Fail"
        if not success:
            print(f"\n  ⚠️  Pipeline stopped at: {title}")
            print("  Fix the error above and rerun.")
            break

    total_elapsed = time.time() - total_start

    print("\n" + "="*60)
    print("  PIPELINE SUMMARY")
    print("="*60)
    for title, status in results.items():
        print(f"  {status}  {title}")
    print(f"\n  Total time: {total_elapsed:.1f}s")

    print("\n  📁 OUTPUT FILES:")
    if os.path.exists("outputs"):
        for f in sorted(os.listdir("outputs")):
            size = os.path.getsize(f"outputs/{f}")
            print(f"     outputs/{f}  ({size/1024:.1f} KB)")
    if os.path.exists("plots"):
        print(f"\n  🖼️  PLOTS ({len(os.listdir('plots'))} files):")
        for f in sorted(os.listdir("plots")):
            print(f"     plots/{f}")

    print("\n  🎉 ALL DONE — Snitch Inventory Predictive Analysis Complete!")
    print("="*60)

if __name__ == "__main__":
    main()

887766
