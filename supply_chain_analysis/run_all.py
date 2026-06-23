"""
Supply Chain Analysis - Master Runner
Runs all 6 phases in sequence.
Usage: python run_all.py
"""

import subprocess
import sys
import time
import os

scripts = [
    ('Phase 0 - Setup & Dataset Generation', 'scripts/00_setup.py'),
    ('Phase 1 - EDA',                        'scripts/01_eda.py'),
    ('Phase 2 - Feature Engineering',        'scripts/02_feature_engineering.py'),
    ('Phase 3 - Research Questions',         'scripts/03_research_questions.py'),
    ('Phase 4 - Bottleneck Analysis',        'scripts/04_bottleneck_analysis.py'),
    ('Phase 5 - ML Models',                  'scripts/05_ml_models.py'),
    ('Phase 6 - Insights & Report',          'scripts/06_insights.py'),
]

print("=" * 60)
print("  SUPPLY CHAIN ANALYSIS - FULL PIPELINE RUNNER")
print("=" * 60)
print(f"\nTotal phases: {len(scripts)}\n")

failed = []
for i, (name, path) in enumerate(scripts, 1):
    print(f"\n[{i}/{len(scripts)}] Running: {name}")
    print("-" * 45)
    start = time.time()
    result = subprocess.run([sys.executable, path], capture_output=False)
    elapsed = time.time() - start
    if result.returncode == 0:
        print(f"  Completed in {elapsed:.1f}s")
    else:
        print(f"  FAILED (exit code {result.returncode})")
        failed.append(name)

print("\n" + "=" * 60)
if not failed:
    print("  ALL PHASES COMPLETED SUCCESSFULLY!")
    print("\nOutputs:")
    print("  plots/   -> 27 charts")
    print("  models/  -> 3 ML models (.pkl)")
    print("  outputs/ -> CSV results + executive report")
    print("  data/    -> raw + cleaned datasets")
else:
    print(f"  {len(failed)} phase(s) failed:")
    for f in failed:
        print(f"    - {f}")
print("=" * 60)
