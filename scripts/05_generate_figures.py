"""05_generate_figures.py: Generate all figures from real data"""
import subprocess
import sys
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))
scripts = ["fig2.py", "fig3.py", "fig4.py", "fig5.py"]
for s in scripts:
    print(f"Running {s}...")
    result = subprocess.run([sys.executable, s], capture_output=True, text=True)
    if result.returncode == 0:
        print(f"  OK: {result.stdout.strip()}")
    else:
        print(f"  ERROR: {result.stderr.strip()}")
print("\nAll figures generated in figures/")
