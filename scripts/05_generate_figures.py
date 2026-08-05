"""05_generate_figures.py: Generate all figures from real data"""
import subprocess
import sys
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))
scripts = ["fig2.py", "fig3.py", "fig4.py", "fig5.py"]
failed = []
for s in scripts:
    print(f"Running {s}...")
    result = subprocess.run([sys.executable, s], capture_output=True, text=True)
    if result.returncode == 0:
        print(f"  OK: {result.stdout.strip()}")
    else:
        failed.append(s)
        print(f"  ERROR: {result.stderr.strip()}")
if failed:
    print(f"\nFailed figure scripts: {', '.join(failed)}")
    sys.exit(1)
print(f"\nAll figures generated in {os.environ.get('FIG_DIR', 'figures/')}")
