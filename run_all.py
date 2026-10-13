"""Run every Task 15 notebook top-to-bottom (in order) and finish with the scorecard.
Usage:  python run_all.py   (needs the packages in requirements.txt; ~6 min on 2 CPU cores — the two-tower model trains in ~20 s per seed).
Trained weights are cached in artifacts/; delete that folder to retrain everything from scratch (NeuMF scoring model + baselines are rebuilt too: ~10 extra min)."""
import glob, subprocess, sys, shutil, pathlib, nbformat

here = pathlib.Path(__file__).resolve().parent
shutil.rmtree(here / "scores", ignore_errors=True)
nbs = sorted(glob.glob(str(here / "0*.ipynb"))) + [str(here / "Task15_Scorecard.ipynb")]
for nb in nbs:
    print("running", pathlib.Path(nb).name)
    subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                    "--ExecutePreprocessor.timeout=3600", nb], check=True, cwd=here)
    n = nbformat.read(nb, 4)          # drop TensorFlow's C++ start-up log lines (stderr streams); real errors would have stopped the run above
    for c in n.cells:
        if c.cell_type == "code": c.outputs = [o for o in c.get("outputs", []) if not (o.output_type == "stream" and o.name == "stderr")]
    nbformat.write(n, nb)
subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "html", "--no-input", str(here / "Task15_Scorecard.ipynb")], check=True, cwd=here)
print("done -> open Task15_Scorecard.html")
