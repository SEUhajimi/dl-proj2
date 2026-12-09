"""Run one experiment on a GPU server:  python run_job.py <name> <script[+script...]> '<json CFG overrides>'
Outputs go to runs/<name>/ (adapter, logs, curves, val records, test CSV); stdout is runs/<name>/log.txt via run.sh."""
import json, os, sys
name, scripts = sys.argv[1], sys.argv[2].split("+")
cfg = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
os.environ["P2_OUT"] = os.path.abspath(os.path.join("runs", name))
os.makedirs(os.environ["P2_OUT"], exist_ok=True)
g = {"__name__": "__main__", "CFG_OVERRIDES": {"run_name": name, **cfg}}
exec(compile(open("p2lib.py").read(), "p2lib.py", "exec"), g)
for s in scripts:
    exec(compile(open(s).read(), s, "exec"), g)
