"""Self-restarting wrapper for cert16.py (n=16 all-origin certification).

Runs `python cert16.py <n> <workers>` repeatedly:
  - exit code 0  -> the run finished (todo exhausted, summary printed) -> stop
  - any other exit (crash, kill, stray Ctrl+C) -> sleep 15 s, relaunch;
    cert16.py resumes from cert_{n}_singleE.jsonl, skipping done reps.

Every attempt is timestamped in stdout (redirected to cert16_watch.log) so
the next failure leaves a forensic trail.
"""
import subprocess
import sys
import time
import datetime

n = sys.argv[1] if len(sys.argv) > 1 else "16"
nw = sys.argv[2] if len(sys.argv) > 2 else "2"

attempt = 0
while True:
    attempt += 1
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[watch] attempt {attempt} starting at {ts}", flush=True)
    r = subprocess.run([sys.executable, "cert16.py", n, nw])
    ts2 = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[watch] attempt {attempt} ended at {ts2} with exit code {r.returncode}",
          flush=True)
    if r.returncode == 0:
        print("[watch] clean exit -> certification complete, watcher stopping", flush=True)
        break
    print("[watch] abnormal exit; retrying in 15 s (resume from jsonl)", flush=True)
    time.sleep(15)