#!/usr/bin/env python3
"""Create a Windows-runnable copy of the task check.py (only the O_NONBLOCK/O_NOFOLLOW
open flags are Unix-specific) and run it against a submission directory. Verification
only; the real judge runs the unmodified checker on Linux."""
from pathlib import Path
import subprocess
import sys

SRC = Path(r'C:\Users\Alex\Desktop\physics\packages2\tasks\labs-bernasconi\tests\check.py')
DST = Path(__file__).parent / 'check_win.py'

src = SRC.read_text(encoding='utf-8')
old = 'fd = os.open(filename, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)'
new = 'fd = os.open(filename, os.O_RDONLY)'
assert old in src, 'anchor line not found'
DST.write_text(src.replace(old, new), encoding='utf-8')

target = sys.argv[1] if len(sys.argv) > 1 else 'submission'
r = subprocess.run([sys.executable, str(DST), target], capture_output=True, text=True)
print('STDOUT:', r.stdout.strip()[-2000:])
if r.stderr.strip():
    print('STDERR:', r.stderr.strip()[-1500:])