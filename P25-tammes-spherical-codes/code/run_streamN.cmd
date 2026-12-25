@echo off
cd /d C:\Users\Alex\Documents\Strata\Workspace\pc25\opt
set PY=C:\Users\Alex\AppData\Local\Programs\Python\Python312\python.exe
set START250=deep250g1.npy
%PY% tammes_gpu64.py 250 --start %START250% --restarts 32 --rounds 150 --levels 9 --bottom 1e5 --top 1e13 --steps 800 --lr 1e-3 --sigma 0.04 --relocate 8 --fresh 6 --elite 14 --seed 51101 --out deep250h1 --cpu-polish 300 > sN_250.log 2>&1
set START400=deep400g1.npy
%PY% tammes_gpu64.py 400 --start %START400% --restarts 32 --rounds 150 --levels 9 --bottom 1e5 --top 1e13 --steps 800 --lr 1e-3 --sigma 0.04 --relocate 8 --fresh 6 --elite 14 --seed 56101 --out deep400h1 --cpu-polish 300 > sN_400.log 2>&1
echo STREAM_N Finished %DATE% %TIME% > streamN_done.txt