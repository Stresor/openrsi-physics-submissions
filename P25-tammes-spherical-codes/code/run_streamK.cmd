@echo off
cd /d C:\Users\Alex\Documents\Strata\Workspace\pc25\opt
set PY=C:\Users\Alex\AppData\Local\Programs\Python\Python312\python.exe
set START100=deep100g1.npy
%PY% tammes_gpu64.py 100 --start %START100% --restarts 32 --rounds 300 --levels 9 --bottom 1e5 --top 1e13 --steps 800 --lr 1e-3 --sigma 0.03 --relocate 10 --fresh 4 --elite 16 --seed 30101 --out deep100h1 --cpu-polish 600 > sK_100.log 2>&1
echo STREAM_K Finished %DATE% %TIME% > streamK_done.txt