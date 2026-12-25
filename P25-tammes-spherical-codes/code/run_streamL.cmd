@echo off
cd /d C:\Users\Alex\Documents\Strata\Workspace\pc25\opt
set PY=C:\Users\Alex\AppData\Local\Programs\Python\Python312\python.exe
set START130=deep130g1.npy
%PY% tammes_gpu64.py 130 --start %START130% --restarts 32 --rounds 250 --levels 9 --bottom 1e5 --top 1e13 --steps 800 --lr 1e-3 --sigma 0.03 --relocate 10 --fresh 4 --elite 16 --seed 35101 --out deep130h1 --cpu-polish 600 > sL_130.log 2>&1
echo STREAM_L Finished %DATE% %TIME% > streamL_done.txt