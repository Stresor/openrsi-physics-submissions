@echo off
cd /d C:\Users\Alex\Documents\Strata\Workspace\pc25\opt
set PY=C:\Users\Alex\AppData\Local\Programs\Python\Python312\python.exe
set START161=deep161g1.npy
%PY% tammes_gpu64.py 161 --start %START161% --restarts 32 --rounds 200 --levels 9 --bottom 1e5 --top 1e13 --steps 800 --lr 1e-3 --sigma 0.04 --relocate 8 --fresh 6 --elite 14 --seed 41101 --out deep161h1 --cpu-polish 300 > sM_161.log 2>&1
set START218=deep218g1.npy
%PY% tammes_gpu64.py 218 --start %START218% --restarts 32 --rounds 200 --levels 9 --bottom 1e5 --top 1e13 --steps 800 --lr 1e-3 --sigma 0.04 --relocate 8 --fresh 6 --elite 14 --seed 46101 --out deep218h1 --cpu-polish 300 > sM_218.log 2>&1
echo STREAM_M Finished %DATE% %TIME% > streamM_done.txt