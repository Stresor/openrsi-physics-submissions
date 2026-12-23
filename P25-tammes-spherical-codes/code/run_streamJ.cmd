@echo off
cd /d C:\Users\Alex\Documents\Strata\Workspace\pc25\opt
set PY=C:\Users\Alex\AppData\Local\Programs\Python\Python312\python.exe
if exist deep85g1_elite.npz (set START85=deep85g1_elite.npz) else (set START85=elite_85.npy)
%PY% tammes_gpu64.py 85 --start %START85% --restarts 128 --rounds 200 --levels 9 --bottom 1e5 --top 1e13 --steps 800 --lr 1e-3 --sigma 0.06 --relocate 6 --fresh 8 --elite 12 --seed 85101 --out deep85g1 --cpu-polish 300 > sJ_85.log 2>&1
%PY% tammes_gpu64.py 110 --start polished_110.npy --restarts 128 --rounds 200 --levels 9 --bottom 1e5 --top 1e13 --steps 800 --lr 1e-3 --sigma 0.06 --relocate 6 --fresh 8 --elite 12 --seed 11011 --out deep110g1 --cpu-polish 300 > sJ_110.log 2>&1
echo STREAM_J Finished %DATE% %TIME% > streamJ_done.txt