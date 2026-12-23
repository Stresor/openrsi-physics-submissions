@echo off
cd /d C:\Users\Alex\Documents\Strata\Workspace\pc25\opt
set PY=C:\Users\Alex\AppData\Local\Programs\Python\Python312\python.exe
if exist deep100g1_elite.npz (set START100=deep100g1_elite.npz) else (set START100=dp100a.npy)
%PY% tammes_gpu64.py 100 --start %START100% --restarts 128 --rounds 250 --levels 9 --bottom 1e5 --top 1e13 --steps 800 --lr 1e-3 --sigma 0.06 --relocate 6 --fresh 8 --elite 12 --seed 10101 --out deep100g1 --cpu-polish 300 > sG_100.log 2>&1
if exist dp130a.npy (set START130=dp130a.npy) else (set START130=sub130.npy)
%PY% tammes_gpu64.py 130 --start %START130% --restarts 128 --rounds 200 --levels 9 --bottom 1e5 --top 1e13 --steps 800 --lr 1e-3 --sigma 0.06 --relocate 6 --fresh 8 --elite 12 --seed 13101 --out deep130g1 --cpu-polish 300 > sG_130.log 2>&1
echo STREAM_G Finished %DATE% %TIME% > streamG_done.txt