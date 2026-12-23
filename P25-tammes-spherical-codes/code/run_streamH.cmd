@echo off
cd /d C:\Users\Alex\Documents\Strata\Workspace\pc25\opt
set PY=C:\Users\Alex\AppData\Local\Programs\Python\Python312\python.exe
if exist deep250g1_elite.npz (set START250=deep250g1_elite.npz) else (if exist dp250a.npy (set START250=dp250a.npy) else (set START250=polished_250.npy))
%PY% tammes_gpu64.py 250 --start %START250% --restarts 64 --rounds 120 --levels 9 --bottom 1e5 --top 1e13 --steps 800 --lr 1e-3 --sigma 0.06 --relocate 6 --fresh 8 --elite 12 --seed 25101 --out deep250g1 --cpu-polish 300 > sH_250.log 2>&1
if exist dp400a.npy (set START400=dp400a.npy) else (set START400=elite_400.npy)
%PY% tammes_gpu64.py 400 --start %START400% --restarts 64 --rounds 100 --levels 9 --bottom 1e5 --top 1e13 --steps 800 --lr 1e-3 --sigma 0.06 --relocate 6 --fresh 8 --elite 12 --seed 40101 --out deep400g1 --cpu-polish 300 > sH_400.log 2>&1
echo STREAM_H Finished %DATE% %TIME% > streamH_done.txt