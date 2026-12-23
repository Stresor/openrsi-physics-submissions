@echo off
cd /d C:\Users\Alex\Documents\Strata\Workspace\pc25\opt
set PY=C:\Users\Alex\AppData\Local\Programs\Python\Python312\python.exe
if exist deep161g1_elite.npz (set START161=deep161g1_elite.npz) else (if exist dp161a.npy (set START161=dp161a.npy) else (set START161=gpu161d15.npy))
%PY% tammes_gpu64.py 161 --start %START161% --restarts 96 --rounds 150 --levels 9 --bottom 1e5 --top 1e13 --steps 800 --lr 1e-3 --sigma 0.06 --relocate 6 --fresh 8 --elite 12 --seed 16101 --out deep161g1 --cpu-polish 300 > sI_161.log 2>&1
if exist dp218a.npy (set START218=dp218a.npy) else (set START218=gpu218d16.npy)
%PY% tammes_gpu64.py 218 --start %START218% --restarts 96 --rounds 150 --levels 9 --bottom 1e5 --top 1e13 --steps 800 --lr 1e-3 --sigma 0.06 --relocate 6 --fresh 8 --elite 12 --seed 21801 --out deep218g1 --cpu-polish 300 > sI_218.log 2>&1
echo STREAM_I Finished %DATE% %TIME% > streamI_done.txt