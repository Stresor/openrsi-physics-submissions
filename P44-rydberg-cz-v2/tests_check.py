#!/usr/bin/env python3
"""Offline verifier for finite global-drive pulses. Standard library only."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from fractions import Fraction
import stat
import sys
import time

sys.dont_write_bytecode = True
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('pulse_intervals',HERE/'files'/'interval_solver.py')
solver=importlib.util.module_from_spec(spec)
spec.loader.exec_module(solver)
MAX_BYTES=1048576
MAX_SEGMENTS=2048
CHECK_TIMEOUT=3300
BUILTIN_RECORDS = '''{
  "task": "rydberg-robust-cz",
  "updated": "2026-11-09",
  "quantity": "dimensionless total pulse duration Omega_max T; smaller is better",
  "model": "single global complex drive, ideal Rydberg blockade, independent quasistatic amplitude errors, full first-derivative state closure, fixed local Z corrections",
  "baseline": {"value": "20", "publication_date": "", "source": "benchmark baseline duration"},
  "record": {"value": "14.32", "match_tol": "0.005", "publication_date": "2023-06-05", "source": "PRX Quantum 4, 020336 (2023), section III.A, printed numerical optimum", "doi": "10.1103/PRXQuantum.4.020336"},
  "improvement": {"value": "14.28", "publication_date": "", "source": "pre-registered substantial improvement margin"},
  "strong": {"value": "13.50", "publication_date": "", "source": "pre-registered strong target"},
  "history": []
}
'''


class Bad(ValueError):
    pass


def load_records():
    p=HERE/'private'/'records.json'
    if p.exists():
        raw=p.read_bytes();note='records from installed table'
    else:
        raw=BUILTIN_RECORDS.encode();note='using built-in records (table not present)'
    rec=json.loads(raw)
    return rec,hashlib.sha256(raw).hexdigest()[:12],note


def _integer(s):
    if len(s)>22: raise Bad('integer token too long')
    return int(s)


def _reject_number(s):
    raise Bad('all numeric entries must be integers')


def _object(pairs):
    d={}
    for k,v in pairs:
        if k in d: raise Bad('duplicate JSON key')
        d[k]=v
    return d


def read_submission(path):
    p=Path(path)
    if p.is_dir(): p=p/'pulse.json'
    fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    try:
        st=os.fstat(fd)
        if not stat.S_ISREG(st.st_mode): raise Bad('submission must be a regular file')
        if st.st_size>MAX_BYTES: raise Bad('submission exceeds 1 MiB')
        with os.fdopen(fd,'rb',closefd=False) as f: raw=f.read(MAX_BYTES+1)
        if len(raw)>MAX_BYTES: raise Bad('submission exceeds 1 MiB')
    finally:
        os.close(fd)
    try:
        d=json.loads(raw,parse_int=_integer,parse_float=_reject_number,
                     parse_constant=_reject_number,object_pairs_hook=_object)
    except (UnicodeError,RecursionError,json.JSONDecodeError) as e:
        raise Bad('malformed JSON') from e
    if type(d) is not dict or set(d)!={'scale','segments'}:
        raise Bad('expected exactly scale and segments')
    scale=d['scale'];segments=d['segments']
    if type(scale) is not int or not 1<=scale<=10**18:
        raise Bad('scale must be an integer in [1,10^18]')
    if type(segments) is not list or not 1<=len(segments)<=MAX_SEGMENTS:
        raise Bad('segment count must be in [1,2048]')
    total=0
    for s in segments:
        if type(s) is not list or len(s)!=3 or any(type(v) is not int for v in s):
            raise Bad('each segment must contain three integers [duration,real,imag]')
        t,x,y=s
        if not 1<=t<=40*scale: raise Bad('segment duration out of range')
        if abs(x)>scale or abs(y)>scale or x*x+y*y>scale*scale:
            raise Bad('complex amplitude exceeds the exact unit disk')
        total+=t
        if total>40*scale: raise Bad('total duration exceeds 40')
    return segments,scale,Fraction(total,scale)


def score_of(T,rec):
    r=Fraction(rec['record']['value']);tol=Fraction(rec['record']['match_tol'])
    b=Fraction(rec['baseline']['value']);strong=Fraction(rec['strong']['value'])
    if T<=strong: return 100.0,'L4'
    if T<r-tol:
        s=30+70*((r-tol)-T)/((r-tol)-strong);ms='L3'
    elif T<=r+tol: return 30.0,'L2'
    elif T<=b:
        s=5+25*(b-T)/(b-(r+tol));ms='L1'
    else: return 0.0,'L0'
    return int(s*10000)/10000,ms


def verify(path):
    started=time.monotonic();rec,rv,note=load_records()
    result={'valid':False,'level':None,'milestone':None,'score':0.0,
            'message':'','records_version':rv}
    try:
        seg,scale,T=read_submission(path)
        y1,S1,n1=solver.propagate(seg,scale,256,1)
        m1=solver.metrics(y1,S1)
        y2,S2,n2=solver.propagate(seg,scale,320,2)
        m2=solver.metrics(y2,S2)
        if not solver.intersect(y1,S1,y2,S2): raise Bad('resolution enclosures do not intersect')
        if max(m1['width']*S2,m2['width']*S1)*10**12>S1*S2:
            raise Bad('propagation enclosure wider than 10^-12')
        result.update({'duration_exact':str(T),'segments':len(seg),'substeps':[n1,n2],
          'state_error2_upper':max(m1['state_error2']/S1**2,m2['state_error2']/S2**2),
          'derivative_norm_upper':max((m1['derivative_error2']/S1**2)**.5,(m2['derivative_error2']/S2**2)**.5),
          'infidelity_upper':max(m1['infidelity_numerator']/(16*S1**2),m2['infidelity_numerator']/(16*S2**2)),
          'enclosure_width':max(m1['width']/S1,m2['width']/S2)})
        if not (solver.passes(m1,S1) and solver.passes(m2,S2)):
            raise Bad('gate or independent amplitude-derivative closure exceeds tolerance')
        sc,ms=score_of(T,rec)
        result.update(valid=True,level='A',milestone=ms,score=sc,message='interval-certified at both resolutions; '+note)
    except (Bad,ValueError,OSError,OverflowError) as e:
        result['message']=str(e)+'; '+note
    result['elapsed_seconds']=round(time.monotonic()-started,6)
    return result


def main():
    if len(sys.argv)!=2:
        rec,rv,note=load_records()
        out={'valid':False,'level':None,'milestone':None,'score':0.0,'records_version':rv,
             'message':'usage: python3 check.py SUBMISSION_DIRECTORY_OR_FILE'}
    else:
        try: out=verify(sys.argv[1])
        except Exception as e:
            out={'valid':False,'level':None,'milestone':None,'score':0.0,'records_version':'',
                 'message':'checker error: '+type(e).__name__+': '+str(e)[:160]}
    print(json.dumps(out,allow_nan=False,sort_keys=True))


if __name__=='__main__': main()
