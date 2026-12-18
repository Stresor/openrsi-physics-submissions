"""Integer interval Taylor propagator, version 1.0. No binary dependencies.

All interval endpoints are integer multiples of 2**(-bits). Inputs are exact
integers with one common denominator. Each constant segment is subdivided
so h <= 1/16, then propagated by a degree-32 Taylor polynomial. The augmented
Schrodinger generator has infinity norm <= 3/2, including both independent
amplitude derivatives. Its exponential tail is bounded using ||h A|| <= 1/8.
No floating-point arithmetic is used in propagation or acceptance decisions.
"""
import math

ORDER = 32
VERSION = 'integer-interval-taylor-1.0'


def add(*xs):
    return tuple(sum(x[j] for x in xs) for j in range(4))


def neg(x):
    return (-x[1], -x[0], -x[3], -x[2])


def mul_exact(z, p, q, d):
    """Enclose z * (p + i*q)/d, d positive, rounding outwards."""
    a, b, c, e = z
    ap, bp = sorted((a*p, b*p))
    cq, eq = sorted((c*q, e*q))
    aq, bq = sorted((a*q, b*q))
    cp, ep = sorted((c*p, e*p))
    return ((ap-eq)//d, -(-(bp-cq)//d),
            (aq+cp)//d, -(-(bq+ep)//d))


def real_mul(a,b):
    v=[a[0]*b[0],a[0]*b[1],a[1]*b[0],a[1]*b[1]]
    return min(v),max(v)


def mul(a,b,S):
    ac=real_mul(a[:2],b[:2]); bd=real_mul(a[2:],b[2:])
    ad=real_mul(a[:2],b[2:]); bc=real_mul(a[2:],b[:2])
    return ((ac[0]-bd[1])//S,-(-(ac[1]-bd[0])//S),
            (ad[0]+bc[0])//S,-(-(ad[1]+bc[1])//S))


def conjugate(z):
    return z[0],z[1],-z[3],-z[2]


def abs2(z):
    def sq(lo,hi):
        return (0 if lo<=0<=hi else min(lo*lo,hi*hi),max(lo*lo,hi*hi))
    a=sq(*z[:2]);b=sq(*z[2:]);return a[0]+b[0],a[1]+b[1]


def normalize(z,S):
    lo,hi=abs2(z)
    if lo==0: raise ValueError('single-input return amplitude includes zero')
    rlo=math.isqrt(lo);rhi=math.isqrt(hi)+1
    if not rlo: raise ValueError('return amplitude too small')
    def div(a,b):
        terms=[(a*S,rlo),(a*S,rhi),(b*S,rlo),(b*S,rhi)]
        return min(n//d for n,d in terms),max(-(-n//d) for n,d in terms)
    return (*div(*z[:2]),*div(*z[2:]))


def propagate(segments,scale,bits=256,refinement=1):
    S=1<<bits;zero=(0,0,0,0);one=(S,S,0,0)
    y=[zero]*13;y[0]=one;y[4]=one
    # For T <= 40, every exact nominal component has modulus <=1 and every
    # derivative component <= T/2 <=20 (Duhamel + unitarity). Thus 64 bounds
    # the initial infinity norm at every substep, independently of intervals.
    # sum_{k=m+1} infinity (1/8)^k/k! <= 2/(8^(m+1)*(m+1)!).
    tail_den=8**(ORDER+1)*math.factorial(ORDER+1)
    tail=-(-(128*S)//tail_den)
    steps=0
    for dt,re,im in segments:
        subdivisions=max(1,-(-(16*dt)//scale))*refinement
        # -i h H: upper coupling h*(im-i*re)/2; reverse -h*(im+i*re)/2.
        p=dt*im;q=-dt*re;base=2*scale*scale*subdivisions
        for _ in range(subdivisions):
            term=y;acc=y.copy()
            for k in range(1,ORDER+1):
                d=base*k
                def f(z): return mul_exact(z,p,q,d)
                def g(z): return mul_exact(z,-p,q,d)
                u=term
                a=f(u[1]);b=g(u[0]);c=g(u[4])
                term=[a,b,f(add(u[3],u[1])),g(add(u[2],u[0])),
                      f(add(u[5],u[6])),c,c,
                      f(add(u[8],u[9],u[5])),g(add(u[7],u[4])),g(u[7]),
                      f(add(u[11],u[12],u[6])),g(u[10]),g(add(u[10],u[4]))]
                acc=[add(a,b) for a,b in zip(acc,term)]
            y=[(a-tail,b+tail,c-tail,d+tail) for a,b,c,d in acc]
            steps+=1
    return y,S,steps


def metrics(y,S):
    one=(S,S,0,0);z=normalize(y[0],S);z2=mul(z,z,S)
    single=sum(abs2(a)[1] for a in [add(y[0],neg(z)),y[1]])
    pair=sum(abs2(a)[1] for a in [add(y[4],z2),y[5],y[6]])
    derivative=max(sum(abs2(a)[1] for a in y[2:4]),
                   sum(abs2(a)[1] for a in y[7:10]),
                   sum(abs2(a)[1] for a in y[10:13]))
    overlap=add(one,mul_exact(mul(conjugate(z),y[0],S),2,0,1),
                neg(mul(conjugate(z2),y[4],S)))
    infidelity=max(0,16*S*S-abs2(overlap)[0])
    width=max(max(b-a,d-c) for a,b,c,d in y)
    return {'state_error2':max(single,pair),'derivative_error2':derivative,
            'infidelity_numerator':infidelity,'width':width}


def passes(m,S):
    return (m['state_error2']*10**10<=S*S and
            m['derivative_error2']*10**16<=S*S and
            m['infidelity_numerator']*10**10<=16*S*S and
            m['width']*10**12<=S)


def intersect(a,Sa,b,Sb):
    """Enclosures at both resolutions must intersect component by component."""
    return all(x[0]*Sb<=y[1]*Sa and y[0]*Sa<=x[1]*Sb and
               x[2]*Sb<=y[3]*Sa and y[2]*Sa<=x[3]*Sb for x,y in zip(a,b))
