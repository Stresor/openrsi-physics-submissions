/* p44fast.c — native fused kernel for OpenRSI P44 (rydberg-robust-cz).
 *
 * Mirrors sim.py exactly:
 *   A(Om) = Om*B1 + conj(Om)*B2,  B1 = -0.5i*P, B2 = -0.5i*Q  (22-nnz sparse)
 *   M_k = expm(A(Om_k) * d_k),  y_{k+1} = M_k y_k
 *   cost/residuals as in sim.cost (weights w_state, w_D, w_fid)
 *   G via central FD (h=1e-6), adjoint backward pass with Frechet derivative
 *   computed through the S_j = Ad*S_{j-1} + C*Ad^{j-1} recurrence (matvec-only).
 *
 * Exported (PD parameterisation Om_k = exp(i*phi_k)):
 *   fg_pd(Jout, grad[2N], phi[N], s[N], N, T, w_state, w_D, w_fid)
 *     grad = [gphi(N) (durs fixed), gdt(N) (oms fixed)]  — same partials as
 *     sim.grad_phi / sim.grad_durs, so the softmax chain rule of push3.fg_pd
 *     applies verbatim.
 *
 *   expm_test(Xcoef, pos, out169) — exposed for validation only.
 *
 * Thread-safe: no mutable global state; all buffers malloc'd per call.
 * Build: python -m ziglang cc -O3 -march=native -shared p44fast.c -o p44fast.dll
 */
#include <math.h>
#include <complex.h>
#include <stdlib.h>
#include <string.h>

#define DIM 13
#define NNZ 22
#define JCAP 96

typedef _Complex double cd;

/* sparse pattern: P-positions then Q-positions (disjoint), from sim.py */
static const int POS[NNZ] = {
    0*DIM+1, 2*DIM+1, 2*DIM+3, 4*DIM+5, 4*DIM+6, 7*DIM+5,
    7*DIM+8, 7*DIM+9, 10*DIM+6, 10*DIM+11, 10*DIM+12,
    1*DIM+0, 3*DIM+0, 3*DIM+2, 5*DIM+4, 6*DIM+4, 8*DIM+4,
    8*DIM+7, 9*DIM+7, 11*DIM+10, 12*DIM+4, 12*DIM+10
};
static const int IS_P[NNZ] = {1,1,1,1,1,1,1,1,1,1,1, 0,0,0,0,0,0,0,0,0,0,0};

/* ------------------------------------------------------------------ */
/* cost (mirror of sim.cost)                                          */
/* ------------------------------------------------------------------ */
static double cost13(const cd *Y, double ws, double wd, double wf)
{
    cd a = Y[0], b = Y[4];
    double aa = cabs(a);
    cd z = (aa > 1e-14) ? a / aa : (cd){1.0, 0.0};
    cd t1 = a - z;
    cd t2 = b + z * z;
    double res_state = cabs(t1)*cabs(t1) + cabs(Y[1])*cabs(Y[1])
                    + cabs(t2)*cabs(t2) + cabs(Y[5])*cabs(Y[5])
                    + cabs(Y[6])*cabs(Y[6]);
    double res_deriv = 0.0;
    static const int dix[8] = {2,3,7,8,9,10,11,12};
    for (int i = 0; i < 8; i++) res_deriv += cabs(Y[dix[i]]) * cabs(Y[dix[i]]);
    double J = ws * res_state + wd * res_deriv;
    if (wf != 0.0) {
        cd O = 1.0 + 2.0 * conj(z) * a - conj(z) * conj(z) * b;
        double q = 16.0 - cabs(O) * cabs(O);
        if (q < 0.0) q = 0.0;
        J += wf * q * q;
    }
    return J;
}

/* G via central FD, bit-for-bit the same scheme as sim.grad_cost_Y */
static void grad_fd(const cd *Y, double ws, double wd, double wf, cd *G)
{
    const double h = 1e-6;
    cd Yp[DIM], Ym[DIM];
    for (int i = 0; i < DIM; i++) {
        G[i] = 0.0;
        for (int d = 0; d < 2; d++) {
            cd dir = (d == 0) ? (cd){1.0, 0.0} : (cd){0.0, 1.0};
            memcpy(Yp, Y, sizeof(Yp));
            memcpy(Ym, Y, sizeof(Ym));
            Yp[i] += dir * h;
            Ym[i] -= dir * h;
            double dv = (cost13(Yp, ws, wd, wf) - cost13(Ym, ws, wd, wf))
                        / (2.0 * h);
            G[i] += (d == 0) ? (cd){dv / 2.0, 0.0}
                             : (cd){0.0, dv / 2.0};
        }
    }
}

/* ------------------------------------------------------------------ */
/* expm of the 22-nnz generator X (= A(Om)*d), scaling & squaring +   */
/* Taylor series. Xcoef holds the 22 complex values; out is dense 13x13 */
/* ------------------------------------------------------------------ */
static void expm_nnz(cd *Xcoef, cd *out)
{
    cd X[DIM * DIM];
    memset(X, 0, sizeof(X));
    for (int p = 0; p < NNZ; p++) X[POS[p]] = Xcoef[p];

    /* infinity norm */
    double nrm = 0.0;
    for (int i = 0; i < DIM; i++) {
        double rs = 0.0;
        for (int j = 0; j < DIM; j++) rs += cabs(X[i*DIM+j]);
        if (rs > nrm) nrm = rs;
    }
    int sq = 0;
    while (nrm > 0.25) {
        for (int p = 0; p < NNZ; p++) Xcoef[p] = Xcoef[p] * 0.5;
        for (int p = 0; p < NNZ; p++) X[POS[p]] = Xcoef[p];
        nrm *= 0.5;
        sq++;
    }

    /* Taylor: R = I + X + X^2/2! + ... ; P <- P*X (dense * sparse) */
    cd R[DIM * DIM], P[DIM * DIM], Pn[DIM * DIM];
    memset(R, 0, sizeof(R));
    memset(P, 0, sizeof(P));
    for (int i = 0; i < DIM; i++) R[i*DIM+i] = 1.0;
    for (int i = 0; i < DIM; i++) P[i*DIM+i] = 1.0;

    double invf = 1.0;             /* 1/j! */
    for (int j = 1; j <= 64; j++) {
        /* Pn = P * X  (X sparse: column updates, Pn starts at zero) */
        memset(Pn, 0, sizeof(Pn));
        for (int p = 0; p < NNZ; p++) {
            cd val = X[POS[p]];
            if (val == 0.0) continue;
            int r = POS[p] / DIM, c = POS[p] % DIM;
            for (int i = 0; i < DIM; i++) Pn[i*DIM+c] += val * P[i*DIM+r];
        }
        memcpy(P, Pn, sizeof(P));
        invf /= (double)j;
        cd *Pj = P;
        double mx = 0.0;
        for (int t = 0; t < DIM * DIM; t++) {
            double m = cabs(Pj[t]) * invf;
            if (m > mx) mx = m;
            R[t] += Pj[t] * invf;
        }
        if (mx < 1e-18) break;
    }

    /* squaring */
    for (int s = 0; s < sq; s++) {
        cd Tmp[DIM * DIM];
        for (int i = 0; i < DIM; i++)
            for (int j = 0; j < DIM; j++) {
                cd acc = 0.0;
                for (int k = 0; k < DIM; k++) acc += R[i*DIM+k] * R[k*DIM+j];
                Tmp[i*DIM+j] = acc;
            }
        memcpy(R, Tmp, sizeof(R));
    }
    memcpy(out, R, sizeof(cd) * DIM * DIM);
}

/* dense matvec y = X * v using the 22-nnz coefficients */
static void matvec_nnz(const cd *coef, const cd *v, cd *y)
{
    cd out[DIM];
    memset(out, 0, sizeof(out));
    for (int p = 0; p < NNZ; p++) {
        int pos = POS[p];
        out[pos / DIM] += coef[p] * v[pos % DIM];
    }
    memcpy(y, out, sizeof(out));
}

/* ------------------------------------------------------------------ */
/* Frechet scalar sigma = Re[ conj(mu)^T * D_C v ],  D_C = d/dt       */
/* exp(Ad + t C)|_{t=0}, via S_j = Ad*S_{j-1} + C*Ad^{j-1}, j>=1.     */
/* Ad and C both given by their 22-nnz coefficient arrays.            */
/* ------------------------------------------------------------------ */
static double frechet_sigma(const cd *Xcoef, const cd *Ccoef,
                            const cd *v, const cd *mu)
{
    /* term bound: |S_j v| <= j * ||X||^{j-1} * maxcol-ish * |v|; use a
       safe row-sum bound for X and C */
    double ax = 0.0;
    for (int p = 0; p < NNZ; p++) ax += cabs(Xcoef[p]);
    double cx = 0.0;
    for (int p = 0; p < NNZ; p++) cx += cabs(Ccoef[p]);
    int jmax = 1;
    {
        double xp = 1.0, fac = 1.0;
        for (int j = 1; j <= JCAP; j++) {
            xp *= ax; fac *= (double)j;
            if (j >= 2 && cx * xp * (double)j / fac < 1e-19) { jmax = j; break; }
            if (j == JCAP) jmax = JCAP;
        }
    }

    cd f[JCAP + 1][DIM];      /* f[i] = X^i v          */
    cd g[JCAP][DIM];          /* g[i] = C X^i v        */
    cd *h = (cd *)malloc(sizeof(cd) * (size_t)jmax * jmax * DIM);
    if (!h) return 0.0 / 0.0;

    for (int i = 0; i < DIM; i++) { f[0][i] = v[i]; }
    for (int i = 0; i < jmax; i++) matvec_nnz(Xcoef, f[i], f[i + 1]);
    for (int i = 0; i < jmax; i++) matvec_nnz(Ccoef, f[i], g[i]);
    for (int i = 0; i < jmax; i++)
        for (int m = 0; m + i < jmax; m++)
            memcpy(&h[((size_t)m * jmax + i) * DIM], &g[i][0],
                   sizeof(cd) * DIM);
    for (int m = 1; m < jmax; m++)
        for (int i = 0; m + i < jmax; i++)
            matvec_nnz(Xcoef, &h[((size_t)(m-1) * jmax + i) * DIM],
                       &h[((size_t)m * jmax + i) * DIM]);

    double sigma = 0.0;
    double invf = 1.0;
    for (int j = 1; j <= jmax; j++) {
        invf /= (double)j;
        cd Sjv[DIM];
        memset(Sjv, 0, sizeof(Sjv));
        for (int i = 0; i < j; i++) {
            const cd *hp = &h[((size_t)(j-1-i) * jmax + i) * DIM];
            for (int r = 0; r < DIM; r++) Sjv[r] += hp[r];
        }
        cd acc = 0.0;
        for (int r = 0; r < DIM; r++) acc += conj(mu[r]) * Sjv[r];
        double term = creal(acc) * invf;
        sigma += term;
        /* NOTE: no early break!  A and Cphi anticommute, so every even S_j
           vanishes identically and odd ones carry the whole correction;
           breaking on a small partial sum would truncate the series.  The
           jmax bound above already guarantees all remaining terms < ~1e-19. */
    }
    free(h);
    return sigma;
}

/* debug: frechet_sigma on raw interleaved-double inputs */
__declspec(dllexport) double frechet_test(const double *Xi, const double *Ci,
                                          const double *vi, const double *mui)
{
    cd Xc[NNZ], Cc[NNZ], v[DIM], mu[DIM];
    for (int p = 0; p < NNZ; p++) Xc[p] = Xi[2*p] + I * Xi[2*p+1];
    for (int p = 0; p < NNZ; p++) Cc[p] = Ci[2*p] + I * Ci[2*p+1];
    for (int r = 0; r < DIM; r++) {
        v[r] = vi[2*r] + I * vi[2*r+1];
        mu[r] = mui[2*r] + I * mui[2*r+1];
    }
    return frechet_sigma(Xc, Cc, v, mu);
}

/* ------------------------------------------------------------------ */
/* main fused entry: PD parameterisation                              */
/* ------------------------------------------------------------------ */
__declspec(dllexport) void fg_pd(
        double *Jout, double *grad,
        const double *phi, const double *s,
        int N, double T, double ws, double wd, double wf)
{
    /* softmax durations */
    double smax = s[0];
    for (int k = 1; k < N; k++) if (s[k] > smax) smax = s[k];
    double *durs = (double *)malloc(sizeof(double) * N);
    if (!durs) {   /* memory pressure: return NaN instead of writing through NULL */
        *Jout = NAN; memset(grad, 0, 2 * (size_t)N * sizeof(double)); return;
    }
    double esum = 0.0;
    for (int k = 0; k < N; k++) { esum += exp(s[k] - smax); }
    for (int k = 0; k < N; k++) durs[k] = T * exp(s[k] - smax) / esum;

    cd *Ys = (cd *)malloc(sizeof(cd) * (N + 1) * DIM);
    cd *Ms = (cd *)malloc(sizeof(cd) * (size_t)N * DIM * DIM);
    if (!Ys || !Ms) {
        *Jout = NAN; memset(grad, 0, 2 * (size_t)N * sizeof(double));
        free(durs); free(Ys); free(Ms);
        return;
    }

    cd y[DIM];
    memset(y, 0, sizeof(y));
    y[0] = 1.0; y[4] = 1.0;
    memcpy(Ys, y, sizeof(y));

    cd Xcoef[NNZ], M[DIM * DIM];
    for (int k = 0; k < N; k++) {
        double om_re = cos(phi[k]), om_im = sin(phi[k]);
        cd om = (cd){om_re, om_im};
        cd oc = conj(om);
        for (int p = 0; p < NNZ; p++)
            Xcoef[p] = (-0.5 * I) * durs[k] * (IS_P[p] ? om : oc);
        expm_nnz(Xcoef, M);
        memcpy(&Ms[(size_t)k * DIM * DIM], M, sizeof(M));
        cd yn[DIM];
        for (int i = 0; i < DIM; i++) {
            cd acc = 0.0;
            for (int j = 0; j < DIM; j++) acc += M[i*DIM+j] * y[j];
            yn[i] = acc;
        }
        memcpy(y, yn, sizeof(y));
        memcpy(&Ys[(size_t)(k + 1) * DIM], y, sizeof(y));
    }

    double J = cost13(&Ys[(size_t)N * DIM], ws, wd, wf);
    cd G[DIM];
    grad_fd(&Ys[(size_t)N * DIM], ws, wd, wf, G);

    /* backward adjoint */
    cd mu[DIM];
    memcpy(mu, G, sizeof(mu));
    for (int k = N - 1; k >= 0; k--) {
        const cd *yk1 = &Ys[(size_t)(k + 1) * DIM];
        const cd *yk = &Ys[(size_t)k * DIM];
        const cd *Mk = &Ms[(size_t)k * DIM * DIM];

        double om_re = cos(phi[k]), om_im = sin(phi[k]);
        cd om = (cd){om_re, om_im};
        cd oc = conj(om);
        double d = durs[k];

        /* Frechet direction Cphi = dA/dphi * d:
           P-pos: 0.5*om*d ; Q-pos: -0.5*conj(om)*d */
        cd Ccoef[NNZ], Acoef[NNZ], Xk[NNZ];
        for (int p = 0; p < NNZ; p++) {
            Ccoef[p] = IS_P[p] ? (0.5 * om * d) : (-0.5 * oc * d);
            Acoef[p] = (-0.5 * I) * (IS_P[p] ? om : oc);   /* A(om), no d */
            Xk[p] = (-0.5 * I) * d * (IS_P[p] ? om : oc); /* Ad_k */
        }
        double sig = frechet_sigma(Xk, Ccoef, yk, mu);
        grad[k] = 2.0 * creal(sig);

        /* gdt: dM/d(dt) v = A(om) * Y_{k+1} */
        cd Ay[DIM];
        matvec_nnz(Acoef, yk1, Ay);
        cd acc = 0.0;
        for (int r = 0; r < DIM; r++) acc += conj(mu[r]) * Ay[r];
        grad[N + k] = 2.0 * creal(acc);

        /* mu <- M_k^H mu */
        cd mun[DIM];
        for (int r = 0; r < DIM; r++) {
            cd a2 = 0.0;
            for (int c = 0; c < DIM; c++) a2 += conj(Mk[c*DIM+r]) * mu[c];
            mun[r] = a2;
        }
        memcpy(mu, mun, sizeof(mu));
    }

    /* softmax chain rule -> total gradient dJ/ds_k, matching push3.fg_pd:
       gs_k = durs_k * (gdt_k - c),  c = sum(durs * gdt) / T */
    double csum = 0.0;
    for (int k = 0; k < N; k++) csum += durs[k] * grad[N + k];
    csum /= T;
    for (int k = 0; k < N; k++) grad[N + k] = durs[k] * (grad[N + k] - csum);

    *Jout = J;
    free(durs); free(Ys); free(Ms);
}