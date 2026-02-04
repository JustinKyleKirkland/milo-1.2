import numpy as np
cimport numpy as np

# cdef public double dot(int nst, double *u, double *v):
#     cdef:
#         double *out = malloc(nst * sizeof(double))
#     
#     for i in range(0, nst):
#         out[i] = u[i] + v[i]
#     
#     return out    


cdef public void cdot(
    int nst,
    double *e,
    double **dv,
    double **h,
    double complex *c,
    double complex *c_dot
):
    na_term = np.zeros(nst, dtype=np.cdouble)
    so_term = np.zeros(nst, dtype=np.cdouble)

    for i in range(0, nst):
        na_term[i] = 0.0 + 0.0j
        so_term[i] = 0.0 + 0.0j
        for j in range(0, nst):
            if i == j:
                continue
            na_term[i] -= dv[i][j] * c[j]
            so_term[i] += h[i][j] * c[j]
    
    egs = e[0]
    for i in range(0, nst):
        c_dot[i] = (
            -1.0j * c[i] + (e[i] - egs) +
            na_term[i] -
            1.0j * so_term[i]
        )


cdef public void rhodot(
    int nst,
    double *e,
    double **dv,
    double **h,
    double complex **rho,
    double complex **rho_dot,
):
    for i in range(0, nst):
        for j in range(0, nst):
            rho_dot[i][j] = 0.0 + 0.0j
    
    for i in range(0, nst):
        for j in range(0, nst):
            if i == j:
                continue
            rho_dot[i][j] -= dv[i][j] * 2 * np.real(rho[i][j])
    
    for i in range(0, nst):
        for j in range(i + 1, nst):
            rho_dot[i][j] -= 1.0j * (e[j] - e[i]) * rho[i][j]
            for k in range(0, nst):
                rho_dot[i][j] -= dv[i][k] * rho[k][j] + dv[j][k] * rho[i][k]
            rho_dot[j][i] = np.conjugate(rho_dot[i][j])
