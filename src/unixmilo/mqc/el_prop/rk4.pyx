import numpy as np
cimport numpy as np
from cpython.mem cimport PyMem_Malloc, PyMem_Realloc, PyMem_Free
from cython.cimports.libc.math import sqrt

cdef cdot(
    int nst,
    double *e,
    double **dv,
    double **h,
    double complex *c,
    double complex *c_dot
):
    cdef double complex *na_term = <double complex *> PyMem_Malloc(nst * sizeof(double complex))
    cdef double complex *so_term = <double complex *> PyMem_Malloc(nst * sizeof(double complex))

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


cdef rhodot(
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


cdef rk4(
    int nst,
    int nesteps,
    double dt,
    char *elec_object,
    double *energy,
    double *energy_old,
    double **nacme,
    double **nacme_old,
    double **socme,
    double **socme_old,
    double complex *coef,
    double complex **rho,
):
    """Interface routine for propagation scheme in rk4 propagator"""
    if elec_object == b"coefficient":
        rk4_coef(
            nst,
            nesteps,
            dt,
            energy,
            energy_old,
            nacme,
            nacme_old,
            socme,
            socme_old,
            coef,
        )
        
    elif elec_object == b"density":
        rk4_rho(
            nst,
            nesteps,
            dt,
            energy,
            energy_old,
            nacme,
            nacme_old,
            socme,
            socme_old,
            rho
        )
    
    else:
        raise NotImplementedError
    



# Routine for coefficient propagation scheme in rk4 propagator
cdef rk4_coef(
    int nst,
    int nesteps,
    double dt,
    double *energy,
    double *energy_old,
    double **nacme,
    double **nacme_old,
    double **socme,
    double **socme_old,
    double complex *coef
):

    cdef double complex *k1 = <double complex *> PyMem_Malloc(nst * sizeof(double complex))
    cdef double complex *k2 = <double complex *> PyMem_Malloc(nst * sizeof(double complex))
    cdef double complex *k3 = <double complex *> PyMem_Malloc(nst * sizeof(double complex))
    cdef double complex *k4 = <double complex *> PyMem_Malloc(nst * sizeof(double complex))
    cdef double complex *kfunction = <double complex *> PyMem_Malloc(nst * sizeof(double complex))
    cdef double complex *variation = <double complex *> PyMem_Malloc(nst * sizeof(double complex))
    cdef double complex *c_dot = <double complex *> PyMem_Malloc(nst * sizeof(double complex))
    cdef double complex *coef_new = <double complex *> PyMem_Malloc(nst * sizeof(double complex))
    cdef double *eenergy = <double *> PyMem_Malloc(nst * sizeof(double))
#    cdef double *na_term = PyMem_Malloc(nst * sizeof(double))
    cdef double **dv = <double **> PyMem_Malloc(nst * sizeof(double*))
    cdef double **h = <double **> PyMem_Malloc(nst * sizeof(double*))

    cdef int i, j, iestep
    cdef double frac, edt
    cdef double complex norm

    for i in range(0, nst):
        dv[i] = <double *> PyMem_Malloc(nst * sizeof(double))
        h[i] = <double *> PyMem_Malloc(nst * sizeof(double))
    

    frac = 1.0 / float(nesteps)
    edt = dt * frac
  
    for iestep in range(0, nesteps):
        # Interpolate energy, NACME, and SOCME terms between time t and t + dt
        for i in range(0, nst):
            eenergy[i] = energy_old[i] + (energy[i] - energy_old[i]) * float(iestep) * frac
            for j in range(0, nst):
                dv[i][j] = nacme_old[i][j] + (nacme[i][j] - nacme_old[i][j]) * float(iestep) * frac
                h[i][j] = socme_old[i][j] + (socme[i][j] - socme_old[i][j]) * float(iestep) * frac
            
        

        # Calculate k1
        cdot(nst, eenergy, dv, h, coef, c_dot)

        for i in range(0, nst):
            k1[i] = edt * c_dot[i]
            kfunction[i] = 0.5 * k1[i]
            coef_new[i] = coef[i] + kfunction[i]
        

        # Calculate k2
        cdot(nst, eenergy, dv, h, coef_new, c_dot)

        for i in range(0, nst):
            k2[i] = edt * c_dot[i]
            kfunction[i] = 0.5 * (-1.0 + sqrt(2.0)) * k1[i] + (1.0 - 0.5 * sqrt(2.0)) * k2[i]
            coef_new[i] = coef[i] + kfunction[i]
        

        # Calculate k3
        cdot(nst, eenergy, dv, h, coef_new, c_dot)

        for i in range(0, nst):
            k3[i] = edt * c_dot[i]
            kfunction[i] = -0.5 * sqrt(2.0) * k2[i] + (1.0 + 0.5 * sqrt(2.0)) * k3[i]
            coef_new[i] = coef[i] + kfunction[i]
        

        # Calculate k4
        cdot(nst, eenergy, dv, h, coef_new, c_dot)

        for i in range(0, nst):
            k4[i] = edt * c_dot[i]
            variation[i] = (k1[i] + (2.0 - sqrt(2.0)) * k2[i] + (2.0 + sqrt(2.0)) * k3[i] + k4[i]) / 6.0
            coef_new[i] = coef[i] + variation[i]
        

        # TODO : Is this part necessary?
        # Renormalize the coefficients
        norm = 0.0
        for i in range(0, nst):
            norm += coef_new[i] ** 2
        for i in range(0, nst):
            coef[i] = coef_new[i] / complex(sqrt(np.real(norm)))


    

    
    # for(ist = 0 ist < nst ist++){
    #     na_term[ist] = 0.0
    #     for(jst = 0 jst < nst jst++){
    #         if(jst != ist){
    #             na_term[ist] -= dv[ist][jst] * coef[jst]
    #         }
    #     }
    #     printf("RHODOT_NAC %d %f\n",ist+1,2.0*creal(conj(coef[ist])) * na_term[ist])
    # }
    # printf("RK4_COEF : NORM = %15.8f\n", creal(norm))
    

    for i in range(0, nst):
        PyMem_Free(dv[i])
        PyMem_Free(h[i])
    

    PyMem_Free(k1)
    PyMem_Free(k2)
    PyMem_Free(k3)
    PyMem_Free(k4)
    PyMem_Free(kfunction)
    PyMem_Free(variation)
    PyMem_Free(c_dot)
    PyMem_Free(coef_new)
    PyMem_Free(eenergy)
#    PyMem_Free(na_term)
    PyMem_Free(dv)
    PyMem_Free(h)


# Routine for density propagation scheme in rk4 propagator
cdef rk4_rho(
    int nst,
    int nesteps,
    double dt,
    double *energy,
    double *energy_old,
    double **nacme,
    double **nacme_old,
    double **socme,
    double **socme_old,
    double complex **rho
):

    cdef double complex **k1 = <double complex **> PyMem_Malloc(nst * sizeof(double complex*))
    cdef double complex **k2 = <double complex **> PyMem_Malloc(nst * sizeof(double complex*))
    cdef double complex **k3 = <double complex **> PyMem_Malloc(nst * sizeof(double complex*))
    cdef double complex **k4 = <double complex **> PyMem_Malloc(nst * sizeof(double complex*))
    cdef double complex **kfunction = <double complex **> PyMem_Malloc(nst * sizeof(double complex*))
    cdef double complex **variation = <double complex **> PyMem_Malloc(nst * sizeof(double complex*))
    cdef double complex **rho_dot = <double complex **> PyMem_Malloc(nst * sizeof(double complex*))
    cdef double complex **rho_new = <double complex **> PyMem_Malloc(nst * sizeof(double complex*))
    cdef double *eenergy = <double *> PyMem_Malloc(nst * sizeof(double))
#    cdef double *na_term = PyMem_Malloc(nst * sizeof(double))
    cdef double **dv = <double **> PyMem_Malloc(nst * sizeof(double*))
    cdef double **h = <double **> PyMem_Malloc(nst * sizeof(double*))

    cdef int i, j, iestep
    cdef double frac, edt

    for i in range(0, nst):
        k1[i] = <double complex *> PyMem_Malloc(nst * sizeof(double complex))
        k2[i] = <double complex *> PyMem_Malloc(nst * sizeof(double complex))
        k3[i] = <double complex *> PyMem_Malloc(nst * sizeof(double complex))
        k4[i] = <double complex *> PyMem_Malloc(nst * sizeof(double complex))
        kfunction[i] = <double complex *> PyMem_Malloc(nst * sizeof(double complex))
        variation[i] = <double complex *> PyMem_Malloc(nst * sizeof(double complex))
        rho_dot[i] = <double complex *> PyMem_Malloc(nst * sizeof(double complex))
        rho_new[i] = <double complex *> PyMem_Malloc(nst * sizeof(double complex))
        dv[i] = <double *> PyMem_Malloc(nst * sizeof(double))
        h[i] = <double *> PyMem_Malloc(nst * sizeof(double))
    

    frac = 1.0 / float(nesteps)
    edt = dt * frac


    # for i in range(0, nst):
    #     printf("state: %i energy: %.5f old energy: %.5f\n", i, energy[i], energy_old[i])
    # }


    for iestep in range(0, nesteps):
        # Interpolate energy and NACME terms between time t and t + dt
        for i in range(0, nst):
            eenergy[i] = energy_old[i] + (energy[i] - energy_old[i]) * float(iestep) * frac
            for j in range(0, nst):
                dv[i][j] = nacme_old[i][j] + (nacme[i][j] - nacme_old[i][j]) \
                    * float(iestep) * frac
                h[i][j] = socme_old[i][j] + (socme[i][j] - socme_old[i][j]) \
                    * float(iestep) * frac
            
        

        # Calculate k1
        rhodot(nst, eenergy, dv, h, rho, rho_dot)

        for i in range(0, nst):
            for j in range(0, nst):
                k1[i][j] = edt * rho_dot[i][j]
                kfunction[i][j] = 0.5 * k1[i][j]
                rho_new[i][j] = rho[i][j] + kfunction[i][j]
            
        

        # Calculate k2
        rhodot(nst, eenergy, dv, h, rho_new, rho_dot)

        for i in range(0, nst):
            for j in range(0, nst):
                k2[i][j] = edt * rho_dot[i][j]
                kfunction[i][j] = 0.5 * (- 1.0 + sqrt(2.0)) * k1[i][j] \
                    + (1.0 - 0.5 * sqrt(2.0)) * k2[i][j]
                rho_new[i][j] = rho[i][j] + kfunction[i][j]
            
        

        # Calculate k3
        rhodot(nst, eenergy, dv, h, rho_new, rho_dot)

        for i in range(0, nst):
            for j in range(0, nst):
                k3[i][j] = edt * rho_dot[i][j]
                kfunction[i][j] = - 0.5 * sqrt(2.0) * k2[i][j] \
                    + (1.0 + 0.5 * sqrt(2.0)) * k3[i][j]
                rho_new[i][j] = rho[i][j] + kfunction[i][j]
            
        

        # Calculate k4
        rhodot(nst, eenergy, dv, h, rho_new, rho_dot)

        for i in range(0, nst):
            for j in range(0, nst):
                k4[i][j] = edt * rho_dot[i][j]
                variation[i][j] = (k1[i][j] + (2.0 - sqrt(2.0)) * k2[i][j]
                    + (2.0 + sqrt(2.0)) * k3[i][j] + k4[i][j]) / 6.0
                rho[i][j] += variation[i][j]


    

    # for(ist = 0 ist < nst ist++){
    #     na_term[ist] = 0.0
    #     for(jst = 0 jst < nst jst++){
    #         if(jst != ist){
    #             na_term[ist] -= 2.0 * dv[ist][jst] * creal(rho[ist][jst])
    #         }
    #     }
    #     printf("RHODOT_NAC %d %f\n",ist+1, na_term[ist])
    # }
    # norm = 0.0
    # for(ist = 0 ist < nst ist++){
    #     norm += creal(rho[ist][ist])
    # }
    # printf("RK4_COEF : NORM = %15.8f\n", norm)

    for i in range(0, nst):
        PyMem_Free(k1[i])
        PyMem_Free(k2[i])
        PyMem_Free(k3[i])
        PyMem_Free(k4[i])
        PyMem_Free(kfunction[i])
        PyMem_Free(variation[i])
        PyMem_Free(rho_dot[i])
        PyMem_Free(rho_new[i])
        PyMem_Free(dv[i])
        PyMem_Free(h[i])
    

    PyMem_Free(k1)
    PyMem_Free(k2)
    PyMem_Free(k3)
    PyMem_Free(k4)
    PyMem_Free(kfunction)
    PyMem_Free(variation)
    PyMem_Free(rho_dot)
    PyMem_Free(rho_new)
    PyMem_Free(eenergy)
#    PyMem_Free(na_term)
    PyMem_Free(dv)
    PyMem_Free(h)

