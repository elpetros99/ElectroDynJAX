#include <math.h>

void generator_rhs(int n_gen, const double *x, const int *gen_buses,
                   const double *mag, const double *ang,
                   const double *Zinv, const double *D, const double *H,
                   const double *Xqd_diff, double omega_B, double *xdot) {
    for (int i = 0; i < n_gen; ++i) {
        int bus = gen_buses[i];
        double delta = x[5*i + 0];
        double omega = x[5*i + 1];
        double E_d = x[5*i + 2];
        double E_q = x[5*i + 3];
        double P_m = x[5*i + 4];
        double V = mag[bus];
        double theta = ang[bus];
        double v1 = E_d - V * sin(delta - theta);
        double v2 = E_q - V * cos(delta - theta);
        const double *Zi = &Zinv[4*i];
        double I_d = Zi[0]*v1 + Zi[1]*v2;
        double I_q = Zi[2]*v1 + Zi[3]*v2;
        double P_e = E_d*I_d + E_q*I_q + Xqd_diff[i]*I_d*I_q;
        double ddelta = omega;
        double domega = (omega_B/(2.0*H[i])) * (P_m - P_e - D[i]*omega);
        xdot[5*i + 0] = ddelta;
        xdot[5*i + 1] = domega;
        xdot[5*i + 2] = 0.0;
        xdot[5*i + 3] = 0.0;
        xdot[5*i + 4] = 0.0;
    }
}

void generator_currents(int n_gen, const double *x, const int *gen_buses,
                        const double *mag, const double *ang,
                        const double *Zinv, double *ic_r, double *ic_i, int nb) {
    (void)nb; /* nb is unused but kept for signature symmetry */
    for (int i = 0; i < n_gen; ++i) {
        int bus = gen_buses[i];
        double delta = x[5*i + 0];
        double E_d = x[5*i + 2];
        double E_q = x[5*i + 3];
        double V = mag[bus];
        double theta = ang[bus];
        double v1 = E_d - V * sin(delta - theta);
        double v2 = E_q - V * cos(delta - theta);
        const double *Zi = &Zinv[4*i];
        double I_d = Zi[0]*v1 + Zi[1]*v2;
        double I_q = Zi[2]*v1 + Zi[3]*v2;
        double gamma = delta - M_PI/2.0;
        double I_D = I_d * cos(gamma) - I_q * sin(gamma);
        double I_Q = I_d * sin(gamma) + I_q * cos(gamma);
        ic_r[bus] += I_D;
        ic_i[bus] += I_Q;
    }
}

