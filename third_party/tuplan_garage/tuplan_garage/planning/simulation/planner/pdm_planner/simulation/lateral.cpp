#include <cstddef>

// Propagate the nonconstant entries of the upper triangular LQR dynamics.
extern "C" void lateral_recurrence(const double* velocity, const double* curvature,
        double* matrix, double* input, double* bias, std::size_t batch,
        std::size_t horizon, double dt, double wheelbase) {
    for (std::size_t i=0; i<batch; ++i) {
        double xy=0, xs=0, ys=0, bx=0, by=0, bs=0, gx=0, gy=0;
        for (std::size_t t=0; t<horizon; ++t) {
            const double v = velocity[i*horizon+t];
            const double a = v*dt, b = a/wheelbase;
            xs += a*ys;
            xy += a;
            ys += b;
            bx += a*by;
            by += b*bs;
            bs += dt;
            gx += a*gy;
            gy += -v*curvature[i*horizon+t]*dt;
        }
        double* m = matrix+i*9;
        m[0]=1; m[1]=xy; m[2]=xs;
        m[3]=0; m[4]=1; m[5]=ys;
        m[6]=0; m[7]=0; m[8]=1;
        input[3*i]=bx; input[3*i+1]=by; input[3*i+2]=bs;
        bias[3*i]=gx; bias[3*i+1]=gy; bias[3*i+2]=0;
    }
}
