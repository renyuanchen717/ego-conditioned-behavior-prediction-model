#include <algorithm>
#include <cmath>
#include <cstddef>
extern "C" void interpolate_se2(const double*, const double*, std::size_t,
                                const double*, std::size_t, double*);
// Rows in each input buffer refer to the same longitudinal policies. The
// step range ends before the next geometry-dependent leader update.
extern "C" void rollout_idm(double* motion, double* leaders, double* state,
        const double* parameters, const double* station, const double* path,
        std::size_t knots, std::size_t count, std::size_t ticks, std::size_t channels,
        std::size_t first, std::size_t last, double dt) {
    for (std::size_t row=0; row<count; ++row) {
        const double* p=parameters+5*row;
        for (std::size_t t=first; t<=last; ++t) {
            std::size_t idx=row*ticks+t;
            double* leader=leaders+3*idx;
            if (t!=first) std::copy_n(leader-3,3,leader);
            const double x=motion[2*idx-2], v=motion[2*idx-1];
            const double desired=p[1]+v*p[2]+v*(v-leader[1])/(2*std::sqrt(p[3]*p[4]));
            const double gap=std::max(leader[0]-x-leader[2],p[1]);
            const double ratio=desired/gap;
            const double accel=p[3]*(1-std::pow(v/p[0],10)-ratio*ratio);
            motion[2*idx]=x+dt*v;
            motion[2*idx+1]=v+dt*std::clamp(accel,-p[4],p[3]);
            interpolate_se2(station,path,knots,motion+2*idx,1,state+channels*idx);
        }
    }
}
