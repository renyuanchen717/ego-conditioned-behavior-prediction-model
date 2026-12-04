#include <algorithm>
#include <cmath>
#include <cstddef>
extern "C" void interpolate_se2(const double* station, const double* pose,
        std::size_t n, const double* query, std::size_t count, double* out) {
    for (std::size_t i=0; i<count; ++i) {
        const double v=query[i];
        const double s=std::isnan(v) ? v : std::min(std::max(v,1e-5),station[n-1]);
        std::size_t hi=std::lower_bound(station,station+n,s)-station;
        hi=std::min(std::max(hi,std::size_t(1)),n-1);
        const std::size_t lo=hi-1;
        const double interval=station[hi]-station[lo];
        for (std::size_t c=0; c<3; ++c) {
            const double slope=(pose[3*hi+c]-pose[3*lo+c])/interval;
            out[3*i+c]=slope*(s-station[lo])+pose[3*lo+c];
        }
    }
}
