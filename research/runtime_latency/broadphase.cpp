#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

// Closed-interval disjointness is sufficient to reject two polygons. Keep
// touching boxes and non-finite coordinates for the original GEOS predicate.
extern "C" void possible(const double* corners, const double* boxes,
                         int candidates, int times, int objects, int resolution,
                         unsigned char* mask) {
    constexpr int offsets[] = {0, 3, 6, 9};
    for (int c=0; c<candidates; ++c) {
        for (int t=0; t<times; ++t) {
            for (int k=0; k<4; ++k) {
                const int idx=(c*times+t)*4+k;
                const double* xy=corners+idx*10;
                double x0=xy[0], x1=x0, y0=xy[1], y1=y0;
                bool bad=false;
                for (int j=0; j<5; ++j) {
                    const double x=xy[2*j], y=xy[2*j+1];
                    bad |= !std::isfinite(x) || !std::isfinite(y);
                    x0=std::min(x0,x); x1=std::max(x1,x);
                    y0=std::min(y0,y); y1=std::max(y1,y);
                }
                const double* frame=boxes+4*objects*((t+offsets[k])/resolution);
                bool hit=bad;
                for (int j=0; j<objects && !hit; ++j) {
                    const double* b=frame+4*j;
                    hit=!(x1<b[0] || y1<b[1] || x0>b[2] || y0>b[3]);
                }
                mask[idx]=hit;
            }
        }
    }
}
