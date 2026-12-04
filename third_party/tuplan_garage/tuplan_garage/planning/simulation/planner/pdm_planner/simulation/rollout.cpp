#include <algorithm>
#include <cmath>

// The caller supplies dense float64 candidate-major arrays with 11 state fields.
enum State { X,Y,Yaw,Vx,Vy,Ax,Ay,Steer,Rate,Omega,Alpha,Width };
enum Param { Dt, ModelDt, TrackerBase, VehicleBase, StopSpeed, StopGain,
             LongQ, LongR, LatQ, HeadingQ, SteerQ, LatR, AccelTau, SteerTau, MaxSteer };
static double angle(double a) { return std::atan2(std::sin(a),std::cos(a)); }

extern "C" void rollout(const double* ref,const double* velocity,const double* curvature,
                        double* output,int count,int poses,int profile_size,int horizon,const double* p) {
    const double dt=p[Dt], h=p[ModelDt], lookahead=horizon*dt;
    const double gain=(-1/(lookahead*p[LongQ]*lookahead+p[LongR]))*lookahead*p[LongQ];
    const double pi=std::acos(-1.);
    for (int i=0;i<count;++i) {
        for (int t=0;t<poses-1;++t) {
            const double* target=ref+(i*poses+t)*Width;
            double* s=output+(i*poses+t)*Width;
            double* n=s+Width;
            const int end=std::min(t+horizon,profile_size-1);
            double v=s[Vx], goal=velocity[i*profile_size+end];
            double accel=-p[StopGain]*(v-goal), rate=0;
            if (!(v<=p[StopSpeed] && goal<=p[StopSpeed])) {
                accel=gain*(v-goal);
                double xy=0,xs=0,ys=0,bx=0,by=0,bs=0,gx=0,gy=0,increment=0;
                for (int k=0;k<horizon;++k) {
                    double vk=v+increment, a=vk*dt, b=a/p[TrackerBase];
                    xs+=a*ys; xy+=a; ys+=b;
                    bx+=a*by; by+=b*bs; bs+=dt;
                    gx+=a*gy;
                    gy+=-vk*curvature[i*profile_size+std::min(t+k,end)]*dt;
                    increment+=accel*dt;
                }
                double heading=angle(s[Yaw]-target[Yaw]);
                double lateral=-(s[X]-target[X])*std::sin(target[Yaw])+(s[Y]-target[Y])*std::cos(target[Yaw]);
                double ex=(lateral+xy*heading+xs*s[Steer])+gx;
                double ey=angle((heading+ys*s[Steer])+gy);
                double qx=bx*p[LatQ], qy=by*p[HeadingQ], qs=bs*p[SteerQ];
                rate=(-1/(qx*bx+qy*by+qs*bs+p[LatR]))*(qx*ex+qy*ey+qs*angle(s[Steer]));
            }
            n[Ax]=h/(h+p[AccelTau])*(accel-s[Ax])+s[Ax];
            double desired=h*rate+s[Steer];
            double filtered=h/(h+p[SteerTau])*(desired-s[Steer])+s[Steer];
            n[Rate]=(filtered-s[Steer])/h;
            n[X]=s[X]+(v*std::cos(s[Yaw]))*h;
            n[Y]=s[Y]+(v*std::sin(s[Yaw]))*h;
            double yaw=s[Yaw]+(v*std::tan(s[Steer])/p[VehicleBase])*h;
            double wrapped=std::fmod(yaw+pi,2*pi);
            n[Yaw]=(wrapped<0 ? wrapped+2*pi : wrapped)-pi;
            n[Vx]=v+n[Ax]*h; n[Vy]=0; n[Ay]=0;
            n[Steer]=std::clamp(s[Steer]+n[Rate]*h,-p[MaxSteer],p[MaxSteer]);
            n[Omega]=n[Vx]*std::tan(n[Steer])/p[VehicleBase];
            n[Alpha]=(n[Omega]-s[Omega])/h;
        }
    }
}
