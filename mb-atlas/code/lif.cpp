// Event-driven solution of a leaky integrate-and-fire circuit sampled on a fixed clock.
// For each cell the exact free response is the difference of two exponentials.
// Only arrivals, actual threshold crossings and currently scheduled crossings are visited.
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <vector>
using namespace std;
struct Edge {int target;double weight;};
struct Event {int target,version; double strength;};
struct Neuron {double v=0,g=0; int t=0,version=0;};
extern "C" void run(int n,int n_inputs,int n_kc,int ne,const int* e,const double* w,
  int ntr,const int* starts,const int* inputs,const int* kcmask,int block,
  double dt,double tau,double syn,double amp,double delay,double vth,double refr,
  double *result){
 int duration=round(1000./dt), dead=round(refr/dt), lag=round(delay/dt);
 vector<vector<Edge>> fan(n);
 for(int i=0;i<ne;i++){
  int x=e[2*i],y=e[2*i+1];if((kcmask[x]&block) || (kcmask[y]&block))continue;
  fan[x].push_back({y,w[i]*amp});
 }
 vector<double> dec(duration+1),rise(duration+1),gs(duration+1);
 const double r=syn/(tau-syn);
 for(int t=0;t<=duration;t++){
    dec[t]=exp(-dt*t/tau);gs[t]=exp(-dt*t/syn);
    rise[t]=r*(dec[t]-gs[t]);
 }
 int peak=ceil(log(tau/syn)/(1./syn-1./tau)/dt);
 vector<vector<Event>> bucket(duration+1);
 vector<Neuron> nodes(n);
 for(int trial=0;trial<ntr;trial++){
    fill(nodes.begin(),nodes.end(),Neuron{});
    auto out=result+trial*3*n;
    for(int j=starts[trial];j<starts[trial+1];j++){
         int t=inputs[2*j]+lag,x=inputs[2*j+1];
         if(t<duration)for(auto f:fan[x])bucket[t].push_back({f.target,-1,f.weight});
    }
    for(int t=0;t<duration;t++){
      for(int pass=0;pass<2;pass++)for(auto ev:bucket[t]){if((ev.version<0)!=pass)continue;
        auto &s=nodes[ev.target]; int id=ev.target;
        if(ev.version>=0){
          if(s.version!=ev.version)continue;
          if(out[3*id]==0)out[3*id+1]=t*dt;
          out[3*id]++;
          s.g=0;s.v=0;s.t=t+dead;++s.version;
          if(t+lag<duration)for(auto f:fan[id])bucket[t+lag].push_back({f.target,-1,f.weight});
          continue;
        }
        // Arrivals update g even while v and g are held during refractoriness.
        out[3*id+2]+=ev.strength;
        int k=t-s.t;
        if(k>0){s.v=s.v*dec[k]+s.g*rise[k];s.g*=gs[k];s.t=t;}
        s.g+=ev.strength;s.version++;
        // If even the unattenuated old voltage plus the peak PSP is subthreshold, skip.
        if(s.v+s.g*max(rise[peak-1],rise[peak])<vth)continue;
        auto val=[&](int u){return s.v*dec[u]+s.g*rise[u];};
        int hi=min(peak,duration-1-s.t);
        if(hi<0)continue;
        if(val(hi)<vth){
          if(s.g<=s.v)hi=0;
          else{
            double z=log(tau/syn*s.g*r/(s.v+s.g*r))/(1./syn-1./tau)/dt;
            hi=min(hi,max(0,(int)round(z)));
            if(hi>0 && val(hi-1)>val(hi))hi--;
            if(hi<duration-s.t-1 && val(hi+1)>val(hi))hi++;
          }
          if(val(hi)<vth)continue;
        }
        int lo=0;
        while(lo<hi){int mid=(lo+hi)/2;if(val(mid)>=vth)hi=mid;else lo=mid+1;}
        // A crossing at t is handled immediately. A coincident new event cannot
        // retract a spike, but can change g if it precedes a reset on the clock.
        if(s.t+lo<=t){
          if(out[3*id]==0)out[3*id+1]=t*dt;
          out[3*id]++;s.g=0;s.v=0;s.t=t+dead;++s.version;
          if(t+lag<duration)for(auto f:fan[id])bucket[t+lag].push_back({f.target,-1,f.weight});
        }else bucket[s.t+lo].push_back({id,s.version,0});
      }
      bucket[t].clear();
    }
 }
}
