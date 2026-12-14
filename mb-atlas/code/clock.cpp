// Independent fixed-step integrator. Each time step updates every non-input cell.
// Synaptic events are stored in a circular delay buffer. Units are ms, mV.
#include <cmath>
#include <vector>
#include <utility>
using namespace std;
extern "C" void clockref(int n,int ni,int ne,const int*e,const double*w,int nt,const int*starts,const int*input,double*out){
 const double x=exp(-0.1/20),y=exp(-0.1/5),g=(x-y)/3.;
 vector<vector<pair<int,double>>> a(n);
 for(int j=0;j<ne;++j) a[e[2*j]].push_back({e[2*j+1],.275*w[j]});
 for(int k=0;k<nt;k++){
  vector<double>v(n),c(n),buf(19*n);
  vector<int>lock(n,-1);
  vector<vector<int>>tr(10000);
  for(int j=starts[k];j<starts[k+1];j++)tr[input[2*j]].push_back(input[2*j+1]);
  for(int t=0;t<10000;t++){
   int f=((t+18)%19)*n,cur=(t%19)*n;
   for(int i:tr[t])for(auto h:a[i])buf[f+h.first]+=h.second;
   for(int i=ni;i<n;i++){
    if(t>lock[i]){
     v[i]=x*v[i]+g*c[i];c[i]*=y;
     if(v[i]>=7.){
      auto z=out+2*(k*n+i);if(z[0]==0)z[1]=t*.1;
      z[0]++;v[i]=0;c[i]=0;lock[i]=t+22;
      for(auto h:a[i]) buf[f+h.first]+=h.second;
     }
    }
    c[i]+=buf[cur+i];buf[cur+i]=0;
   }
  }
 }
}
