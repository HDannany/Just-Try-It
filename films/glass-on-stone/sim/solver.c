/* Rigid bodies made of points, joined by bonds that break.
   Every shard is a rigid cluster of 1 mm-radius points. Contacts are springs (normal) with
   Coulomb friction; unloading is softer than loading by e^2, which gives the restitution e.
   Neighboring shards are joined by springs that break when they hold the fracture energy. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#define MAXT 16
typedef double d;

static void q2R(const d*q,d*R){d w=q[0],x=q[1],y=q[2],z=q[3];
 R[0]=1-2*(y*y+z*z);R[1]=2*(x*y-w*z);R[2]=2*(x*z+w*y);
 R[3]=2*(x*y+w*z);R[4]=1-2*(x*x+z*z);R[5]=2*(y*z-w*x);
 R[6]=2*(x*z-w*y);R[7]=2*(y*z+w*x);R[8]=1-2*(x*x+y*y);}
static void mv(const d*A,const d*x,d*y){for(int i=0;i<3;i++)y[i]=A[3*i]*x[0]+A[3*i+1]*x[1]+A[3*i+2]*x[2];}
static void mtv(const d*A,const d*x,d*y){for(int i=0;i<3;i++)y[i]=A[i]*x[0]+A[3+i]*x[1]+A[6+i]*x[2];}

/* contact between point a (body A) and point b (body B, or the floor if B<0) */
static inline void push(d*F,const d*X,int A,const d*pa,const d*f){
 d r0=pa[0]-X[3*A],r1=pa[1]-X[3*A+1],r2=pa[2]-X[3*A+2];d*q=F+6*A;
 q[0]+=f[0];q[1]+=f[1];q[2]+=f[2];
 q[3]+=r1*f[2]-r2*f[1];q[4]+=r2*f[0]-r0*f[2];q[5]+=r0*f[1]-r1*f[0];}

/* returns number of neighbor list rebuilds; stats: [max floor depth, max piece-piece depth, broken energy, vmax] */
int simulate(int nb,int np,int nl,const int*body,const d*loc,const d*rest,const d*mass,const d*Iinv,
  d*X,d*Q,d*V,d*W,const int*link,const d*lk,const d*lE,int*alive,
  d rad,d mu,d e,d g,d dt,long steps,long every,float*out,int*outbroken,d*stats,int threads)
{
 omp_set_num_threads(threads);
 d*P=malloc(24*np),*U=malloc(24*np),*L=malloc(24*nb),*R=malloc(72*nb),*F=calloc(6*nb*threads,8);
 d*minloc=calloc(nb,8);d*Pold=malloc(24*np);
 /* bonds of each point: glass that is still whole must not collide with itself, or it loses its ringing */
 int*lf=calloc(np+1,4),*ls=malloc(4*nl+4);for(int l=0;l<nl;l++)lf[link[2*l]+1]++;for(int i=0;i<np;i++)lf[i+1]+=lf[i];
 {int*c=malloc(4L*np+4);memcpy(c,lf,4*(size_t)np);for(int l=0;l<nl;l++)ls[c[link[2*l]]++]=l;free(c);}
 int cap=4000000;int*pb=malloc(4L*cap);int*pr=malloc(8L*cap);d*pd=malloc(8L*cap);int npair=0,rebuild=0;
 int H=1<<16;int*head=malloc(4*H),*next=malloc(4*np);
 d skin=1.0e-3,moved=1,e2=e*e,brokenE=0;int nbroken=0;
 d dmaxF[MAXT]={0},dmaxP[MAXT]={0},vm[MAXT]={0},bE[MAXT]={0};int nB[MAXT]={0};
 int*first=calloc(nb+1,4);
 for(int i=0;i<np;i++){first[body[i]+1]=i+1;d r=0;for(int k=0;k<3;k++)r+=loc[3*i+k]*loc[3*i+k];r=sqrt(r);if(r>minloc[body[i]])minloc[body[i]]=r;}
 for(int b=0;b<nb;b++){ /* L from W: solve through Iinv inverse (3x3) */
  q2R(Q+4*b,R+9*b);d wl[3];mtv(R+9*b,W+3*b,wl);const d*A=Iinv+9*b;
  d det=A[0]*(A[4]*A[8]-A[5]*A[7])-A[1]*(A[3]*A[8]-A[5]*A[6])+A[2]*(A[3]*A[7]-A[4]*A[6]);
  d I[9]={A[4]*A[8]-A[5]*A[7],A[2]*A[7]-A[1]*A[8],A[1]*A[5]-A[2]*A[4],
          A[5]*A[6]-A[3]*A[8],A[0]*A[8]-A[2]*A[6],A[2]*A[3]-A[0]*A[5],
          A[3]*A[7]-A[4]*A[6],A[1]*A[6]-A[0]*A[7],A[0]*A[4]-A[1]*A[3]};
  d ll[3];for(int i=0;i<9;i++)I[i]/=det;mv(I,wl,ll);mv(R+9*b,ll,L+3*b);}
 long outn=0;
 #pragma omp parallel
 {
 int T=omp_get_thread_num();d*f=F+6L*nb*T;
 for(long s=0;s<=steps;s++){
  #pragma omp for schedule(static)
  for(int b=0;b<nb;b++){
   q2R(Q+4*b,R+9*b);d ll[3],wl[3];mtv(R+9*b,L+3*b,ll);mv(Iinv+9*b,ll,wl);mv(R+9*b,wl,W+3*b);
   d*w=W+3*b,*v=V+3*b;
   d sp=sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2])+minloc[b]*sqrt(w[0]*w[0]+w[1]*w[1]+w[2]*w[2]);
   if(sp>vm[T])vm[T]=sp;
   for(int i=first[b];i<first[b+1];i++){d r[3];mv(R+9*b,loc+3*i,r);
    for(int k=0;k<3;k++)P[3*i+k]=X[3*b+k]+r[k];
    U[3*i]=v[0]+w[1]*r[2]-w[2]*r[1];U[3*i+1]=v[1]+w[2]*r[0]-w[0]*r[2];U[3*i+2]=v[2]+w[0]*r[1]-w[1]*r[0];}
  }
  #pragma omp single
  {
   d v=0;for(int t=0;t<threads;t++){if(vm[t]>v)v=vm[t];vm[t]=0;}
   if(v>stats[3])stats[3]=v;
   moved+=v*dt;
   if(moved>0.5*skin){ moved=0;rebuild++;npair=0;d c=2*rad+skin;memset(head,-1,4*H);
    #define HS(a,b,c) ((unsigned)((a)*73856093^(b)*19349663^(c)*83492791)&(H-1))
    for(int i=0;i<np;i++){int a=floor(P[3*i]/c),b=floor(P[3*i+1]/c),z=floor(P[3*i+2]/c);
     for(int x=-1;x<=1;x++)for(int y=-1;y<=1;y++)for(int w=-1;w<=1;w++){
      for(int j=head[HS(a+x,b+y,z+w)];j>=0;j=next[j])if(body[j]!=body[i]){
       if((int)floor(P[3*j]/c)!=a+x||(int)floor(P[3*j+1]/c)!=b+y||(int)floor(P[3*j+2]/c)!=z+w)continue;
       d dx=P[3*i]-P[3*j],dy=P[3*i+1]-P[3*j+1],dz=P[3*i+2]-P[3*j+2];
       if(dx*dx+dy*dy+dz*dz<c*c&&npair<cap){d q0=rest[3*i]-rest[3*j],q1=rest[3*i+1]-rest[3*j+1],q2=rest[3*i+2]-rest[3*j+2];
        d r0=sqrt(q0*q0+q1*q1+q2*q2);int lo=i<j?i:j,hi=i<j?j:i;pb[npair]=-1;
        for(int m=lf[lo];m<lf[lo+1];m++)if(link[2*ls[m]+1]==hi)pb[npair]=ls[m];
        pr[2*npair]=i;pr[2*npair+1]=j;pd[npair++]=r0<2*rad?r0:2*rad;}}}
     int h=HS(a,b,z);next[i]=head[h];head[h]=i;}
   }
   if(s%every==0){for(int b=0;b<nb;b++){float*o=out+7L*(outn*nb+b);for(int k=0;k<3;k++)o[k]=X[3*b+k];for(int k=0;k<4;k++)o[3+k]=Q[4*b+k];}
    int n=0;for(int t=0;t<threads;t++)n+=nB[t];outbroken[outn++]=n;}
  }
  /* bonds */
  #pragma omp for schedule(static) nowait
  for(int l=0;l<nl;l++)if(alive[l]){int i=link[2*l],j=link[2*l+1],A=body[i],B=body[j];
   /* both points carry the rest offset half and half, so the joint sits between them */
   d o[3]={rest[3*j]-rest[3*i],rest[3*j+1]-rest[3*i+1],rest[3*j+2]-rest[3*i+2]},oa[3],ob[3];
   mv(R+9*A,o,oa);mv(R+9*B,o,ob);d pa[3],pb[3],x[3],u[3],f1[3],f2[3],s2=0;
   const d*wa=W+3*A,*wb=W+3*B;
   for(int k=0;k<3;k++){oa[k]*=.5;ob[k]*=.5;pa[k]=P[3*i+k]+oa[k];pb[k]=P[3*j+k]-ob[k];x[k]=pb[k]-pa[k];s2+=x[k]*x[k];}
   if(0.5*lk[l]*s2>lE[l]){alive[l]=0;nB[T]++;bE[T]+=lE[l];continue;}
   d ua[3]={wa[1]*oa[2]-wa[2]*oa[1],wa[2]*oa[0]-wa[0]*oa[2],wa[0]*oa[1]-wa[1]*oa[0]};
   d ub[3]={wb[1]*ob[2]-wb[2]*ob[1],wb[2]*ob[0]-wb[0]*ob[2],wb[0]*ob[1]-wb[1]*ob[0]};
   d me=mass[A]*mass[B]/(mass[A]+mass[B]),c=0.01*sqrt(lk[l]*me);
   for(int k=0;k<3;k++){u[k]=U[3*j+k]-ub[k]-U[3*i+k]-ua[k];f1[k]=lk[l]*x[k]+c*u[k];f2[k]=-f1[k];}
   push(f,X,A,pa,f1);push(f,X,B,pb,f2);}
  /* piece against piece */
  #pragma omp for schedule(static) nowait
  for(int p=0;p<npair;p++){if(pb[p]>=0&&alive[pb[p]])continue;int i=pr[2*p],j=pr[2*p+1];d n[3],D=0;
   for(int k=0;k<3;k++){n[k]=P[3*i+k]-P[3*j+k];D+=n[k]*n[k];}
   if(D>=pd[p]*pd[p]||D<1e-18)continue;D=sqrt(D);d h=pd[p]-D;int A=body[i],B=body[j];
   if(h>dmaxP[T])dmaxP[T]=h;
   d me=mass[A]*mass[B]/(mass[A]+mass[B]),k0=0.01*me/(dt*dt);if(k0>3e5)k0=3e5;
   d u[3],vn=0;for(int k=0;k<3;k++){n[k]/=D;u[k]=U[3*i+k]-U[3*j+k];vn+=u[k]*n[k];}
   d fn=k0*h*(vn>0?e2:1),vt=0,t[3];for(int k=0;k<3;k++){t[k]=u[k]-vn*n[k];vt+=t[k]*t[k];}vt=sqrt(vt);
   d ft=0.02*me/dt;if(ft*vt>mu*fn)ft=mu*fn/(vt+1e-12);
   d f1[3],f2[3],m[3];for(int k=0;k<3;k++){f1[k]=fn*n[k]-ft*t[k];f2[k]=-f1[k];m[k]=.5*(P[3*i+k]+P[3*j+k]);}
   push(f,X,A,m,f1);push(f,X,B,m,f2);}
  /* floor */
  #pragma omp for schedule(static)
  for(int b=0;b<nb;b++){if(X[3*b+2]-minloc[b]>rad)continue;
   d k0=0.01*mass[b]/(dt*dt);if(k0>3e5)k0=3e5;
   for(int i=first[b];i<first[b+1];i++){d h=rad-P[3*i+2];if(h<=0)continue;if(h>dmaxF[T])dmaxF[T]=h;
    d*u=U+3*i,fn=k0*h*(u[2]>0?e2:1),vt=sqrt(u[0]*u[0]+u[1]*u[1]),ft=0.02*mass[b]/dt;
    if(ft*vt>mu*fn)ft=mu*fn/(vt+1e-12);
    d f1[3]={-ft*u[0],-ft*u[1],fn},m[3]={P[3*i],P[3*i+1],0};push(f,X,b,m,f1);}}
  #pragma omp for schedule(static)
  for(int b=0;b<nb;b++){d a[6]={0};for(int t=0;t<threads;t++){d*q=F+6L*nb*t+6*b;for(int k=0;k<6;k++){a[k]+=q[k];q[k]=0;}}
   d*w=W+3*b,*q=Q+4*b;
   for(int k=0;k<3;k++){V[3*b+k]+=dt*(a[k]/mass[b]-(k==2?g:0));X[3*b+k]+=dt*V[3*b+k];L[3*b+k]+=dt*a[3+k];}
   d ll[3],wl[3];mtv(R+9*b,L+3*b,ll);mv(Iinv+9*b,ll,wl);mv(R+9*b,wl,w);
   d q0=q[0],q1=q[1],q2=q[2],q3=q[3],h=.5*dt;
   q[0]-=h*(w[0]*q1+w[1]*q2+w[2]*q3);q[1]+=h*(w[0]*q0+w[1]*q3-w[2]*q2);
   q[2]+=h*(w[1]*q0+w[2]*q1-w[0]*q3);q[3]+=h*(w[2]*q0+w[0]*q2-w[1]*q1);
   d nn=1/sqrt(q[0]*q[0]+q[1]*q[1]+q[2]*q[2]+q[3]*q[3]);for(int k=0;k<4;k++)q[k]*=nn;}
 }}
 for(int t=0;t<threads;t++){if(dmaxF[t]>stats[0])stats[0]=dmaxF[t];if(dmaxP[t]>stats[1])stats[1]=dmaxP[t];brokenE+=bE[t];}
 stats[2]=brokenE;
 free(lf);free(ls);free(pb);free(P);free(U);free(L);free(R);free(F);free(minloc);free(Pold);free(pr);free(pd);free(head);free(next);free(first);
 return rebuild;
}
