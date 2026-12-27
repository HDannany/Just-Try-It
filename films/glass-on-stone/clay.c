/* Rough grey preview: depth buffer, one light from the side, hard shadow on the floor. */
#include <math.h>
typedef float f;
static f edge(const f*a,const f*b,f x,f y){return (b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(x-a[0]);}
/* v: n triangles x 3 x (x,y,depth); val: brightness per triangle */
void raster(int n,const f*v,const f*val,int w,int h,f*zb,f*img){
 for(int t=0;t<n;t++){const f*a=v+9*t,*b=a+3,*c=a+6;if(a[2]<=0||b[2]<=0||c[2]<=0)continue;
  f A=edge(a,b,c[0],c[1]);if(fabsf(A)<1e-9f)continue;
  int x0=fmaxf(0,floorf(fminf(a[0],fminf(b[0],c[0])))),x1=fminf(w-1,ceilf(fmaxf(a[0],fmaxf(b[0],c[0]))));
  int y0=fmaxf(0,floorf(fminf(a[1],fminf(b[1],c[1])))),y1=fminf(h-1,ceilf(fmaxf(a[1],fmaxf(b[1],c[1]))));
  for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){f px=x+.5f,py=y+.5f;
   f u=edge(b,c,px,py)/A,s=edge(c,a,px,py)/A,r=1-u-s;if(u<0||s<0||r<0)continue;
   f iz=u/a[2]+s/b[2]+r/c[2],z=1/iz;int i=y*w+x;if(z<zb[i]){zb[i]=z;img[i]=val[t];}}}}
