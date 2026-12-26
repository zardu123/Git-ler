// Маленький 3D-растеризатор: z-буфер, тени, мягкий toon-свет, контуры.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
using std::min; using std::max;
struct V { float x, y, z; };
static V operator-(V a, V b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
static V operator+(V a, V b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
static V operator*(V a, float k){return {a.x*k,a.y*k,a.z*k};}
static float dot(V a, V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
static V cross(V a, V b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
static V norm(V a){float l=std::sqrt(dot(a,a)); return l>0?a*(1/l):a;}
struct P { float x,y,iz,a0,a1,a2; };   // экранная точка + веса исходных вершин

template<class F> static void raster(P a, P b, P c, int W, int H, F put){
    float area=(b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x);
    if(std::fabs(area)<1e-6f) return;
    int x0=max(0,(int)std::floor(min({a.x,b.x,c.x}))), x1=min(W-1,(int)std::ceil(max({a.x,b.x,c.x})));
    int y0=max(0,(int)std::floor(min({a.y,b.y,c.y}))), y1=min(H-1,(int)std::ceil(max({a.y,b.y,c.y})));
    for(int y=y0;y<=y1;y++) for(int x=x0;x<=x1;x++){
        float px=x+.5f, py=y+.5f;
        float w0=((b.x-px)*(c.y-py)-(b.y-py)*(c.x-px))/area;
        float w1=((c.x-px)*(a.y-py)-(c.y-py)*(a.x-px))/area;
        float w2=1-w0-w1;
        if(w0<-1e-5f||w1<-1e-5f||w2<-1e-5f) continue;
        put(x,y,w0,w1,w2);
    }
}

// tri: n*18 (3 вершины: позиция, нормаль); col: n*3; id: n; flag: 1=светится, 2=без тени
// cam: eye, target, focal(px), sunDir, верх неба, низ неба, fogNear, fogFar, ambient, sun
extern "C" void render(const float* tri, const float* col, const int* id, const int* flag, int n,
                       const float* cam, int W, int H, uint8_t* out){
    V eye{cam[0],cam[1],cam[2]}, tgt{cam[3],cam[4],cam[5]}; float focal=cam[6];
    V sun=norm({cam[7],cam[8],cam[9]});
    V f=norm(tgt-eye), r=norm(cross({0,1,0},f)), u=cross(f,r);
    float fogN=cam[16], fogF=cam[17], amb=cam[18], sunK=cam[19];
    const int SM=1600; const float EXT=7.0f;            // карта теней
    static std::vector<float> sm; sm.assign(SM*SM,-1e9f);
    V lr=norm(cross({0,1,0},sun)), lu=cross(sun,lr);
    V center=tgt;
    for(int i=0;i<n;i++){
        if(flag[i]&2) continue;
        P p[3]; for(int k=0;k<3;k++){ const float* q=tri+i*18+k*6; V w=V{q[0],q[1],q[2]}-center;
            p[k]={(dot(w,lr)/EXT*.5f+.5f)*SM,(dot(w,lu)/EXT*.5f+.5f)*SM,dot(w,sun),0,0,0}; }
        raster(p[0],p[1],p[2],SM,SM,[&](int x,int y,float a,float b,float c){
            float d=a*p[0].iz+b*p[1].iz+c*p[2].iz; if(d>sm[y*SM+x]) sm[y*SM+x]=d; });
    }
    static std::vector<float> zb,bw; static std::vector<int> ti; zb.assign(W*H,0); ti.assign(W*H,-1); bw.assign(W*H*3,0);
    const float NEAR=0.1f;
    for(int i=0;i<n;i++){
        struct C{V v; float a[3];}; C in[3], poly[4]; int m=0;
        for(int k=0;k<3;k++){ const float* q=tri+i*18+k*6; V w=V{q[0],q[1],q[2]}-eye;
            in[k]={{dot(w,r),dot(w,u),dot(w,f)},{k==0?1.f:0.f,k==1?1.f:0.f,k==2?1.f:0.f}}; }
        for(int k=0;k<3;k++){ C A=in[k], B=in[(k+1)%3]; bool ia=A.v.z>NEAR, ib=B.v.z>NEAR;
            if(ia) poly[m++]=A;
            if(ia!=ib){ float t=(NEAR-A.v.z)/(B.v.z-A.v.z); C N; N.v=A.v+(B.v-A.v)*t;
                for(int j=0;j<3;j++) N.a[j]=A.a[j]+(B.a[j]-A.a[j])*t; poly[m++]=N; } }
        if(m<3) continue;
        P s[4]; for(int k=0;k<m;k++){ float iz=1/poly[k].v.z;
            s[k]={W*.5f+poly[k].v.x*focal*iz, H*.5f-poly[k].v.y*focal*iz, iz, poly[k].a[0]*iz, poly[k].a[1]*iz, poly[k].a[2]*iz}; }
        for(int k=1;k+1<m;k++){ P A=s[0],B=s[k],C_=s[k+1];
            raster(A,B,C_,W,H,[&](int x,int y,float a,float b,float c){
                int o=y*W+x; float iz=a*A.iz+b*B.iz+c*C_.iz; if(iz<=zb[o]) return;
                zb[o]=iz; ti[o]=i;
                bw[o*3]=(a*A.a0+b*B.a0+c*C_.a0)/iz; bw[o*3+1]=(a*A.a1+b*B.a1+c*C_.a1)/iz; bw[o*3+2]=(a*A.a2+b*B.a2+c*C_.a2)/iz; }); }
    }
    for(int y=0;y<H;y++) for(int x=0;x<W;x++){
        int o=y*W+x, i=ti[o]; float k=(float)y/H; float c[3], sky[3];
        for(int j=0;j<3;j++) sky[j]=cam[10+j]*(1-k)+cam[13+j]*k;
        if(i<0){ for(int j=0;j<3;j++) c[j]=sky[j]; }
        else {
            const float* q=tri+i*18; float w0=bw[o*3],w1=bw[o*3+1],w2=bw[o*3+2];
            V p{q[0]*w0+q[6]*w1+q[12]*w2, q[1]*w0+q[7]*w1+q[13]*w2, q[2]*w0+q[8]*w1+q[14]*w2};
            V nn=norm({q[3]*w0+q[9]*w1+q[15]*w2, q[4]*w0+q[10]*w1+q[16]*w2, q[5]*w0+q[11]*w1+q[17]*w2});
            V view=norm(eye-p); if(dot(nn,view)<-0.2f) nn=nn*-1.f;
            if(flag[i]&1){ for(int j=0;j<3;j++) c[j]=col[i*3+j]; }
            else {
                float nl=dot(nn,sun), lit=max(0.f,min(1.f,(nl+.15f)/.55f)); lit=lit*lit*(3-2*lit);
                float sh=1; V w=p+nn*0.025f-center;
                float sx=(dot(w,lr)/EXT*.5f+.5f)*SM, sy=(dot(w,lu)/EXT*.5f+.5f)*SM, d=dot(w,sun);
                if(sx>3&&sy>3&&sx<SM-4&&sy<SM-4){ int hit=0; for(int a=-1;a<=1;a++) for(int b=-1;b<=1;b++)
                        if(sm[(int)(sy+a*2)*SM+(int)(sx+b*2)]>d+0.015f) hit++; sh=1-hit/9.f; }
                float hemi=amb*(0.8f+0.2f*nn.y);
                float rim=std::pow(1-max(0.f,dot(nn,view)),3.f)*0.22f;
                float ao=1; if(p.y<0.35f && p.y>0.02f) ao=0.82f+p.y*0.5f;
                float warm[3]={1.0f,0.95f,0.85f}, cool[3]={0.86f,0.9f,1.06f};
                for(int j=0;j<3;j++) c[j]=col[i*3+j]*(hemi*cool[j]+sunK*lit*sh*warm[j])*ao+rim*sky[j];
                float spec=std::pow(max(0.f,dot(nn,norm(sun+view))),40.f)*0.18f*sh; for(int j=0;j<3;j++) c[j]+=spec*255;
            }
            float z=1/zb[o], fg=max(0.f,min(0.85f,(z-fogN)/(fogF-fogN)));
            for(int j=0;j<3;j++) c[j]=c[j]*(1-fg)+sky[j]*fg;
            // контур
            bool edge=false; const int dx[4]={2,-2,0,0}, dy[4]={0,0,2,-2};
            for(int e=0;e<4;e++){ int xx=x+dx[e], yy=y+dy[e]; if(xx<0||yy<0||xx>=W||yy>=H) continue; int oo=yy*W+xx;
                if(zb[oo]<zb[o]*0.999f && (ti[oo]<0 || id[ti[oo]]!=id[i])) {edge=true;break;} }
            if(edge && z<fogN*1.3f) for(int j=0;j<3;j++) c[j]*=0.32f;
        }
        for(int j=0;j<3;j++) out[o*3+j]=(uint8_t)max(0.f,min(255.f,c[j]));
    }
}
