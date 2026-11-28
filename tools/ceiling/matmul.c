#include <immintrin.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <omp.h>
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1e9+t.tv_nsec;}
// c[i,:] += a[i,p]*b[p,:], p ascending: the plain triple loop's bits when fma==0. 4 p's per pass over the row.
static void mm(const float*a,const float*b,float*c,int m,int k,int n,int fma){
  #pragma omp parallel for schedule(static)
  for(int i=0;i<m;i++){float*ci=c+(size_t)i*n;for(int j=0;j<n;j++)ci[j]=0;
    for(int p=0;p<k;p+=4){__m256 a0=_mm256_set1_ps(a[(size_t)i*k+p]),a1=_mm256_set1_ps(a[(size_t)i*k+p+1]),a2=_mm256_set1_ps(a[(size_t)i*k+p+2]),a3=_mm256_set1_ps(a[(size_t)i*k+p+3]);
      const float*b0=b+(size_t)p*n,*b1=b0+n,*b2=b1+n,*b3=b2+n;
      for(int j=0;j<n;j+=8){__m256 v=_mm256_loadu_ps(ci+j);
        if(fma){v=_mm256_fmadd_ps(a0,_mm256_loadu_ps(b0+j),v);v=_mm256_fmadd_ps(a1,_mm256_loadu_ps(b1+j),v);v=_mm256_fmadd_ps(a2,_mm256_loadu_ps(b2+j),v);v=_mm256_fmadd_ps(a3,_mm256_loadu_ps(b3+j),v);}
        else{v=_mm256_add_ps(v,_mm256_mul_ps(a0,_mm256_loadu_ps(b0+j)));v=_mm256_add_ps(v,_mm256_mul_ps(a1,_mm256_loadu_ps(b1+j)));v=_mm256_add_ps(v,_mm256_mul_ps(a2,_mm256_loadu_ps(b2+j)));v=_mm256_add_ps(v,_mm256_mul_ps(a3,_mm256_loadu_ps(b3+j)));}
        _mm256_storeu_ps(ci+j,v);}}}}
// register-blocked: 4 rows x 16 tokens of C held in ymm across the whole p loop (same per-element order)
static void mmrb(const float*a,const float*b,float*c,int m,int k,int n){
  #pragma omp parallel for schedule(static)
  for(int i=0;i<m;i+=4)for(int j=0;j<n;j+=16){__m256 c00=_mm256_setzero_ps(),c01=c00,c10=c00,c11=c00,c20=c00,c21=c00,c30=c00,c31=c00;
    const float*a0=a+(size_t)i*k,*a1=a0+k,*a2=a1+k,*a3=a2+k;
    for(int p=0;p<k;p++){__m256 b0=_mm256_loadu_ps(b+(size_t)p*n+j),b1=_mm256_loadu_ps(b+(size_t)p*n+j+8);__m256 w;
      w=_mm256_set1_ps(a0[p]);c00=_mm256_add_ps(c00,_mm256_mul_ps(w,b0));c01=_mm256_add_ps(c01,_mm256_mul_ps(w,b1));
      w=_mm256_set1_ps(a1[p]);c10=_mm256_add_ps(c10,_mm256_mul_ps(w,b0));c11=_mm256_add_ps(c11,_mm256_mul_ps(w,b1));
      w=_mm256_set1_ps(a2[p]);c20=_mm256_add_ps(c20,_mm256_mul_ps(w,b0));c21=_mm256_add_ps(c21,_mm256_mul_ps(w,b1));
      w=_mm256_set1_ps(a3[p]);c30=_mm256_add_ps(c30,_mm256_mul_ps(w,b0));c31=_mm256_add_ps(c31,_mm256_mul_ps(w,b1));}
    _mm256_storeu_ps(c+(size_t)i*n+j,c00);_mm256_storeu_ps(c+(size_t)i*n+j+8,c01);_mm256_storeu_ps(c+(size_t)(i+1)*n+j,c10);_mm256_storeu_ps(c+(size_t)(i+1)*n+j+8,c11);
    _mm256_storeu_ps(c+(size_t)(i+2)*n+j,c20);_mm256_storeu_ps(c+(size_t)(i+2)*n+j+8,c21);_mm256_storeu_ps(c+(size_t)(i+3)*n+j,c30);_mm256_storeu_ps(c+(size_t)(i+3)*n+j+8,c31);}}
int main(int argc,char**argv){int m=atoi(argv[1]),k=atoi(argv[2]),n=atoi(argv[3]);float*a=malloc(4L*m*k),*b=malloc(4L*k*n),*c=malloc(4L*m*n),*c2=malloc(4L*m*n);
  for(long i=0;i<(long)m*k;i++)a[i]=(i*7919%16)*0.01f-0.07f;for(long i=0;i<(long)k*n;i++)b[i]=rand()/2e9f-0.5f;
  for(int mode=0;mode<3;mode++)for(int th=1;th<=4;th+=3){omp_set_num_threads(th);double best=1e18;for(int r=0;r<6;r++){double t0=now();if(mode<2)mm(a,b,c,m,k,n,mode);else mmrb(a,b,c2,m,k,n);double t=now()-t0;if(t<best)best=t;}
    printf("%dx%d by %dx%d %s threads %d: %.2f ms %.1f GMAC/s\n",m,k,k,n,mode==0?"f32 mul+add (triple-loop bits)":mode==1?"f32 fma":"f32 mul+add register-blocked 4x16",th,best/1e6,(double)m*k*n/best);}
  mm(a,b,c,m,k,n,0);int same=1;for(long i=0;i<(long)m*n;i++)if(c[i]!=c2[i])same=0;printf("register-blocked bits equal to triple loop: %d\n",same);}
