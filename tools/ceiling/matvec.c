// Reference ceilings for the MLX 4-bit matvec on this machine (not part of ail-llm; measurement only).
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <omp.h>
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1e9+t.tv_nsec;}
static inline int hsum(__m256i v){__m128i a=_mm_add_epi32(_mm256_castsi256_si128(v),_mm256_extracti128_si256(v,1));a=_mm_add_epi32(a,_mm_shuffle_epi32(a,0x4e));a=_mm_add_epi32(a,_mm_shuffle_epi32(a,0xb1));return _mm_cvtsi128_si32(a);}
// int8 activations, de-interleaved per 64-group into xe (even) and xo (odd), 32 each
static float row_i8(const uint8_t*w,const int8_t*xe,const int8_t*xo,const float*sc,const float*bi,const float*sx,const float*xs,int groups){
  const __m256i m=_mm256_set1_epi8(15),one=_mm256_set1_epi16(1);float acc=0;
  for(int g=0;g<groups;g++){__m256i v=_mm256_loadu_si256((const __m256i*)(w+32*g));
    __m256i lo=_mm256_and_si256(v,m),hi=_mm256_and_si256(_mm256_srli_epi16(v,4),m);
    __m256i p=_mm256_add_epi16(_mm256_maddubs_epi16(lo,_mm256_loadu_si256((const __m256i*)(xe+32*g))),_mm256_maddubs_epi16(hi,_mm256_loadu_si256((const __m256i*)(xo+32*g))));
    int s=hsum(_mm256_madd_epi16(p,one));acc+=sc[g]*sx[g]*(float)s+bi[g]*xs[g];}
  return acc;}
// same but keeps the group sums in vector form: 8 groups at a time (no per-group hsum)
static float row_i8v(const uint8_t*w,const int8_t*xe,const int8_t*xo,const float*scx,const float*bi,const float*xs,int groups){
  const __m256i m=_mm256_set1_epi8(15),one=_mm256_set1_epi16(1);__m256 acc=_mm256_setzero_ps();
  for(int g=0;g<groups;g++){__m256i v=_mm256_loadu_si256((const __m256i*)(w+32*g));
    __m256i lo=_mm256_and_si256(v,m),hi=_mm256_and_si256(_mm256_srli_epi16(v,4),m);
    __m256i p=_mm256_add_epi16(_mm256_maddubs_epi16(lo,_mm256_loadu_si256((const __m256i*)(xe+32*g))),_mm256_maddubs_epi16(hi,_mm256_loadu_si256((const __m256i*)(xo+32*g))));
    acc=_mm256_fmadd_ps(_mm256_set1_ps(scx[g]),_mm256_cvtepi32_ps(_mm256_madd_epi16(p,one)),acc);}
  __m128 a=_mm_add_ps(_mm256_castps256_ps128(acc),_mm256_extractf128_ps(acc,1));a=_mm_add_ps(a,_mm_movehl_ps(a,a));a=_mm_add_ss(a,_mm_shuffle_ps(a,a,1));
  float r=_mm_cvtss_f32(a);for(int g=0;g<groups;g++)r+=bi[g]*xs[g];return r;}
// int16 activations (15-bit): nibble->u16, pmaddwd
static float row_i16(const uint8_t*w,const int16_t*x,const float*sc,const float*bi,const float*sx,const float*xs,int groups){
  const __m128i m=_mm_set1_epi8(15);float acc=0;
  for(int g=0;g<groups;g++){__m256i s=_mm256_setzero_si256();
    for(int k=0;k<2;k++){__m128i v=_mm_loadu_si128((const __m128i*)(w+32*g+16*k));__m128i lo=_mm_and_si128(v,m),hi=_mm_and_si128(_mm_srli_epi16(v,4),m);
      __m128i a=_mm_unpacklo_epi8(lo,hi),b=_mm_unpackhi_epi8(lo,hi);
      s=_mm256_add_epi32(s,_mm256_madd_epi16(_mm256_cvtepu8_epi16(a),_mm256_loadu_si256((const __m256i*)(x+64*g+32*k))));
      s=_mm256_add_epi32(s,_mm256_madd_epi16(_mm256_cvtepu8_epi16(b),_mm256_loadu_si256((const __m256i*)(x+64*g+32*k+16))));}
    acc+=sc[g]*sx[g]*(float)hsum(s)+bi[g]*xs[g];}
  return acc;}
// f32 activations, dequantize nibbles to f32, FMA
static float row_f32(const uint8_t*w,const float*x,const float*sc,const float*bi,const float*xs,int groups){
  const __m128i m=_mm_set1_epi8(15);float acc=0;
  for(int g=0;g<groups;g++){__m256 s0=_mm256_setzero_ps(),s1=_mm256_setzero_ps();
    for(int k=0;k<2;k++){__m128i v=_mm_loadu_si128((const __m128i*)(w+32*g+16*k));__m128i lo=_mm_and_si128(v,m),hi=_mm_and_si128(_mm_srli_epi16(v,4),m);
      __m128i a=_mm_unpacklo_epi8(lo,hi),b=_mm_unpackhi_epi8(lo,hi);const float*xp=x+64*g+32*k;
      s0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(a)),_mm256_loadu_ps(xp),s0);
      s1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(a,8))),_mm256_loadu_ps(xp+8),s1);
      s0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b)),_mm256_loadu_ps(xp+16),s0);
      s1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(b,8))),_mm256_loadu_ps(xp+24),s1);}
    __m256 s=_mm256_add_ps(s0,s1);__m128 a=_mm_add_ps(_mm256_castps256_ps128(s),_mm256_extractf128_ps(s,1));a=_mm_add_ps(a,_mm_movehl_ps(a,a));a=_mm_add_ss(a,_mm_shuffle_ps(a,a,1));
    acc+=sc[g]*_mm_cvtss_f32(a)+bi[g]*xs[g];}
  return acc;}
int main(int argc,char**argv){int rows=atoi(argv[1]),cols=atoi(argv[2]),reps=atoi(argv[3]);int groups=cols/64;size_t wb=(size_t)rows*cols/2;
  uint8_t*w=aligned_alloc(64,wb+64);for(size_t i=0;i<wb;i++)w[i]=rand();
  float*sc=malloc(sizeof(float)*rows*groups),*bi=malloc(sizeof(float)*rows*groups);for(int i=0;i<rows*groups;i++){sc[i]=0.01f;bi[i]=-0.07f;}
  int8_t*xe=malloc(cols),*xo=malloc(cols);int16_t*x16=malloc(2*cols);float*xf=malloc(4*cols),*sx=malloc(4*groups),*xs=malloc(4*groups),*scx=malloc(4*groups);
  for(int i=0;i<cols;i++){xe[i/2]=rand()%255-127;xo[i/2]=rand()%255-127;x16[i]=rand()%65535-32767;xf[i]=rand()/1e9f;}
  for(int g=0;g<groups;g++){sx[g]=1.0f;xs[g]=0.5f;scx[g]=0.01f;}
  float*y=malloc(4*rows);double mac=(double)rows*cols;
  for(int mode=0;mode<4;mode++)for(int th=1;th<=4;th+=3){double best=1e18;omp_set_num_threads(th);
    for(int r=0;r<reps;r++){double t0=now();
      #pragma omp parallel for schedule(static)
      for(int i=0;i<rows;i++){const uint8_t*wr=w+(size_t)i*cols/2;const float*s=sc+(size_t)i*groups,*b=bi+(size_t)i*groups;
        y[i]=mode==0?row_i8(wr,xe,xo,s,b,sx,xs,groups):mode==1?row_i8v(wr,xe,xo,scx,b,xs,groups):mode==2?row_i16(wr,x16,s,b,sx,xs,groups):row_f32(wr,xf,s,b,xs,groups);}
      double t=now()-t0;if(t<best)best=t;}
    printf("%dx%d %s threads %d: %.0f us, %.1f GMAC/s, %.1f GB/s weights (y0 %.3g)\n",rows,cols,mode==0?"i8 maddubs (hsum/group)":mode==1?"i8 maddubs (vector group sums)":mode==2?"i16 pmaddwd":"f32 fma",th,best/1e3,mac/best,wb/best,y[0]);}
  return 0;}
