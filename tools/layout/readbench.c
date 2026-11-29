// Measurement only: pure read of a file's bytes with T threads, four ways.
#define _GNU_SOURCE
#include <fcntl.h>
#include <immintrin.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static double cpu(void){struct rusage r;getrusage(RUSAGE_SELF,&r);return r.ru_utime.tv_sec+r.ru_utime.tv_usec*1e-6+r.ru_stime.tv_sec+r.ru_stime.tv_usec*1e-6;}
typedef struct{const unsigned char*p;size_t n;unsigned long long s;}Job;
static void*run(void*v){Job*j=v;__m256i a=_mm256_setzero_si256(),b=a;size_t i=0;
 for(;i+64<=j->n;i+=64){a=_mm256_add_epi64(a,_mm256_loadu_si256((void*)(j->p+i)));b=_mm256_add_epi64(b,_mm256_loadu_si256((void*)(j->p+i+32)));}
 a=_mm256_add_epi64(a,b);unsigned long long t[4];_mm256_storeu_si256((void*)t,a);j->s=t[0]+t[1]+t[2]+t[3];return 0;}
static void pass(const unsigned char*p,size_t n,int T,const char*what,int reps){
 double best=1e9,bc=1e9;unsigned long long s=0;
 for(int r=0;r<reps;r++){pthread_t th[64];Job jb[64];double c0=cpu(),t0=now();
  for(int t=0;t<T;t++){jb[t].p=p+n/T*t;jb[t].n=n/T;pthread_create(&th[t],0,run,&jb[t]);}
  for(int t=0;t<T;t++){pthread_join(th[t],0);s+=jb[t].s;}
  double dt=now()-t0,dc=cpu()-c0;if(dt<best)best=dt;if(dc<bc)bc=dc;}
 printf("%-28s T=%d  wall %.1f ms  %.1f GB/s   cpu %.1f ms (%.1f GB/s a core)  [%llx]\n",what,T,best*1e3,n/best/1e9,bc*1e3,n/bc/1e9,s&0xffff);}
int main(int c,char**v){int fd=open(v[1],O_RDONLY);struct stat st;fstat(fd,&st);size_t n=st.st_size;int reps=c>2?atoi(v[2]):5;
 unsigned char*f=mmap(0,n,PROT_READ,MAP_PRIVATE,fd,0);
 for(int T=1;T<=4;T*=2)pass(f,n,T,"mapped file",reps);
 unsigned char*f2=mmap(0,n,PROT_READ,MAP_PRIVATE|MAP_POPULATE,fd,0);
 pass(f2,n,4,"mapped file, MAP_POPULATE",reps);pass(f2,n,1,"mapped file, MAP_POPULATE",reps);
 size_t n2=(n+(2<<20)-1)&~((size_t)(2<<20)-1);
 unsigned char*a=mmap(0,n2,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);madvise(a,n2,MADV_NOHUGEPAGE);memcpy(a,f,n);
 pass(a,n,1,"anonymous copy, 4 KB pages",reps);pass(a,n,4,"anonymous copy, 4 KB pages",reps);munmap(a,n2);
 unsigned char*h=mmap(0,n2+(2<<20),PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);h=(unsigned char*)(((size_t)h+(2<<20)-1)&~((size_t)(2<<20)-1));
 madvise(h,n2,MADV_HUGEPAGE);memcpy(h,f,n);
 pass(h,n,1,"anonymous copy, 2 MB pages",reps);pass(h,n,4,"anonymous copy, 2 MB pages",reps);
 pass(f,n,4,"mapped file again",reps);
 FILE*m=fopen("/proc/self/smaps_rollup","r");char l[256];while(fgets(l,256,m))if(strstr(l,"AnonHuge")||strstr(l,"FilePmd"))fputs(l,stdout);
 return 0;}
