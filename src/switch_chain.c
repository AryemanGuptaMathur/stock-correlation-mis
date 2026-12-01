/*
 * switch_chain.c -- degree-preserving switch (double edge swap) Markov chain.
 *
 * Reads "n m seed attempts" then m edges "u v" (0-based) from stdin.
 * Each step picks two edges uniformly at random and a random orientation,
 * {a,b},{c,d} -> {a,d},{c,b}, and makes the switch only if the result is a
 * simple graph; otherwise the chain stays where it is. The proposal is
 * symmetric, so the uniform distribution on simple graphs with the given
 * degree sequence is stationary, and the switch chain is irreducible on
 * that set. The number of ATTEMPTED steps is fixed in advance (rejected
 * steps count), which avoids the bias of stopping after a fixed number of
 * accepted swaps.
 *
 * Writes to stdout: a line "stats attempts accepted" , then 20 checkpoint
 * lines "trace step shared_with_original", then the final m edges.
 * RNG: xoshiro256** seeded by splitmix64.
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

static uint64_t s[4];
static uint64_t splitmix(uint64_t *x){uint64_t z=(*x+=0x9e3779b97f4a7c15ULL);z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;return z^(z>>31);}
static inline uint64_t rotl(uint64_t x,int k){return (x<<k)|(x>>(64-k));}
static inline uint64_t nxt(void){uint64_t r=rotl(s[1]*5,7)*9,t=s[1]<<17;s[2]^=s[0];s[3]^=s[1];s[1]^=s[2];s[0]^=s[3];s[2]^=t;s[3]=rotl(s[3],45);return r;}
static inline uint64_t below(uint64_t k){return nxt()%k;}   /* modulo bias negligible for k << 2^64 */

int main(void){
  long n,m; unsigned long long seed; long long T;
  if(scanf("%ld %ld %llu %lld",&n,&m,&seed,&T)!=4) return 1;
  uint64_t x=seed; for(int i=0;i<4;i++) s[i]=splitmix(&x);
  int *eu=malloc(m*sizeof(int)),*ev=malloc(m*sizeof(int));
  unsigned char *adj=calloc((size_t)n*n,1),*orig=calloc((size_t)n*n,1);
  for(long i=0;i<m;i++){ if(scanf("%d %d",&eu[i],&ev[i])!=2) return 2;
    adj[(size_t)eu[i]*n+ev[i]]=adj[(size_t)ev[i]*n+eu[i]]=1; orig[(size_t)eu[i]*n+ev[i]]=orig[(size_t)ev[i]*n+eu[i]]=1; }
  long shared=m; long long acc=0, chk=T/20>0?T/20:1;
  printf("trace 0 %ld\n",shared);
  for(long long t=1;t<=T;t++){
    if(m>=2){
      long i=below(m), j=below(m); if(i!=j){
        int a=eu[i],b=ev[i],c=eu[j],d=ev[j];
        if(nxt()&1){int tmp=c;c=d;d=tmp;}
        if(a!=d && c!=b && a!=c && b!=d && !adj[(size_t)a*n+d] && !adj[(size_t)c*n+b]){
          shared-= orig[(size_t)a*n+b]+orig[(size_t)c*n+d];
          adj[(size_t)a*n+b]=adj[(size_t)b*n+a]=0; adj[(size_t)c*n+d]=adj[(size_t)d*n+c]=0;
          adj[(size_t)a*n+d]=adj[(size_t)d*n+a]=1; adj[(size_t)c*n+b]=adj[(size_t)b*n+c]=1;
          shared+= orig[(size_t)a*n+d]+orig[(size_t)c*n+b];
          eu[i]=a;ev[i]=d; eu[j]=c;ev[j]=b; acc++;
        }
      }
    }
    if(t%chk==0) printf("trace %lld %ld\n",t,shared);
  }
  printf("stats %lld %lld\n",T,acc);
  for(long i=0;i<m;i++) printf("%d %d\n",eu[i],ev[i]);
  return 0;
}
