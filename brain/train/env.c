/* Fast batched environments for the shared brain: Reversi (bitboards) and Air Hockey.
   Compiled to a shared library and driven from numpy via ctypes (see envs.py).
   The hockey physics is a line-by-line port of hockey/index.html so a trained brain transfers. */
#include <stdint.h>
#include <math.h>
#include <string.h>
typedef uint64_t u64;

static u64 rs = 88172645463325252ULL;
static inline u64 rnd(void){ rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static inline double rnd01(void){ return (rnd() >> 11) * (1.0 / 9007199254740992.0); }
void seed_rng(u64 s){ rs = s ? s : 88172645463325252ULL; for(int i=0;i<8;i++) rnd(); }

/* ---------------------------------------------------------------- reversi */
#define COLA 0x0101010101010101ULL
#define COLH 0x8080808080808080ULL
static inline u64 sh(u64 b, int d){
  switch(d){
    case 0: return b >> 8;
    case 1: return b << 8;
    case 2: return (b << 1) & ~COLA;
    case 3: return (b >> 1) & ~COLH;
    case 4: return (b >> 7) & ~COLA;
    case 5: return (b >> 9) & ~COLH;
    case 6: return (b << 9) & ~COLA;
    default: return (b << 7) & ~COLH;
  }
}
static u64 legal(u64 own, u64 opp){
  u64 empty = ~(own | opp), res = 0;
  for(int d=0; d<8; d++){
    u64 x = sh(own,d) & opp;
    for(int i=0;i<5;i++) x |= sh(x,d) & opp;
    res |= sh(x,d) & empty;
  }
  return res;
}
static u64 flips(u64 own, u64 opp, int mv){
  u64 m = 1ULL << mv, f = 0;
  for(int d=0; d<8; d++){
    u64 x = 0, t = sh(m,d);
    while(t & opp){ x |= t; t = sh(t,d); }
    if(t & own) f |= x;
  }
  return f;
}
void rv_legal(int n, const u64* own, const u64* opp, u64* out){ for(int i=0;i<n;i++) out[i] = legal(own[i],opp[i]); }

/* color[i] = which player (0/1) is to move; own/opp are from the mover's point of view. */
void rv_reset(int n, u64* own, u64* opp, int* color, int* done, const int* first){
  const u64 p0 = (1ULL<<28)|(1ULL<<35), p1 = (1ULL<<27)|(1ULL<<36);
  for(int i=0;i<n;i++){
    color[i] = first[i]; done[i] = 0;
    if(first[i]==0){ own[i]=p0; opp[i]=p1; } else { own[i]=p1; opp[i]=p0; }
  }
}
/* diff0 = discs(player0) - discs(player1), valid when done. */
void rv_step(int n, u64* own, u64* opp, int* color, int* done, const int* act, int* diff0){
  for(int i=0;i<n;i++){
    if(done[i]) continue;
    int a = act[i];
    u64 f = flips(own[i], opp[i], a);
    u64 no = own[i] | (1ULL<<a) | f, nopp = opp[i] & ~f;
    own[i] = nopp; opp[i] = no; color[i] ^= 1;          /* swap: opponent to move */
    if(!legal(own[i], opp[i])){
      if(legal(opp[i], own[i])){ u64 t = own[i]; own[i] = opp[i]; opp[i] = t; color[i] ^= 1; }  /* pass */
      else done[i] = 1;
    }
    if(done[i]){
      int a1 = __builtin_popcountll(own[i]), b1 = __builtin_popcountll(opp[i]);
      diff0[i] = color[i]==0 ? a1 - b1 : b1 - a1;
    }
  }
}

/* all afterstates of every legal move, for 1-ply lookahead with the value head.
   (oo,po) = (own,opp) of whoever moves next; flag: 0 normal, 1 opponent must pass (same player moves again), 2 game over.
   tv = result for the player who just moved when game over (+1/0/-1). */
int rv_afterstates(int n, const u64* own, const u64* opp, const u64* lg, u64* oo, u64* po, int* flag, int* tv, int* gi, int* mv){
  int k = 0;
  for(int i=0;i<n;i++) for(int m=0;m<64;m++) if((lg[i]>>m)&1){
    u64 f = flips(own[i],opp[i],m), no = own[i] | (1ULL<<m) | f, nopp = opp[i] & ~f;
    u64 a = nopp, b = no; int fl = 0, t = 0;
    if(!legal(a,b)){
      if(legal(b,a)){ a = no; b = nopp; fl = 1; }
      else { fl = 2; int d = __builtin_popcountll(no) - __builtin_popcountll(nopp); t = d>0 ? 1 : d<0 ? -1 : 0; }
    }
    oo[k]=a; po[k]=b; flag[k]=fl; tv[k]=t; gi[k]=i; mv[k]=m; k++;
  }
  return k;
}
static const int PW[64] = {
  100,-20, 10,  5,  5, 10,-20,100,
  -20,-50, -2, -2, -2, -2,-50,-20,
   10, -2,  3,  1,  1,  3, -2, 10,
    5, -2,  1,  0,  0,  1, -2,  5,
    5, -2,  1,  0,  0,  1, -2,  5,
   10, -2,  3,  1,  1,  3, -2, 10,
  -20,-50, -2, -2, -2, -2,-50,-20,
  100,-20, 10,  5,  5, 10,-20,100 };
/* scripted opponents for evaluation. mode 0 random, 1 greedy (most flips), 2 positional weights */
void rv_bot(int n, const u64* own, const u64* opp, int mode, int* out){
  for(int i=0;i<n;i++){
    u64 lg = legal(own[i], opp[i]); int best = -1; double bs = -1e18;
    for(int m=0;m<64;m++) if(lg>>m & 1){
      double s;
      if(mode==0) s = rnd01();
      else if(mode==1) s = __builtin_popcountll(flips(own[i],opp[i],m)) + rnd01()*0.5;
      else s = PW[m] + rnd01()*0.5;
      if(s > bs){ bs = s; best = m; }
    }
    out[i] = best;
  }
}

/* ---------------------------------------------------------------- hockey */
#define W 400.0
#define H 700.0
#define MR 30.0
#define PR 16.0
#define GOAL 62.0
#define DT (1.0/60.0)
#define VMAX 700.0
#define SMOOTH 0.5
#define MAXFRAMES 1500
#define SHAPE 0.6
#define TIMEOUT_PEN 0.4
/* state layout (double[S]) */
enum { PX, PY, PVX, PVY, M0X, M0Y, M0VX, M0VY, M1X, M1Y, M1VX, M1VY, SERVE, FRAMES, HIT0, HIT1, LH0, LH1, S };
int hk_state_size(void){ return S; }

static void place(double* s, int side){
  s[PX] = W/2; s[PY] = side==0 ? H/2 - 90 : H/2 + 90; s[PVX] = s[PVY] = 0; s[SERVE] = 0.7;
}
void hk_reset_one(double* s, int side, int noise){
  memset(s, 0, sizeof(double)*S); s[LH0] = s[LH1] = -100;
  s[M0X] = W/2; s[M0Y] = 110; s[M1X] = W/2; s[M1Y] = H - 110;
  if(noise){
    s[M0X] += (rnd01()-0.5)*160; s[M0Y] += (rnd01()-0.5)*120;
    s[M1X] += (rnd01()-0.5)*160; s[M1Y] -= (rnd01()-0.5)*120;
  }
  place(s, side);
  if(noise){ s[PX] += (rnd01()-0.5)*120; }
}
void hk_reset(int n, double* S_, const int* side, int noise){ for(int i=0;i<n;i++) hk_reset_one(S_+i*S, side[i], noise); }

static void clampM(int i, double* x, double* y){
  if(*x < MR) *x = MR; if(*x > W-MR) *x = W-MR;
  if(i==0){ if(*y < MR) *y = MR; if(*y > H/2-MR) *y = H/2-MR; }
  else    { if(*y < H/2+MR) *y = H/2+MR; if(*y > H-MR) *y = H-MR; }
}
/* one physics frame; returns scorer (0/1) or -1. ax[i],ay[i] are world-space direction commands in [-1,1]. */
static int frame(double* s, const double* ax, const double* ay, double vscale){
  for(int i=0;i<2;i++){
    double* m = s + M0X + 4*i;                 /* x,y,vx,vy */
    double tvx = ax[i]*VMAX*vscale, tvy = ay[i]*VMAX*vscale;
    double cvx = m[2] + (tvx - m[2])*SMOOTH, cvy = m[3] + (tvy - m[3])*SMOOTH;
    double nx = m[0] + cvx*DT, ny = m[1] + cvy*DT;
    clampM(i, &nx, &ny);
    double vx = (nx - m[0])/DT, vy = (ny - m[1])/DT;
    if(vx > 1400) vx = 1400; if(vx < -1400) vx = -1400; if(vy > 1400) vy = 1400; if(vy < -1400) vy = -1400;
    m[0] = nx; m[1] = ny; m[2] = vx; m[3] = vy;
  }
  if(s[SERVE] > 0){ s[SERVE] -= DT; return -1; }
  const int steps = 4; const double h = DT/steps;
  for(int k=0;k<steps;k++){
    s[PX] += s[PVX]*h; s[PY] += s[PVY]*h;
    if(s[PX] < PR){ s[PX] = PR; s[PVX] = fabs(s[PVX])*.95; }
    if(s[PX] > W-PR){ s[PX] = W-PR; s[PVX] = -fabs(s[PVX])*.95; }
    int inMouth = fabs(s[PX]-W/2) < GOAL;
    if(!inMouth){
      if(s[PY] < PR){ s[PY] = PR; s[PVY] = fabs(s[PVY])*.95; }
      if(s[PY] > H-PR){ s[PY] = H-PR; s[PVY] = -fabs(s[PVY])*.95; }
    }
    for(int i=0;i<2;i++){
      double* m = s + M0X + 4*i;
      double dx = s[PX]-m[0], dy = s[PY]-m[1], d = hypot(dx,dy), mn = MR+PR;
      if(d < mn && d > 0){
        double nx = dx/d, ny = dy/d;
        s[PX] = m[0] + nx*mn; s[PY] = m[1] + ny*mn;
        double vn = (s[PVX]-m[2])*nx + (s[PVY]-m[3])*ny;
        if(vn < 0){
          s[PVX] -= 1.9*vn*nx; s[PVY] -= 1.9*vn*ny;
          /* only a fresh, real strike counts (not pinning the puck against a wall) */
          if(-vn > 60 && s[FRAMES] - s[LH0+i] > 10) s[HIT0+i] = 1;
          s[LH0+i] = s[FRAMES];
        }
      }
    }
    double sp = hypot(s[PVX], s[PVY]);
    if(sp > 1000){ s[PVX] *= 1000/sp; s[PVY] *= 1000/sp; }
  }
  double f = 1 - 0.35*DT; if(f < 0) f = 0; s[PVX] *= f; s[PVY] *= f;
  s[FRAMES] += 1;
  if(s[PY] < -PR) return 1;
  if(s[PY] > H+PR) return 0;
  return -1;
}
/* Directions: action a -> (a%3-1, a/3-1) in the mover's own view (own goal at the bottom, attacking upward).
   Player 0 sits at the top, so its view is the world rotated 180 degrees. */
static inline void act_dir(int p, int a, double* ax, double* ay){
  double dx = a%3 - 1, dy = a/3 - 1;
  if(p==0){ dx = -dx; dy = -dy; }
  *ax = dx; *ay = dy;
}
/* shaping potential for player p: be close to the puck while it is on (or heading to) my half. Continuous in all states. */
#define CHASE 0.5
static double chase_pot(const double* s, int p){
  const double* m = s + M0X + 4*p;
  double py = p==1 ? s[PY] : H - s[PY];
  double w = (py - 250.0) / 200.0; if(w < 0) w = 0; if(w > 1) w = 1;
  double d = hypot(s[PX]-m[0], s[PY]-m[1]) / 500.0; if(d > 1.2) d = 1.2;
  return -CHASE * w * d;
}
/* Step n envs by `skip` frames. rew[i*2+p]; done flag set (and env auto-reset) on goal/timeout. winner: scorer or -1. */
void hk_step(int n, double* S_, const int* a0, const int* a1, int skip, const double* vscale, double* rew, int* done, int* scorer, int noise){
  for(int e=0;e<n;e++){
    double* s = S_ + e*S;
    double ax[2], ay[2];
    act_dir(0, a0[e], &ax[0], &ay[0]); act_dir(1, a1[e], &ax[1], &ay[1]);
    s[HIT0] = s[HIT1] = 0;
    double r0 = 0, r1 = 0; int sc = -1; double hv[2] = {0,0}; double py0 = s[PY]; double cp0 = chase_pot(s,0), cp1 = chase_pot(s,1);
    for(int k=0;k<skip && sc<0;k++){
      double before0 = s[HIT0], before1 = s[HIT1];
      sc = frame(s, ax, ay, vscale ? vscale[e] : 1.0);
      if(s[HIT0] > before0 || s[HIT1] > before1){
        /* contact reward: small bonus, bigger if the puck now flies toward the opponent */
        hv[0] = fmax(hv[0], fmax(0.0, s[PVY]) / 900.0);       /* player 0 attacks downward (+y) */
        hv[1] = fmax(hv[1], fmax(0.0, -s[PVY]) / 900.0);
      }
    }
    if(s[HIT0]) r0 += 0.04 + 0.10*fmin(1.0, hv[0]);
    if(s[HIT1]) r1 += 0.04 + 0.10*fmin(1.0, hv[1]);
    { double dpy = (s[PY] - py0) / H * SHAPE; r0 += dpy; r1 -= dpy; r0 += chase_pot(s,0) - cp0; r1 += chase_pot(s,1) - cp1; }   /* puck progress toward the opponent goal (zero-sum, potential based) */
    done[e] = 0; scorer[e] = -1;
    if(sc >= 0){
      done[e] = 1; scorer[e] = sc;
      if(sc==0){ r0 += 1; r1 -= 1; } else { r1 += 1; r0 -= 1; }
      hk_reset_one(s, 1 - sc, noise);
    } else if(s[FRAMES] >= MAXFRAMES){
      done[e] = 1; r0 -= TIMEOUT_PEN; r1 -= TIMEOUT_PEN;   /* stalling is not rewarded */
      hk_reset_one(s, rnd()&1, noise);
    }
    rew[e*2] = r0; rew[e*2+1] = r1;
  }
}
/* A scripted opponent for evaluation, in the mover's own view (own goal at the bottom). */
int hk_bot(const double* s, int p, double skill){
  double me[2], pk[2];
  const double* m = s + M0X + 4*p;
  if(p==1){ me[0]=m[0]; me[1]=m[1]; pk[0]=s[PX]; pk[1]=s[PY]; }
  else    { me[0]=W-m[0]; me[1]=H-m[1]; pk[0]=W-s[PX]; pk[1]=H-s[PY]; }
  double tx, ty;
  if(pk[1] > H/2){                                   /* puck on my half */
    if(me[1] > pk[1] + 12){                          /* I am behind it: line up and strike upward */
      if(fabs(me[0]-pk[0]) < 14){ tx = pk[0]; ty = pk[1] - 40; }
      else { tx = pk[0]; ty = pk[1] + 34; }
    } else { tx = pk[0] + (pk[0] < W/2 ? 50 : -50); ty = pk[1] + 60; }   /* get around it */
  } else { tx = fmin(W/2+GOAL, fmax(W/2-GOAL, pk[0])); ty = H - 95; }     /* defend the goal */
  double ex = tx - me[0], ey = ty - me[1], dz = 9*skill;
  int dx = ex > dz ? 1 : ex < -dz ? -1 : 0, dy = ey > dz ? 1 : ey < -dz ? -1 : 0;
  return (dy+1)*3 + (dx+1);
}
void hk_bot_batch(int n, const double* S_, int p, double skill, int* out){ for(int e=0;e<n;e++) out[e] = hk_bot(S_+e*S, p, skill); }
