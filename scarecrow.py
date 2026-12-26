"""Пугало, которое стало начальником (выдуманная история). Нужны: g++, pillow, numpy, imageio-ffmpeg.
python scarecrow.py            -> scarecrow.mp4   (render3d.cpp лежит рядом)"""
import ctypes, math, os, random, re, subprocess, sys, wave
from functools import lru_cache
import numpy as np, imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 720, 1280, 30
RW, RH = 1080, 1920
HERE = os.path.dirname(os.path.abspath(__file__))
FONT = next(p for p in (r"C:\Windows\Fonts\impact.ttf", r"C:\Windows\Fonts\arialbd.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf") if os.path.exists(p))

SCENES = [
 ("hook", "Это пугало три года руководило целой фермой."),
 ("joke", "Фермер Тихон ради шутки вписал его в список работников. Должность: сторож."),
 ("salary", "Бухгалтер ничего не проверил и начал платить зарплату."),
 ("best", "Пугало не опаздывало, не спорило и не просилось в отпуск."),
 ("promote", "Через год его признали лучшим работником. И повысили."),
 ("boss", "Теперь все бумаги несли ему. Молчание считалось согласием."),
 ("profit", "И ферма впервые получила прибыль. Никто никому не мешал."),
 ("check", "Но приехала проверка и потребовала начальника."),
 ("talk", "Проверяющий час говорил с пугалом. И уехал в полном восторге."),
 ("end", "А Тихона уволили за прогулы."),
]

def timeline():
    out, total = [], 0.0
    for kind, text in SCENES:
        words, t = [], 0.1
        for raw in text.split():
            w = re.sub(r"[^\w\-]", "", raw)
            if not w: continue
            du = 0.22 + 0.032*len(w); words.append((t, t+du, w))
            t += du + (0.3 if raw[-1] in ".?!:" else 0)
        out.append((total, t+0.35, kind, words)); total += t+0.35
    return out, total

# ================== ГЕОМЕТРИЯ ==================
A = lambda *v: np.array(v, np.float32)
def smooth(p): p = max(0.0, min(1.0, p)); return p*p*(3-2*p)
def lerp(a, b, k): return a + (b-a)*k
def unit(v): return v/(np.linalg.norm(v) + 1e-9)
def rot(yaw=0, pitch=0, roll=0):
    cy, sy, cp, sp, cr, sr = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch), math.cos(roll), math.sin(roll)
    Y = np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]]); X = np.array([[1,0,0],[0,cp,-sp],[0,sp,cp]]); Z = np.array([[cr,-sr,0],[sr,cr,0],[0,0,1]])
    return (Y @ X @ Z).astype(np.float32)

@lru_cache(maxsize=None)
def sphere_t(nu, nv, top=1.0):
    ph = np.linspace(-math.pi/2 if top >= 1 else 0, math.pi/2, nv+1); th = np.linspace(0, math.tau, nu+1)
    g = np.array([[(math.cos(p)*math.cos(t), math.sin(p), math.cos(p)*math.sin(t)) for t in th] for p in ph], np.float32)
    a, b, c, d = g[:-1,:-1], g[:-1,1:], g[1:,1:], g[1:,:-1]
    return np.concatenate([np.stack([a,b,c], 2).reshape(-1,3,3), np.stack([a,c,d], 2).reshape(-1,3,3)])

class Mesh:
    def __init__(self): self.t, self.c, self.i, self.f, self.n = [], [], [], [], 1
    def put(self, pos, nrm, color, oid=None, flag=0):
        m = len(pos)
        if oid is None: oid = self.n; self.n += 1
        self.t.append(np.concatenate([pos, nrm], 2).astype(np.float32).reshape(m, 18))
        self.c.append(np.tile(np.array(color, np.float32), (m, 1))); self.i.append(np.full(m, oid, np.int32)); self.f.append(np.full(m, flag, np.int32))
    def ball(self, c, r, color, R=None, oid=None, flag=0, q=(14, 9), top=1.0):
        s = sphere_t(q[0], q[1], top); r = np.array(r if np.ndim(r) else (r, r, r), np.float32)
        p = s*r; n = s/r; n = n/np.linalg.norm(n, axis=2, keepdims=True)
        if R is not None: p = p @ R.T; n = n @ R.T
        self.put(p + c, n, color, oid, flag)
    def tube(self, pts, rad, color, sides=10, oid=None, flag=0, caps=True):
        pts = np.array(pts, np.float32); m = len(pts)
        rad = np.broadcast_to(np.array(rad, np.float32), (m,)) if np.ndim(rad) == 0 or len(rad) == m else np.linspace(rad[0], rad[-1], m)
        tg = np.gradient(pts, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True) + 1e-9
        ref = A(0,0,1) if abs(tg[0][2]) < 0.9 else A(1,0,0)
        ns = []
        for t in tg:
            ref = unit(ref - t*np.dot(ref, t)); b = np.cross(t, ref)
            ang = np.linspace(0, math.tau, sides+1)
            ns.append(np.outer(np.cos(ang), ref) + np.outer(np.sin(ang), b))
        ns = np.array(ns, np.float32); ps = pts[:,None,:] + ns*np.array(rad)[:,None,None]
        def quads(g):
            a, b, c, d = g[:-1,:-1], g[:-1,1:], g[1:,1:], g[1:,:-1]
            return np.concatenate([np.stack([a,b,c], 2).reshape(-1,3,3), np.stack([a,c,d], 2).reshape(-1,3,3)])
        if oid is None: oid = self.n; self.n += 1
        self.put(quads(ps), quads(ns), color, oid, flag)
        if caps:
            for k in (0, -1): self.ball(pts[k], float(rad[k]), color, oid=oid, flag=flag, q=(sides, 6))
    def poly(self, pts, color, oid=None, flag=0):
        p = np.array(pts, np.float32); tri = np.array([[p[0], p[k], p[k+1]] for k in range(1, len(p)-1)])
        n = unit(np.cross(p[1]-p[0], p[2]-p[0])); self.put(tri, np.tile(n, tri.shape[:2] + (1,)), color, oid, flag)
    def slab(self, base, off, color, oid=None):
        """выдавить многоугольник на вектор off"""
        if oid is None: oid = self.n; self.n += 1
        a = np.array(base, np.float32); b = a + off
        self.poly(a[::-1], color, oid); self.poly(b, color, oid)
        for k in range(len(a)):
            j = (k+1) % len(a); self.poly([a[k], a[j], b[j], b[k]], color, oid)
    def box(self, c, size, color, R=None, oid=None):
        x, y, z = np.array(size, np.float32)/2
        base = A((-x,-y,-z), (x,-y,-z), (x,y,-z), (-x,y,-z)); off = A(0,0,2*z)
        if R is not None: base = base @ R.T; off = R @ off
        self.slab(base + np.array(c, np.float32), off, color, oid)
    def arrays(self):
        return [np.ascontiguousarray(np.concatenate(x)) for x in (self.t, self.c, self.i, self.f)]

def bez(a, b, c, n=12):
    u = np.linspace(0, 1, n)[:,None]
    return ((1-u)**2*a + 2*(1-u)*u*b + u**2*c).astype(np.float32)

# ================== ПЕРСОНАЖИ ==================
SKIN, DARK, WHITE = (246, 196, 160), (34, 28, 40), (250, 250, 248)
def pose(lh=(-0.42,0.78,0.05), rh=(0.42,0.78,0.05), lean=0.0, turn=0.0, tilt=0.0, nod=0.0, crouch=0.0, mood="calm"):
    return dict(lh=A(*lh), rh=A(*rh), lean=lean, turn=turn, tilt=tilt, nod=nod, crouch=crouch, mood=mood)

def keys(ks, p):
    prev = cur = ks[0][1]; at0 = 0
    for at, ps in ks[1:]:
        if p >= at: prev, cur, at0 = cur, ps, at
    k = min(1, max(0, (p-at0)/0.13)); k = 1 + 2.4*(k-1)**3 + 1.4*(k-1)**2
    out = dict(cur)
    for n in ("lh","rh","lean","turn","tilt","nod","crouch"): out[n] = lerp(prev[n], cur[n], k)
    return out

HEADS = {}
def person(m, role, x, z, ps, t, yaw=0.0, walk=False):
    R = rot(yaw); base = A(x, 0, z)
    def L(px, py, pf): return base + R @ A(px, py, -pf)        # локально: вправо, вверх, к камере
    coat = {"math": (62, 102, 190), "chief": (104, 120, 68), "pilot": (150, 92, 52), "farmer": (170, 68, 52), "inspector": (66, 70, 86)}[role]
    hair = {"math": (92, 58, 40), "chief": (150, 150, 158), "pilot": (200, 140, 60), "farmer": (160, 112, 64), "inspector": (44, 36, 34)}[role]
    cr = ps["crouch"]; br = math.sin(t*3 + x*3)*0.008
    hip = (0.0, 0.80-cr, 0.0); chest_y = 1.34 - cr*1.25 + br; lean = ps["lean"]
    for s in (-1, 1):
        st = math.sin(t*9 + (0 if s < 0 else math.pi)) if walk else 0
        foot = A(s*0.15, 0.09 + max(0, st)*0.1, st*0.18); hp = A(s*0.11, hip[1], 0)
        knee = (hp + foot)/2 + A(s*cr*0.25, 0, 0.02 + cr*0.9)
        m.tube([L(*v) for v in bez(hp, knee, foot, 10)], (0.085, 0.062), (58, 60, 80))
        sh = m.n; m.n += 1
        m.ball(L(foot[0], 0.065, foot[2]+0.06), (0.09, 0.07, 0.15), (66, 40, 30), R, sh)
        m.ball(L(foot[0], 0.025, foot[2]+0.07), (0.095, 0.028, 0.16), (196, 170, 130), R, sh)
    # туловище
    ys = np.linspace(hip[1]-0.03, chest_y, 9); rx = np.interp(np.linspace(0,1,9), [0,.25,.45,.75,.9,1], [.19,.165,.17,.23,.2,.09])
    spine = [A(lean*(k/8)**2, y, 0) for k, y in enumerate(ys)]
    tid = m.n; m.n += 1
    sides = 20; ang = np.linspace(0, math.tau, sides+1)
    ring = lambda k: np.array([L(spine[k][0] + math.cos(a)*rx[k], spine[k][1], math.sin(a)*rx[k]*0.68) for a in ang], np.float32)
    nring = lambda k: np.array([R @ unit(A(math.cos(a)/rx[k], 0.0, -math.sin(a)/(rx[k]*0.68))) for a in ang], np.float32)
    g = np.array([ring(k) for k in range(9)]); gn = np.array([nring(k) for k in range(9)])
    for arr_a, arr_b in [((0,0),(1,1))]:
        q = lambda v: np.concatenate([np.stack([v[:-1,:-1], v[:-1,1:], v[1:,1:]], 2).reshape(-1,3,3), np.stack([v[:-1,:-1], v[1:,1:], v[1:,:-1]], 2).reshape(-1,3,3)])
        m.put(q(g), q(gn), coat, tid)
    fz = lambda k: rx[k]*0.68
    front = lambda k, dx, out=0.008: L(spine[k][0]+dx, spine[k][1], fz(k)*math.sqrt(max(0, 1-(dx/rx[k])**2)) + out)
    m.poly([front(8, -0.075, 0.035), front(8, 0.075, 0.035), front(5, 0.0, 0.015)], WHITE)
    m.tube([front(7, 0, 0.03), front(6, 0, 0.03), front(4, 0, 0.022), front(3, 0, 0.018)], [0.02, 0.028, 0.034, 0.008], (180, 40, 45), 8)
    for s in (-1, 1):
        m.tube([front(8, s*0.08, 0.035), front(6, s*0.11, 0.02), front(5, s*0.02, 0.025)], 0.018, tuple(int(c*0.8) for c in coat), 6)
        m.box(front(5, s*0.12, 0.004), (0.085, 0.07, 0.02), tuple(int(c*0.82) for c in coat), R)
    for k in (2, 3, 4): m.ball(front(k, 0.03, 0.012), 0.017, (240, 205, 90), q=(8,6))
    m.tube([L(spine[1][0]+math.cos(a)*(rx[1]+.008), spine[1][1], math.sin(a)*(fz(1)+.008)) for a in ang], 0.028, (66, 44, 30), 6, caps=False)
    m.box(front(1, 0, 0.035), (0.085, 0.065, 0.02), (236, 196, 70), R)
    if role == "chief":
        for i, c in enumerate(((200,50,50),(60,90,190),(240,200,70))): m.box(front(6, -0.16+i*0.035, 0.02), (0.03, 0.022, 0.015), c, R)
        m.ball(front(5, -0.13, 0.025), (0.028, 0.028, 0.012), (240, 200, 70), R)
        for s in (-1, 1): m.box(L(lean*0.8 + s*0.2, chest_y-0.055, 0), (0.12, 0.035, 0.12), (232, 190, 70), R)
    # руки
    for s, key in ((-1, "lh"), (1, "rh")):
        sh = A(lean*0.8 + s*0.215, chest_y-0.11, 0); tg = ps[key] + A(0, -cr*0.7 + math.sin(t*3+s)*0.008, 0)
        d = tg - sh; dist = float(np.linalg.norm(d)); l = 0.31; r = min(dist, 2*l-0.01)
        ax = unit(d); tg = sh + ax*r; h = math.sqrt(max(0, l*l - (r/2)**2))
        pole = A(s*1.0, -0.6, -0.5); pole = unit(pole - ax*np.dot(pole, ax)); el = sh + ax*(r/2) + pole*h
        arm = bez(sh, el*2 - (sh+tg)/2 , tg, 6)
        arm = bez(sh, (el*1.75 - (sh+tg)*0.375), tg, 14)
        aid = m.n; m.n += 1
        m.tube([L(*v) for v in arm], (0.072, 0.047), coat, 10, aid)
        dr = unit(arm[-1] - arm[-3])
        m.tube([L(*(tg - dr*0.055)), L(*(tg - dr*0.01))], 0.052, WHITE, 10)
        side = unit(np.cross(dr, A(0,0,1) if abs(dr[2]) < 0.9 else A(1,0,0)))
        if side[1] < 0: side = -side
        hid = m.n; m.n += 1
        palm = tg + dr*0.05
        m.tube([L(*tg), L(*(palm + dr*0.02))], [0.042, 0.055], SKIN, 10, hid)
        fist = ps["mood"] == "smug" and role == "chief"
        for j, off in enumerate((-0.042, -0.014, 0.014, 0.042)):
            a = palm + side*off + dr*0.02; ln = 0.045 if fist else (0.085, 0.1, 0.105, 0.09)[j]
            b = a + dr*ln + side*off*0.35
            m.tube([L(*a), L(*b)], [0.018, 0.015], SKIN, 7)
        a = palm + side*0.045 - dr*0.02
        m.tube([L(*a), L(*(a + side*0.055 + dr*0.05))], [0.022, 0.017], SKIN, 7)
    # шея и голова
    neck = A(lean, chest_y, 0); m.tube([L(*neck), L(neck[0], neck[1]+0.12, 0)], 0.065, SKIN, 10)
    H_R = R @ rot(ps["turn"] + math.sin(t*1.3+x)*0.05, ps["nod"], ps["tilt"] + math.sin(t*2+x)*0.025)
    c = L(neck[0], neck[1]+0.32, 0.01)
    def Q(px, py, pf): return c + H_R @ A(px, py, -pf)
    def B(px, py, pf, r, col, oid=None, flag=0, top=1.0, q=(16,10)): m.ball(Q(px,py,pf), r, col, H_R, oid, flag, q, top)
    hid = m.n; m.n += 1
    B(0, 0, 0, (0.265, 0.27, 0.25), SKIN, hid, q=(30, 20))
    for s in (-1, 1):
        B(s*0.262, -0.01, 0, (0.045, 0.065, 0.04), SKIN)
    mood = ps["mood"]; blink = (t + x*0.7) % 3.2 < 0.12 and mood != "shock"
    big = {"shock": 1.25, "smug": 0.62, "think": 0.8}.get(mood, 1.0)
    for s in (-1, 1):
        ex, ey = s*0.098, 0.025
        if blink:
            m.tube([Q(ex-0.055, ey, 0.248), Q(ex, ey-0.012, 0.262), Q(ex+0.055, ey, 0.248)], 0.009, DARK, 6)
        else:
            B(ex, ey, 0.205, (0.07, 0.078*big, 0.05), WHITE)
            ir = 0.022 if mood == "shock" else 0.036
            B(ex, ey-0.005, 0.252, (ir, ir*min(1, big+0.1), 0.014), (62, 110, 112))
            B(ex, ey-0.005, 0.264, (ir*0.55, ir*0.55, 0.008), DARK, q=(10,7))
            B(ex-0.012, ey+0.012, 0.274, 0.008, WHITE, flag=1|2, q=(8,5))
            if big < 0.9: m.tube([Q(ex-0.07, ey+0.078*big, 0.245), Q(ex, ey+0.082*big, 0.268), Q(ex+0.07, ey+0.078*big, 0.245)], 0.012, DARK, 6)
        inner, outer = {"shock": (.175,.155), "worry": (.16,.11), "smug": ((.15,.13) if s > 0 else (.11,.12)), "think": ((.165,.12) if s > 0 else (.11,.12)), "grin": (.135,.145)}.get(mood, (.125,.13))
        m.tube([Q(ex-s*0.05, inner, 0.225), Q(ex, (inner+outer)/2+0.014, 0.245), Q(ex+s*0.06, outer, 0.212)], 0.017, tuple(int(v*0.55) for v in hair), 7)
    B(0, -0.052, 0.252, (0.035, 0.042, 0.04), (236, 172, 138))
    lip = (110, 38, 48)
    if mood == "shock": B(0, -0.142, 0.205, (0.05, 0.062 + math.sin(t*16)*0.006, 0.04), lip)
    elif mood == "grin":
        B(0, -0.135, 0.2, (0.095, 0.052, 0.04), lip); B(0, -0.112, 0.228, (0.07, 0.017, 0.016), WHITE)
    else:
        cur = {"smug": (-0.135,-0.148,-0.105), "worry": (-0.155,-0.125,-0.155), "think": (-0.14,-0.13,-0.128)}.get(mood, (-0.125,-0.148,-0.125))
        m.tube([Q(-0.065, cur[0], 0.228), Q(0, cur[1], 0.245), Q(0.065, cur[2], 0.228)], 0.012, lip, 7)
    if mood in ("shock", "worry"):
        dy = (t*0.12) % 0.09; B(0.21, 0.12-dy, 0.17, (0.022, 0.035, 0.022), (150, 215, 250))
    if role == "math":
        B(0, 0.05, -0.03, (0.29, 0.25, 0.265), hair, hid+10000, top=0.0)
        rnd = random.Random(4)
        for _ in range(38):
            a, e = rnd.uniform(0, math.tau), rnd.uniform(0.6, 1.5)
            px, py, pf = math.cos(e)*math.cos(a)*0.25, math.sin(e)*0.26, math.cos(e)*math.sin(a)*0.23
            if pf > 0.12 and py < 0.19: continue
            B(px, py+0.02, pf, rnd.uniform(0.06, 0.095), hair, hid+10000, q=(10,7))
        for s in (-1, 1):
            m.tube([Q(s*0.1 + math.cos(a)*0.09, 0.022 + math.sin(a)*0.09, 0.3) for a in np.linspace(0, math.tau, 25)], 0.009, (40, 36, 52), 6, caps=False)
            m.tube([Q(s*0.19, 0.025, 0.29), Q(s*0.275, 0.03, 0.03)], 0.008, (40, 36, 52), 6)
        m.tube([Q(-0.012, 0.04, 0.3), Q(0.012, 0.04, 0.3)], 0.008, (40, 36, 52), 6)
    elif role == "chief":
        for s in (-1, 1):
            m.tube([Q(0, -0.092, 0.265), Q(s*0.065, -0.095, 0.262), Q(s*0.13, -0.135, 0.215)], [0.028, 0.024, 0.008], hair, 8)
            B(s*0.19, 0.05, -0.04, (0.095, 0.13, 0.16), hair)
        cap = m.n; m.n += 1
        m.tube([Q(0, 0.175, -0.01), Q(0, 0.25, -0.01)], 0.235, (45, 45, 55), 24, cap, caps=False)
        B(0, 0.27, -0.015, (0.3, 0.1, 0.29), coat, cap)
        B(0, 0.172, 0.17, (0.2, 0.022, 0.15), (28, 28, 34))
        B(0, 0.218, 0.232, (0.045, 0.045, 0.02), (240, 200, 70))
    elif role == "farmer":
        for s in (-1, 1):
            m.tube([Q(0, -0.09, 0.265), Q(s*0.07, -0.098, 0.26), Q(s*0.14, -0.12, 0.215)], [0.032, 0.028, 0.01], hair, 8)
            B(s*0.22, 0.02, -0.03, (0.07, 0.12, 0.13), hair)
        hat = m.n; m.n += 1
        B(0, 0.18, -0.01, (0.43, 0.028, 0.41), (224, 188, 100), hat); B(0, 0.19, -0.02, (0.25, 0.2, 0.245), (232, 196, 108), hat, top=0.0)
        m.tube([Q(math.cos(a)*0.252, 0.22, math.sin(a)*0.247) for a in np.linspace(0, math.tau, 25)], 0.022, (150, 60, 50), 6, caps=False)
    elif role == "inspector":
        for s in (-1, 1): B(s*0.21, 0.04, -0.05, (0.085, 0.13, 0.16), hair)
        hat = m.n; m.n += 1
        B(0, 0.19, -0.01, (0.33, 0.025, 0.32), (34, 32, 40), hat); B(0, 0.2, -0.02, (0.235, 0.21, 0.23), (44, 42, 52), hat, top=0.0)
        m.box(tuple(L(*ps["lh"]) + A(0, -0.06, -0.06)), (0.3, 0.38, 0.04), (168, 122, 72), R)
    else:
        B(0, 0.055, -0.015, (0.29, 0.265, 0.275), (124, 80, 48), top=0.0)
        for s in (-1, 1):
            B(s*0.255, -0.015, -0.02, (0.06, 0.13, 0.1), (124, 80, 48))
            B(s*0.09, 0.205, 0.215, (0.075, 0.055, 0.04), (206, 174, 90)); B(s*0.09, 0.205, 0.248, (0.052, 0.035, 0.015), (140, 214, 240))
            m.tube([Q(s*0.26, -0.08, 0), Q(s*0.14, -0.27, 0.11), Q(0, -0.28, 0.13)], 0.012, (90, 60, 40), 6)
    HEADS[role] = c

# ================== САМОЛЁТ ==================
def plane(m, pos, yaw, pitch, roll, t, holes=0.0, armor=None, hit=False, size=1.0):
    R = rot(yaw, pitch, roll); pos = np.array(pos, np.float32)
    def T(x, y, z): return pos + R @ (A(x, y, z)*size)            # нос смотрит в -z
    olive, metal = (132, 148, 98), (176, 182, 178)
    fid = m.n; m.n += 1
    zs = [-2.3,-2.18,-1.85,-1.3,-0.6,0.2,1.0,1.7,2.3]; rs = [.04,.2,.33,.4,.42,.38,.28,.18,.06]
    m.tube([T(0, 0, z) for z in zs], [r*size for r in rs], olive, 22, fid)
    m.ball(T(0, 0.3, -1.25), np.array((0.24, 0.2, 0.5))*size, (120, 200, 232), R)
    m.ball(T(0, -0.02, -2.2), 0.17*size, (150, 214, 240), R)
    for k in range(5):
        for s in (-1, 1): m.ball(T(s*0.4, 0.06, -0.6+k*0.33), np.array((0.035, 0.075, 0.075))*size, (140, 210, 236), R)
    V3 = lambda pts, y: [T(x, y, z) for x, z in pts]
    for s in (-1, 1):
        wing = [(s*0.3,-0.75), (s*3.0,-0.35), (s*3.18,-0.05), (s*3.0,0.2), (s*0.3,0.42)]
        if s < 0: wing = wing[::-1]
        m.slab(V3(wing, -0.06), R @ A(0, 0.1*size, 0), olive)
        tail = [(s*0.1,1.55), (s*1.25,1.85), (s*1.3,2.15), (s*0.1,2.2)]
        if s < 0: tail = tail[::-1]
        m.slab(V3(tail, -0.03), R @ A(0, 0.07*size, 0), olive)
        for r, col, h in ((0.3,(40,62,150),0.048), (0.2,(242,242,238),0.054), (0.09,(196,48,48),0.06)):
            m.poly([T(s*1.95+math.cos(a)*r, h, -0.06+math.sin(a)*r) for a in np.linspace(math.tau, 0, 20)[:-1]], col)
        eid = m.n; m.n += 1
        steel = (92, 102, 120) if armor == "engines" else metal
        m.tube([T(s*1.05, -0.03, z) for z in (-1.15,-1.05,-0.75,-0.25,0.15)], [r*size for r in (.2,.27,.29,.2,.06)], steel, 18, eid)
        m.ball(T(s*1.05, -0.03, -1.18), np.array((0.17,0.17,0.04))*size, (50, 50, 60), R)
        m.ball(T(s*1.05, -0.03, -1.27), np.array((0.08,0.08,0.13))*size, (232, 190, 70), R)
        for k in range(3):
            a = t*27 + k*math.tau/3
            m.tube([T(s*1.05, -0.03, -1.27), T(s*1.05+math.cos(a)*0.62, -0.03+math.sin(a)*0.62, -1.27)], [0.035*size, 0.055*size], (46, 42, 52), 6)
        if armor == "engines":
            for zz in (-0.95, -0.55):
                m.tube([T(s*1.05+math.cos(a)*0.3, -0.03+math.sin(a)*0.3, zz) for a in np.linspace(0, math.tau, 21)], 0.045*size, (120, 130, 150), 8, caps=False)
                for a in np.linspace(0.3, 2.9, 5): m.ball(T(s*1.05+math.cos(a)*0.34, -0.03+math.sin(a)*0.34, zz), 0.022*size, (240, 240, 245), q=(8,5))
        if armor == "wings":
            for x0, x1, z0, z1, y in ((2.15, 2.85, -0.27, 0.12, 0.05), (0.55, 1.15, 1.8, 2.1, 0.05)):
                m.slab(V3([(s*x0,z0), (s*x1,z0), (s*x1,z1), (s*x0,z1)][::(1 if s > 0 else -1)], y), R @ A(0, 0.045*size, 0), (112, 122, 142))
                for xx in (x0+0.07, x1-0.07):
                    for zz in (z0+0.07, z1-0.07): m.ball(T(s*xx, y+0.055, zz), 0.03*size, (236, 236, 242), q=(8,5))
    m.slab([T(-0.035, 0.1, 1.45), T(-0.035, 1.05, 2.02), T(-0.035, 1.08, 2.28), T(-0.035, 0.1, 2.28)], R @ A(0.07*size, 0, 0), olive)
    m.tube([T(0.05, 0.75, 1.98), T(0.05, 0.75, 2.2)], 0.09*size, (196, 62, 52), 8)
    rnd = random.Random(11)
    spots = []
    for i in range(24):
        s = 1 if i % 2 else -1
        spots.append((s*rnd.uniform(2.2,3.0), 0.047, rnd.uniform(-0.2,0.12)) if i % 4 < 3 else (s*rnd.uniform(0.4,1.1), 0.045, rnd.uniform(1.85,2.1)))
    for x, y, z in spots[:int(24*holes)]:
        y2 = y + (0.052 if armor == "wings" else 0)
        for rr, col, h in ((0.085, (224, 210, 170), 0.002), (0.055, (30, 14, 14), 0.006)):
            m.poly([T(x+math.cos(a)*rr*(1.35 if j % 2 else .8), y2+h, z+math.sin(a)*rr*(1.35 if j % 2 else .8)) for j, a in enumerate(np.linspace(math.tau, 0, 13)[:-1])], col, flag=2)
    if hit:
        src = T(1.05, 0.15, -0.6)
        for i in range(16):
            u = (t*1.2 + i/16) % 1; g = 40 + 130*u
            m.ball(src + A(u*1.1 + math.sin(i*7)*0.1, u*1.9, u*0.7), 0.12 + u*0.42, (g, g, g), oid=90000, flag=2, q=(10,7))
        for i in range(6):
            u = (t*3 + i/6) % 1
            m.ball(src + A(u*0.35, u*0.5, 0), 0.2*(1-u) + 0.04, (255, 200 - 130*u, 40), oid=90001, flag=3, q=(10,7))

# ================== ДЕКОРАЦИИ ==================
def airfield():
    m = Mesh(); rnd = random.Random(7)
    for ix in range(-14, 14):
        for iz in range(-6, 16):
            g = (164 if (ix+iz) % 2 else 150) + rnd.randint(-6, 6)
            x, z = ix*1.3, iz*1.3
            m.poly([(x,0,z), (x,0,z+1.3), (x+1.3,0,z+1.3), (x+1.3,0,z)], (g+4, g, g-8), oid=1, flag=2)
    m.poly([(-90,-0.02,-20), (-90,-0.02,90), (90,-0.02,90), (90,-0.02,-20)], (104, 150, 76), oid=2, flag=2)
    for iz in range(-4, 14): m.poly([(-0.07,0.004,iz*1.4), (-0.07,0.004,iz*1.4+0.8), (0.07,0.004,iz*1.4+0.8), (0.07,0.004,iz*1.4)], (236, 190, 60), oid=3, flag=2)
    for cx, cz, rad, col in ((-8, 17, 3.6, (182, 104, 86)), (8.5, 19, 3.6, (108, 138, 166))):
        hid = m.n; m.n += 1
        ang = np.linspace(0, math.pi, 25)
        arc = [A(cx-math.cos(a)*rad, math.sin(a)*rad, cz) for a in ang]
        for i in range(24):
            a, b = arc[i], arc[i+1]
            m.poly([a, a+A(0,0,4), b+A(0,0,4), b], tuple(c*(0.9 if i % 2 else 1.05) for c in col), hid, 2)
        m.poly(arc[::-1], col, hid, 2)
        for x in np.linspace(cx-rad*.8, cx+rad*.8, 9):
            top = math.sqrt(max(0, rad*rad-(x-cx)**2))
            m.box((x, top/2, cz-0.04), (0.08, top, 0.06), tuple(c*0.75 for c in col))
        m.box((cx, 1.1, cz-0.1), (3.6, 2.2, 0.1), (56, 52, 62))
        for k in range(1, 6): m.box((cx, k*0.36, cz-0.17), (3.6, 0.06, 0.04), (92, 88, 98))
        for k in (-1, 0, 1): m.ball(A(cx+k*1.0, 2.75, cz-0.05), (0.24, 0.24, 0.08), (250, 216, 120), flag=1)
    for x in (2.0, 3.2):
        m.tube([A(x,0,22), A(2.6 + (x-2.6)*0.5, 5, 22)], 0.13, (150, 140, 128))
    m.box((2.6, 5.7, 22), (2.2, 1.3, 1.6), (120, 192, 216))
    for x in np.linspace(1.5, 3.7, 5): m.box((x, 5.7, 21.17), (0.07, 1.3, 0.04), DARK)
    m.box((2.6, 6.5, 22), (2.7, 0.3, 2.0), (172, 66, 56)); m.tube([A(2.6,6.6,22), A(2.6,8,22)], 0.04, DARK)
    for i in range(34):
        x = -26 + i*1.6 + rnd.uniform(-.4,.4); z = rnd.uniform(27, 33)
        m.tube([A(x,0,z), A(x,1.2,z)], 0.16, (96, 66, 46), 8, caps=False)
        for dx, y, r in ((0,2.0,0.95), (-0.5,1.5,0.65), (0.55,1.55,0.7)):
            m.ball(A(x+dx,y,z), r, rnd.choice(((58,112,68),(70,128,74),(50,98,62))), flag=2, q=(12,8))
    for i in range(16):
        x = -50 + i*7; m.ball(A(x, -1, 60 + (i % 3)*5), (6, 4 + (i*5 % 4), 3), (108, 138, 168), flag=2)
    for x in np.arange(-20, 20.1, 1.1): m.box((x, 0.45, 25), (0.12, 0.9, 0.12), (112, 82, 60))
    for y in (0.35, 0.7): m.box((0, y, 25), (40, 0.08, 0.06), (132, 100, 72))
    for x, y, z, a in ((-3.4,0.36,6.5,0.72), (-2.55,0.3,6.9,0.6), (-3.2,0.95,6.55,0.5)):
        m.box((x,y,z), (a,a,a), (182, 130, 76), rot(0.2))
        m.box((x,y,z-a/2-0.03), (a*1.2,0.07,0.03), (122, 84, 50), rot(0.2, 0, 0.78))
    for x, z in ((3.0,6.2), (3.65,6.7), (3.5,5.6)):
        m.tube([A(x,0.04,z), A(x,0.85,z)], 0.28, (82, 120, 90), 18, caps=False); m.ball(A(x,0.85,z), (0.28,0.03,0.28), (130, 168, 132))
        for y in (0.22, 0.66): m.tube([A(x+math.cos(a)*.29, y, z+math.sin(a)*.29) for a in np.linspace(0, math.tau, 19)], 0.03, (44, 64, 52), 6, caps=False)
    for row, k in enumerate((5,4,3)):
        for i in range(k): m.ball(A(-3.3 + i*0.48 + row*0.24, 0.13 + row*0.2, 9), (0.28, 0.14, 0.2), (192, 168, 116))
    return m

def briefing():
    m = Mesh()
    for i in range(-9, 9):
        m.poly([(i*0.55,0,-6), (i*0.55,0,5.2), (i*0.55+0.55,0,5.2), (i*0.55+0.55,0,-6)], (150, 104, 68) if i % 2 else (134, 92, 60), oid=1, flag=2)
    m.poly([(-8,0,5.2), (-8,8,5.2), (8,8,5.2), (8,0,5.2)], (172, 148, 118), oid=2, flag=2)
    for x in np.arange(-6, 6.1, 1.0): m.box((x, 3.5, 5.17), (0.05, 7, 0.04), (146, 124, 98))
    m.box((0, 0.6, 5.12), (16, 0.16, 0.08), (112, 78, 56))
    m.box((0, 3.1, 5.08), (4.4, 2.5, 0.08), (44, 90, 128)); 
    for x, y, w, h in ((0,4.39,4.6,0.12), (0,1.81,4.6,0.12), (-2.26,3.1,0.12,2.7), (2.26,3.1,0.12,2.7)): m.box((x,y,5.02), (w,h,0.1), (92, 62, 44))
    for x in np.arange(-2, 2.01, 0.4): m.box((x, 3.1, 5.03), (0.012, 2.4, 0.01), (86, 134, 170))
    for y in np.arange(2.0, 4.3, 0.4): m.box((0, y, 5.03), (4.3, 0.012, 0.01), (86, 134, 170))
    for x, y, c in ((-2.9,2.4,(218,202,152)), (2.9,2.5,(40,52,92))):
        m.box((x, y, 5.1), (0.9, 1.2, 0.06), c)
    m.box((0, 0.66, 3.2), (2.6, 0.09, 0.9), (156, 108, 70))
    for x in (-1.2, 1.2):
        for z in (2.85, 3.55): m.box((x, 0.32, z), (0.1, 0.64, 0.1), (104, 70, 46))
    for x, c in ((-0.8,(236,230,214)), (0.0,(196,62,60)), (0.75,(92,142,92))): m.box((x, 0.75, 3.15), (0.4, 0.09, 0.3), c, rot(x))
    m.tube([A(0,7,2.4), A(0,4.75,2.4)], 0.025, DARK)
    m.ball(A(0,4.55,2.4), (0.55,0.3,0.55), (62, 78, 64), top=0.0); m.ball(A(0,4.55,2.4), 0.14, (255, 236, 170), flag=3)
    return m

def sea(t):
    m = Mesh()
    xs, zs = np.linspace(-30, 30, 61), np.concatenate([np.linspace(2.2, 20, 50), np.linspace(21, 80, 20)])
    X, Z = np.meshgrid(xs, zs)
    Y = 0.12*np.sin(X*1.4 + t*2) + 0.1*np.sin(Z*2.1 - t*2.7) + 0.06*np.sin((X+Z)*3.3 + t*3) - 0.15
    g = np.stack([X, Y, Z], 2).astype(np.float32)
    dx = np.gradient(g, axis=1); dz = np.gradient(g, axis=0); n = np.cross(dz, dx); n /= np.linalg.norm(n, axis=2, keepdims=True)
    q = lambda v: np.concatenate([np.stack([v[:-1,:-1], v[1:,:-1], v[1:,1:]], 2).reshape(-1,3,3), np.stack([v[:-1,:-1], v[1:,1:], v[:-1,1:]], 2).reshape(-1,3,3)])
    m.put(q(g), q(n.astype(np.float32)), (30, 78, 118), 1, 2)
    m.box((0, -0.3, -1.9), (30, 0.6, 8.2), (112, 104, 100), oid=2)
    for x in np.arange(-6, 7, 1.0):
        m.tube([A(x,0,2.0), A(x,0.3,2.0)], 0.09, (64, 56, 56))
    m.ball(A(9, 14, 60), 1.8, (246, 242, 218), flag=3)
    rnd = random.Random(2)
    for _ in range(70): m.ball(A(rnd.uniform(-35,35), rnd.uniform(4,40), 75), 0.09, (225, 232, 255), flag=3, q=(6,4))
    return m

# ================== ПУГАЛО ==================
def scarecrow(m, x, z, t, boss=False, yaw=0.0, lift=0.0, pole=True):
    R = rot(yaw, 0, math.sin(t*1.7 + x)*0.035); base = A(x, lift, z)
    def L(px, py, pf): return base + R @ A(px, py, -pf)
    wood, sack, straw = (120, 84, 52), (206, 174, 122), (238, 196, 84)
    if pole: m.tube([L(0, -lift, -0.08), L(0, 1.45, -0.08)], 0.05, wood, 10)
    m.tube([L(-0.72, 1.24, -0.06), L(0.72, 1.24, -0.06)], 0.035, wood, 8)
    coat = (58, 60, 80) if boss else (72, 116, 92)
    bid = m.n; m.n += 1
    m.tube([L(0, y, 0) for y in (0.68, 0.85, 1.05, 1.28, 1.38)], [0.23, 0.2, 0.22, 0.25, 0.1], coat, 20, bid, caps=False)
    for s in (-1, 1):
        m.tube([L(s*0.18, 1.27, 0), L(s*0.42, 1.21, 0), L(s*0.64, 1.19, 0)], [0.11, 0.085, 0.075], coat, 12)
        for i in range(9):
            a = i*0.7
            m.tube([L(s*0.64, 1.19, 0), L(s*(0.78 + 0.05*(i % 3)), 1.19 + math.sin(a)*0.11, math.cos(a)*0.08)], [0.018, 0.004], straw, 5)
        m.tube([L(s*0.09, 0.72, 0), L(s*0.13, 0.42, 0.02), L(s*0.14, 0.26, 0.02)], [0.09, 0.075, 0.07], (70, 80, 112), 10)
        for i in range(7):
            m.tube([L(s*0.14, 0.27, 0.02), L(s*0.14 + math.cos(i)*0.11, 0.1, math.sin(i)*0.09)], [0.018, 0.004], straw, 5)
    for i in range(14):
        a = i*math.tau/14
        m.tube([L(0, 1.4, 0), L(math.cos(a)*0.19, 1.31, math.sin(a)*0.17)], [0.022, 0.004], straw, 5)
    m.box(tuple(L(0.1, 0.9, 0.205)), (0.11, 0.1, 0.02), (196, 90, 62), R)
    m.box(tuple(L(-0.09, 1.12, 0.215)), (0.09, 0.09, 0.02), (222, 190, 90), R)
    if boss:
        m.poly([L(-0.09, 1.32, 0.22), L(0.09, 1.32, 0.22), L(0, 1.14, 0.25)], WHITE)
        m.tube([L(0, 1.3, 0.255), L(0, 1.18, 0.27), L(0, 0.96, 0.24)], [0.026, 0.045, 0.012], (190, 40, 46), 8)
        m.box(tuple(L(-0.12, 1.0, 0.225)), (0.13, 0.075, 0.02), (240, 204, 80), R)
    c = L(0, 1.64, 0)
    def Q(px, py, pf): return c + R @ A(px, py, -pf)
    hid = m.n; m.n += 1
    m.ball(c, (0.25, 0.27, 0.23), sack, R, hid, q=(30, 20))
    m.tube([Q(math.cos(a)*0.12, -0.245, math.sin(a)*0.11) for a in np.linspace(0, math.tau, 21)], 0.022, wood, 6, caps=False)
    for s in (-1, 1):
        m.ball(Q(s*0.092, 0.035, 0.218), (0.052, 0.052, 0.022), (40, 30, 36), R)
        for dx, dy in ((-1, -1), (1, 1)): m.ball(Q(s*0.092+dx*0.014, 0.035+dy*0.014, 0.243), 0.008, sack, R, flag=2, q=(8,5))
    m.ball(Q(0, -0.04, 0.235), (0.04, 0.05, 0.045), (226, 128, 60), R)
    pts = [Q(u, -0.12 + 1.6*u*u, 0.222 - 1.1*u*u) for u in np.linspace(-0.11, 0.11, 9)]
    m.tube(pts, 0.009, DARK, 6)
    for p_ in pts[1::2]: m.tube([p_ + A(0, 0.028, -0.004), p_ + A(0, -0.028, -0.004)], 0.006, DARK, 5)
    hat = m.n; m.n += 1
    col = (34, 32, 42) if boss else (176, 128, 66)
    m.ball(Q(0, 0.2, -0.01), (0.4, 0.028, 0.37), col, R, hat)
    m.tube([Q(0, 0.2, -0.01), Q(0, 0.42 if boss else 0.33, -0.02)], [0.22, 0.19], col, 20, hat)
    m.tube([Q(math.cos(a)*0.222, 0.245, math.sin(a)*0.222) for a in np.linspace(0, math.tau, 25)], 0.022, (180, 48, 46), 6, caps=False)

def money(m, x, z, n=3):
    for i in range(n):
        m.box((x, 0.03 + i*0.055, z), (0.34, 0.045, 0.18), (96, 170, 100), rot(i*0.25))
        m.box((x, 0.03 + i*0.055, z), (0.07, 0.05, 0.19), (238, 232, 214), rot(i*0.25))

# ================== ДЕКОРАЦИИ ФЕРМЫ ==================
def farm():
    m = Mesh(); rnd = random.Random(5)
    m.poly([(-90,0,-30), (-90,0,90), (90,0,90), (90,0,-30)], (112, 160, 74), oid=1, flag=2)
    m.poly([(-1.6,0.004,-8), (-1.6,0.004,14), (1.6,0.004,14), (1.6,0.004,-8)], (176, 138, 96), oid=2, flag=2)
    for side in (-1, 1):
        for row in range(5):
            x = side*(2.3 + row*0.85)
            m.poly([(x-0.28,0.008,-4), (x-0.28,0.008,14), (x+0.28,0.008,14), (x+0.28,0.008,-4)], (126, 90, 60), oid=3, flag=2)
            for k in range(22):
                z = -2 + k*0.72 + rnd.uniform(-.1,.1)
                for a in (-0.7, 0, 0.7):
                    m.tube([A(x,0,z), A(x+a*0.13, 0.26 + rnd.uniform(0,.1), z)], [0.03, 0.005], (70, 138, 60), 4, oid=4, caps=False)
    bid = m.n; m.n += 1
    m.box((-6.5, 1.8, 18), (6, 3.6, 4), (178, 70, 58), oid=bid)
    m.slab([(-9.8,3.6,15.7), (-3.2,3.6,15.7), (-6.5,5.8,15.7)], A(0,0,4.6), (92, 62, 60))
    m.box((-6.5, 1.15, 15.93), (2.0, 2.3, 0.1), (104, 58, 44))
    for a in (0.85, -0.85): m.box((-6.5, 1.15, 15.85), (2.8, 0.12, 0.05), (232, 224, 206), rot(0, 0, a))
    for x in (-8.6, -4.4): m.box((x, 2.3, 15.93), (0.8, 0.8, 0.08), (250, 220, 130))
    m.tube([A(7,0,17), A(7,4.6,17)], 1.1, (188, 190, 196), 24, caps=False); m.ball(A(7,4.6,17), (1.1,0.9,1.1), (150, 80, 66), top=0.0)
    for x, y, z in ((3.6,0.55,9), (4.8,0.55,9.6), (4.1,1.45,9.3)):
        m.tube([A(x-0.55,y,z), A(x+0.55,y,z)], 0.52, (226, 190, 90), 18)
        for dx in (-0.25, 0.25): m.tube([A(x+dx, y+math.sin(a)*0.53, z+math.cos(a)*0.53) for a in np.linspace(0, math.tau, 19)], 0.025, (150, 110, 50), 5, caps=False)
    for x in np.arange(-22, 22.1, 1.3): m.box((x, 0.5, 21), (0.14, 1.0, 0.14), (140, 102, 70))
    for y in (0.4, 0.8): m.box((0, y, 21), (44, 0.09, 0.07), (160, 120, 84))
    for i in range(34):
        x = -28 + i*1.7 + rnd.uniform(-.4,.4); z = rnd.uniform(26, 34)
        m.tube([A(x,0,z), A(x,1.2,z)], 0.16, (96, 66, 46), 8, caps=False)
        for dx, y, r in ((0,2.0,0.95), (-0.5,1.5,0.65), (0.55,1.55,0.7)):
            m.ball(A(x+dx,y,z), r, rnd.choice(((64,122,66),(88,140,70),(196,150,60))), flag=2, q=(12,8))
    for x, y, z in ((-9,9,40), (5,11,45), (14,8,38)):
        for dx, r in ((-1.2,1.0), (0,1.5), (1.3,1.1)): m.ball(A(x+dx,y,z), (r*1.2, r*0.7, r), (250, 248, 244), flag=3, q=(14,9))
    return m

def office():
    m = Mesh()
    for i in range(-9, 9):
        m.poly([(i*0.55,0,-7), (i*0.55,0,5.2), (i*0.55+0.55,0,5.2), (i*0.55+0.55,0,-7)], (150, 104, 68) if i % 2 else (134, 92, 60), oid=1, flag=2)
    m.poly([(-8,0,5.2), (-8,8,5.2), (8,8,5.2), (8,0,5.2)], (132, 158, 140), oid=2, flag=2)
    m.box((0, 0.6, 5.12), (16, 1.2, 0.08), (128, 90, 62))
    m.box((-2.0, 3.0, 5.1), (1.6, 1.8, 0.06), (170, 214, 240))
    for dx, dy, w, h in ((0,0,0.08,1.8), (0,0,1.6,0.08), (0,0.92,1.75,0.12), (0,-0.92,1.75,0.12), (-0.82,0,0.12,1.95), (0.82,0,0.12,1.95)):
        m.box((-2.0+dx, 3.0+dy, 5.04), (w, h, 0.08), (246, 240, 228))
    m.box((1.7, 3.2, 5.1), (1.1, 1.3, 0.08), (226, 184, 74)); m.box((1.7, 3.2, 5.04), (0.88, 1.08, 0.05), (246, 240, 224))
    m.ball(A(1.7, 3.14, 4.99), (0.22, 0.24, 0.04), (206, 174, 122)); m.ball(A(1.7, 3.36, 4.95), (0.34, 0.05, 0.03), (60, 50, 56))
    for s in (-1, 1): m.ball(A(1.7+s*0.08, 3.17, 4.93), 0.03, (40, 30, 36))
    for x in (-3.6, 3.4):
        m.box((x, 1.0, 4.7), (1.0, 2.0, 0.7), (112, 120, 136))
        for k in range(4):
            m.box((x, 0.28+k*0.48, 4.33), (0.86, 0.4, 0.04), (138, 146, 162)); m.box((x, 0.28+k*0.48, 4.29), (0.24, 0.06, 0.04), DARK)
    m.tube([A(2.55,0,3.9), A(2.55,0.5,3.9)], 0.22, (180, 100, 70), 14)
    for i in range(9): m.tube([A(2.55,0.5,3.9), A(2.55+math.cos(i*0.7)*0.4, 1.0+0.2*(i % 3), 3.9+math.sin(i*0.7)*0.3)], [0.07, 0.01], (66, 134, 70), 6)
    return m

def desk(m, x, z, papers=0):
    m.box((x, 0.84, z), (1.7, 0.1, 0.7), (112, 70, 46))
    m.box((x, 0.42, z-0.3), (1.6, 0.76, 0.06), (132, 86, 58))
    for i in range(papers): m.box((x-0.55, 0.92+i*0.03, z), (0.36, 0.024, 0.28), (246, 242, 232), rot(math.sin(i*5)*0.2))
    m.ball(A(x+0.55, 0.95, z), (0.07, 0.07, 0.07), (200, 60, 60))

# ================== СЦЕНЫ ==================
def K(p, a, b): k = smooth(p); return tuple(lerp(x, y, k) for x, y in zip(a, b))
INDOOR = ("salary", "boss", "talk")
def scene(m, kind, p, t):
    face = lambda role, dx=0.0, dist=1.9: (tuple(HEADS[role] + A(dx, 0.05, -dist)), tuple(HEADS[role] + A(0, -0.04, 0)))
    crow = lambda x, z, dx=0.3, dist=2.0: ((x+dx, 1.75, z-dist), (x, 1.58, z))
    if kind == "hook":
        scarecrow(m, 0, 3.0, t, boss=True)
        for role, x, s in (("farmer", -1.25, 1), ("math", 1.25, -1)):
            person(m, role, x, 3.5, pose(lh=(-0.25,1.15,0.3), rh=(0.25,1.15,0.3), mood="smile" if p < 0.5 else "worry", turn=s*0.6, lean=s*0.09, nod=0.2), t, yaw=s*0.55)
        if p > 0.55: return crow(0, 3.0, -0.35, 1.9)
        return K(p/0.55, (-2.2, 1.0, -1.8), (0.2, 1.7, -2.0)), (0, 1.35, 3.0)
    if kind == "joke":
        scarecrow(m, 1.0, 3.6, t)
        person(m, "farmer", -0.55, 3.0, keys([(0, pose(rh=(0.65,1.55,0.1), turn=0.5, mood="smile")),
            (0.3, pose(lh=(-0.15,1.15,0.35), rh=(0.15,1.2,0.35), nod=0.3, mood="smile")),
            (0.75, pose(lh=(-0.65,1.25,0.2), rh=(0.65,1.25,0.2), tilt=0.16, mood="grin"))], p), t, yaw=0.2)
        if p < 0.62: m.box((-0.55, 1.17, 2.6), (0.34, 0.42, 0.03), (246, 242, 232), rot(0, 0.5, 0))
        if 0.76 < p: return face("farmer", 0.3)
        return K(p, (1.8, 1.9, -2.2), (-0.5, 1.6, -1.6)), (0.15, 1.3, 3.2)
    if kind == "salary":
        desk(m, 0, 2.2, papers=5)
        person(m, "math", 0, 2.9, keys([(0, pose(lh=(-0.2,0.98,0.45), rh=(0.2,0.98,0.45), nod=0.35, mood="think")),
            (0.45, pose(lh=(-0.2,0.98,0.45), rh=(0.45,1.5,0.35), mood="smile")),
            (0.7, pose(lh=(-0.2,0.98,0.45), rh=(0.15,0.98,0.5), nod=0.3, mood="smile"))], p), t)
        money(m, 0.0, 0, 0)
        for i in range(int(2 + 5*smooth(p))): m.box((0.6, 0.91+i*0.05, 2.1), (0.34, 0.045, 0.18), (96, 170, 100), rot(i*0.2))
        if 0.5 < p < 0.72: return face("math", 0.3)
        return K(p, (-1.3, 2.0, -1.6), (0.9, 1.9, -1.2)), (0.1, 1.3, 2.6)
    if kind == "best":
        scarecrow(m, 0, 3.2, t)
        for i in range(5):
            ph = t*2.4 + i*1.3
            bx, by, bz = math.cos(ph*0.5+i)*1.5, 2.1 + math.sin(ph*0.7+i)*0.35, 3.2 + math.sin(ph*0.5+i)*0.9
            if i == 0: bx, by, bz = 0.55, 1.35, 3.1
            m.ball(A(bx,by,bz), (0.09,0.075,0.12), (34, 32, 44)); m.ball(A(bx,by+0.06,bz-0.1), 0.055, (34, 32, 44))
            m.tube([A(bx,by+0.05,bz-0.15), A(bx,by+0.035,bz-0.22)], [0.022, 0.003], (240, 176, 50), 6)
            f = math.sin(t*18+i)*0.11 if i else 0
            for s in (-1, 1): m.tube([A(bx,by+0.02,bz), A(bx+s*0.2, by+f, bz+0.03)], [0.045, 0.008], (50, 46, 62), 6)
        if p > 0.66: return crow(0, 3.2, 0.4)
        return K(p/0.66, (-1.5, 1.2, -1.4), (1.2, 2.2, -1.6)), (0, 1.45, 3.2)
    if kind == "promote":
        up = p > 0.55
        scarecrow(m, 0, 3.3, t, boss=up)
        person(m, "math", -1.15, 3.0, keys([(0, pose(lh=(-0.2,1.15,0.3), rh=(0.2,1.15,0.3), turn=0.5, mood="smile")),
            (0.55, pose(lh=(-0.55,1.75,0.2), rh=(0.55,1.75,0.2), mood="grin"))], p), t, yaw=0.35)
        clap = abs(math.sin(t*11))*0.14
        person(m, "farmer", 1.15, 3.0, pose(lh=(-0.05-clap,1.2,0.4), rh=(0.05+clap,1.2,0.4), turn=-0.5, mood="grin" if up else "smile"), t, yaw=-0.35)
        if up:
            rnd = random.Random(9)
            for i in range(90):
                x, z, y = rnd.uniform(-2,2), rnd.uniform(2,4.5), (rnd.uniform(0,3.4) - t*0.8) % 3.4
                m.box((x, y, z), (0.05, 0.02, 0.05), rnd.choice(((240,80,80),(250,206,60),(80,180,240),(120,210,110))), rot(t*3+i, t*2, i))
        if up and p > 0.76: return crow(0, 3.3, -0.3, 1.9)
        return K(p, (0, 1.6, -3.0), (0, 2.0, -2.0)), (0, 1.35, 3.2)
    if kind == "boss":
        scarecrow(m, 0, 3.0, t, boss=True, pole=False, lift=-0.05)
        desk(m, 0, 2.45, papers=int(2 + 12*smooth(p)))
        person(m, "farmer", -1.35, 2.6, keys([(0, pose(lh=(-0.2,1.1,0.4), rh=(0.55,1.15,0.4), turn=0.7, lean=0.1, nod=0.2, mood="worry")),
            (0.5, pose(lh=(-0.4,0.8,0.1), rh=(0.4,0.8,0.1), turn=0.6, mood="calm")),
            (0.72, pose(rh=(0.25,1.7,0.3), turn=0.7, lean=0.08, mood="grin"))], p), t, yaw=0.75)
        m.box((0.5, 0.9, 2.3), (0.3, 0.02, 0.24), (246, 242, 232))
        if 0.5 < p < 0.78: return crow(0, 3.0, 0.25, 1.7)
        return K(p, (1.6, 2.2, -1.6), (-0.6, 1.9, -1.4)), (-0.15, 1.3, 2.7)
    if kind == "profit":
        scarecrow(m, 0, 3.4, t, boss=True)
        for i in range(int(3 + 24*smooth(p))):
            money(m, -1.3 + (i % 7)*0.43, 2.5 + (i % 3)*0.2, 1 + i % 4)
        for role, x, s in (("farmer", -1.3, 1), ("math", 1.3, -1)):
            hop = abs(math.sin(t*9 + x))
            person(m, role, x, 3.4, pose(lh=(-0.55,1.6+hop*0.2,0.2), rh=(0.55,1.6+hop*0.2,0.2), mood="grin", crouch=hop*0.05, turn=s*0.2), t, yaw=s*0.15)
        if p > 0.68: return face("farmer", 0.35)
        return K(p/0.68, (-1.8, 2.6, -2.6), (1.0, 1.9, -2.8)), (0, 1.1, 3.0)
    if kind == "check":
        scarecrow(m, 2.0, 5.0, t, boss=True)
        w = p < 0.45
        person(m, "inspector", lerp(-3.0, -0.55, min(1, p/0.45)), 3.0, pose(lh=(-0.25,1.0,0.35), mood="calm", turn=0.3) if w else
               pose(lh=(-0.25,1.0,0.35), rh=(0.55,1.6,0.35), lean=0.08, turn=0.2, mood="smug"), t, yaw=0.5 if w else 0.15, walk=w)
        person(m, "farmer", 0.85, 3.2, keys([(0, pose(turn=-0.5, mood="worry")),
            (0.5, pose(lh=(-0.2,1.72,0.25), rh=(0.2,1.72,0.25), lean=0.08, crouch=0.09, mood="shock", turn=-0.3))], p), t, yaw=-0.3)
        if 0.62 < p < 0.82: return face("farmer", -0.35)
        return K(p, (-2.4, 1.6, -2.2), (0.6, 2.0, -2.8)), (0.1, 1.3, 3.3)
    if kind == "talk":
        scarecrow(m, 0.75, 3.0, t, boss=True, pole=False, lift=-0.05, yaw=-0.25)
        desk(m, 0.75, 2.45, papers=9)
        person(m, "inspector", -0.75, 2.7, keys([(0, pose(rh=(0.6,1.4,0.35), turn=0.6, mood="smug")),
            (0.25, pose(lh=(-0.6,1.5,0.3), rh=(0.6,1.5,0.3), turn=0.6, mood="grin", tilt=0.15)),
            (0.45, pose(rh=(0.2,1.6,0.35), turn=0.6, mood="think", nod=0.2)),
            (0.65, pose(lh=(-0.1,1.2,0.35), rh=(0.1,1.2,0.35), turn=0.5, mood="grin", nod=0.25))], p), t, yaw=0.6)
        if 0.45 < p < 0.62: return crow(0.75, 3.0, -0.5, 1.7)
        if p > 0.74: return face("inspector", 0.5)
        return K(p, (-0.6, 1.8, -1.9), (0.5, 1.9, -1.7)), (0.05, 1.35, 2.7)
    scarecrow(m, 0.95, 3.6, t, boss=True)
    person(m, "farmer", lerp(-0.6, -0.95, smooth(p)), 3.0, keys([(0, pose(mood="shock", turn=0.5)),
        (0.4, pose(lh=(-0.3,0.75,0.1), rh=(0.3,0.75,0.1), nod=0.4, lean=-0.04, crouch=0.07, mood="worry", turn=0.2))], p), t, yaw=0.1)
    if p < 0.38: return face("farmer", 0.3, 1.8)
    return K((p-0.38)/0.62, (-0.4, 1.7, -0.6), (0.2, 2.6, -3.4)), (0.1, 1.25, 3.2)

# ================== РЕНДЕР ==================
def load():
    src = os.path.join(HERE, "render3d.cpp"); lib = os.path.abspath("tmp/render3d" + (".dll" if os.name == "nt" else ".so"))
    os.makedirs("tmp", exist_ok=True)
    subprocess.run(["g++", "-O3", "-ffast-math", "-shared", "-fPIC", src, "-o", lib], check=True)
    fn = ctypes.CDLL(lib).render; fn.argtypes = [ctypes.c_void_p]*4 + [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    return fn

STATIC = {}
def frame(fn, tl, i):
    now = i/FPS
    for start, dur, kind, words in tl:
        if now < start+dur: break
    local = now-start; p = local/dur
    loc = "room" if kind in INDOOR else "field"
    m = Mesh(); m.n = 100000; HEADS.clear()
    eye, tgt = scene(m, kind, p, now)
    if loc not in STATIC: STATIC[loc] = (office() if loc == "room" else farm()).arrays()
    bg = STATIC[loc]
    arr = [np.ascontiguousarray(np.concatenate([a, b])) for a, b in zip(bg, m.arrays())]
    sky = {"field": ((92,156,232), (255,214,176), 24, 90, .60, .55), "room": ((90,74,62), (120,100,80), 40, 80, .58, .52),
           "sea": ((10,14,40), (62,76,122), 30, 110, .48, .48)}[loc]
    sun = {"field": (-0.45, 0.75, -0.5), "room": (-0.25, 0.8, -0.55), "sea": (0.5, 0.65, -0.35)}[loc]
    punch = 1 + 0.06*max(0, 1-local/0.2)**2
    cam = np.array([*eye, *tgt, RW*1.55*punch, *sun, *sky[0], *sky[1], sky[2], sky[3], sky[4], sky[5]], np.float32)
    out = np.empty((RH, RW, 3), np.uint8)
    fn(*[a.ctypes.data for a in arr], len(arr[0]), cam.ctypes.data, RW, RH, out.ctypes.data)
    img = Image.fromarray(out).resize((W, H), Image.LANCZOS)
    said = [w for w in words if w[0] <= local]
    if said:
        d = ImageDraw.Draw(img); word = said[-1][2].upper()
        size = int(96*(0.75 + 0.25*min(1, (local-said[-1][0])/0.1)))
        f = ImageFont.truetype(FONT, size); wd = d.textlength(word, font=f)
        if wd > W*0.88: f = ImageFont.truetype(FONT, int(size*W*0.88/wd))
        d.text((W/2, H*0.8), word, font=f, anchor="mm", fill=(255, 222, 40), stroke_width=8, stroke_fill=(30, 26, 40))
    return img

def audio(tl, total, path):
    SR = 44100; n = int(total*SR); mix = np.zeros(n); tt = np.arange(int(0.5*SR))/SR; tp = tt[:int(0.06*SR)]
    def put(at, sig):
        a = int(at*SR); k = min(len(sig), n-a)
        if k > 0: mix[a:a+k] += sig[:k]
    ch = [(220,261.6,329.6), (174.6,220,261.6), (196,246.9,293.7), (164.8,207.7,246.9)]
    for i in range(int(total/0.3)+1): put(i*0.3, 0.12*np.sin(2*np.pi*ch[(i//8)%4][i%3]*tt)*np.exp(-6*tt)*np.minimum(1, tt/0.01))
    for start, dur, kind, words in tl:
        for w in words: put(start+w[0], 0.18*np.sin(2*np.pi*(500+3000*tp)*tp)*np.exp(-60*tp))
    with wave.open(path, "wb") as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(SR); f.writeframes((np.clip(mix,-1,1)*32767).astype(np.int16).tobytes())

def encode(ff, fn, tl, a, b, path):
    pr = subprocess.Popen([ff, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                           "-c:v", "libx264", "-crf", "19", "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)
    for i in range(a, b): pr.stdin.write(frame(fn, tl, i).tobytes())
    pr.stdin.close()
    if pr.wait(): raise SystemExit("ошибка ffmpeg")

def finish(ff, tl, total, parts):
    audio(tl, total, "tmp/a.wav")
    open("tmp/list.txt", "w").write("".join(f"file '{os.path.abspath(p)}'\n" for p in parts))
    subprocess.run([ff, "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", "tmp/list.txt", "-i", "tmp/a.wav",
                    "-c:v", "copy", "-c:a", "aac", "-shortest", os.path.join(HERE, "scarecrow.mp4")], check=True)

if __name__ == "__main__":
    ff = imageio_ffmpeg.get_ffmpeg_exe(); tl, total = timeline(); fn = load()
    encode(ff, fn, tl, 0, int(total*FPS), "tmp/all.mp4"); finish(ff, tl, total, ["tmp/all.mp4"])
    print("Готово: scarecrow.mp4")
