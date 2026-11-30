"""Ejercicio 5 - Compensación adicional (red de adelanto + prefiltro)."""
import numpy as np, control as ct, matplotlib.pyplot as plt
from scipy.optimize import brentq
from scipy.signal import cont2discrete
import os

CARPETA = "Imagenes"
os.makedirs(CARPETA, exist_ok=True)

S = ct.tf('s')
L_ret, tau, Kdc = 20.0, 0.0125, 10.0

# ---------- Especificaciones -> polos deseados ----------
Mp, ts = 0.10, 120.0
zeta = -np.log(Mp)/np.sqrt(np.pi**2 + np.log(Mp)**2)
sig = 4/ts
wn = sig/zeta
wd = wn*np.sqrt(1-zeta**2)
sd = complex(-sig, wd)
print(f"zeta={zeta:.4f} sigma={sig:.5f} wn={wn:.5f} wd={wd:.5f}")

# ---------- Condición de ángulo ----------
def G_exact(s):  return Kdc*np.exp(-s*L_ret)/(1+tau*s)
def G_pade1(s):  return -800*(s-0.1)/((s+0.1)*(s+80))
def C2(s):       return (s+0.01)/s**2          # estructura del punto 2 (sin K)

zc = 0.1
def lead_design(Gfun, label):
    L0 = C2(sd)*Gfun(sd)
    ang = np.degrees(np.angle(L0))
    phi = (180-ang+180) % 360 - 180
    p = brentq(lambda p: np.angle(sd+zc)-np.angle(sd+p)-np.radians(phi), zc+1e-9, 50)
    K = 1/abs(L0*(sd+zc)/(sd+p))
    print(f"[{label}] ang L0={ang:.2f}°  deficit={phi:.2f}°  p={p:.4f}  K={K:.6f}")
    print(f"   |G(sd)|={abs(Gfun(sd)):.4f}  ang G={np.degrees(np.angle(Gfun(sd))):.2f}°  "
          f"ang C2={np.degrees(np.angle(C2(sd))):.2f}° |C2|={abs(C2(sd)):.3f}")
    print(f"   ang cero={np.degrees(np.angle(sd+zc)):.2f}° ang polo={np.degrees(np.angle(sd+p)):.2f}° "
          f"|sd+zc|={abs(sd+zc):.5f} |sd+p|={abs(sd+p):.5f}")
    return p, K

p1, K1 = lead_design(G_pade1, "Padé 1")
pe, Ke = lead_design(G_exact, "retardo exacto")
print("phase error Padé1 vs exact at wd:",
      np.degrees(np.angle(G_pade1(sd)) - np.angle(G_exact(sd))))

# ---------- Modelos para simular ----------
num, den = ct.pade(L_ret, 10)
G10 = Kdc*ct.tf(num, den)/(1+tau*S)         # "retardo exacto" (Padé orden 10)
def Cfun(K, p): return K*(S+0.01)/S**2*(S+zc)/(S+p)

C_p2 = 0.0025*(S+0.01)/S**2                 # diseño del punto 2
C_5 = Cfun(Ke, pe)
T_p2 = ct.feedback(C_p2*G10, 1)
T_5 = ct.feedback(C_5*G10, 1)
pl = ct.poles(T_5)
print("polos LC (Padé10) dominantes:", np.sort_complex(pl[pl.real > -0.2]))
p3 = -pl[(abs(pl.imag) < 1e-9) & (pl.real > -0.05) & (pl.real < 0)][0].real
print("polo real lento p3 =", p3)
F = (0.01/p3)*(S+p3)/(S+0.01)
Tf_5 = F*T_5
print("F(s) = ", F)
print("error rampa 2DOF = 1/0.01 - 1/p3 =", 1/0.01-1/p3)

t = np.linspace(0, 600, 60001)
def info(sys):
    i = ct.step_info(sys, T=t, SettlingTimeThreshold=0.02)
    return i['Overshoot'], i['SettlingTime'], i['PeakTime']
for name, sys in [("punto 2", T_p2), ("adelanto 1GDL", T_5), ("adelanto+prefiltro", Tf_5)]:
    print(name, "Mp=%.2f%% ts=%.1f tp=%.1f" % info(sys))
# diseño con Padé 1 verificado en planta "exacta"
T_51 = ct.feedback(Cfun(K1, p1)*G10, 1); pl1 = ct.poles(T_51)
p31 = -pl1[(abs(pl1.imag) < 1e-9) & (pl1.real > -0.05) & (pl1.real < 0)][0].real
print("diseño Padé1 en planta real: 1GDL Mp=%.2f ts=%.1f tp=%.1f" % info(T_51),
      " 2GDL Mp=%.2f ts=%.1f tp=%.1f" % info((0.01/p31)*(S+p31)/(S+0.01)*T_51))

# ---------- Verificación con retardo puro exacto (simulación discreta) ----------
dt = 1e-3; N = int(600/dt); nd = int(L_ret/dt)
def disc(sys):
    ss = ct.ss(sys); A, B, Cm, D, _ = cont2discrete((ss.A, ss.B, ss.C, ss.D), dt, 'zoh')
    return A, B, Cm, D
Ac, Bc, Cc, Dc = disc(C_5); Ap, Bp, Cp, Dp = disc(Kdc/(1+tau*S)); Af, Bf, Cf, Df = disc(F)
xc = np.zeros((Ac.shape[0], 1)); xp = np.zeros((Ap.shape[0], 1)); xf = np.zeros((Af.shape[0], 1))
buf = np.zeros(nd); y = np.zeros(N); yr = np.zeros(N)
print("Simulando con retardo exacto (puede tardar ~1 min)...")
for k in range(N):
    r = (Cf@xf + Df*1.0).item(); xf = Af@xf + Bf*1.0
    ym = buf[k % nd]                         # medición retardada 20 s
    e = r - ym
    u = (Cc@xc + Dc*e).item(); xc = Ac@xc + Bc*e
    yk = (Cp@xp).item(); xp = Ap@xp + Bp*u
    buf[k % nd] = yk; y[k] = ym; yr[k] = yk
te = np.arange(N)*dt
yf = y[-1]; Mp_e = (y.max()-1)*100
idx = np.where(abs(y-1) > 0.02)[0]; ts_e = te[idx[-1]+1]
idx2=np.where(abs(yr-1)>0.02)[0]; print("temp real: ts=%.1f tp=%.1f"%(te[idx2[-1]+1],te[yr.argmax()]))
print("RETARDO EXACTO 2GDL (medida): Mp=%.2f%% ts=%.1f s tp=%.1f s y(600)=%.4f" % (Mp_e, ts_e, te[y.argmax()], yf))

# ---------- Figura 1: respuesta al escalón ----------
fig, ax = plt.subplots(figsize=(10, 5))
for sys, lab, st in [(T_p2, "Punto 2 (K=0,0025)", ':'), (T_5, "Punto 2 + adelanto (1 GDL)", '--'),
                     (Tf_5, "Punto 2 + adelanto + prefiltro (2 GDL)", '-')]:
    _, yy = ct.step_response(sys, T=t); ax.plot(t, yy, st, lw=1.8, label=lab)
ax.plot(te[::4000], y[::4000], 'ko', ms=4, mfc='none', label="2 GDL con retardo exacto")
ax.axhline(1.10, color='r', lw=0.8, ls='--'); ax.text(560, 1.115, "+10 %", color='r')
ax.axhspan(0.98, 1.02, color='g', alpha=0.15, label="Banda ±2 %")
ax.axvline(120, color='g', lw=0.8, ls='--'); ax.text(123, 0.1, "120 s", color='g')
ax.set_xlabel("t [s]"); ax.set_ylabel("y(t)"); ax.set_xlim(0, 600); ax.grid(alpha=0.3)
ax.legend(loc='lower right'); ax.set_title("Respuesta al escalón unitario a lazo cerrado")
fig.tight_layout(); fig.savefig(os.path.join(CARPETA, "Sim6.png"), dpi=200)
print("Guardado:", os.path.abspath(os.path.join(CARPETA, "Sim6.png")))

# ---------- Figura 2: lugar de raíces nuevo (detalle) ----------
Lol = (S+0.01)/S**2*(S+zc)/(S+pe)*G10
nl = np.array(Lol.num[0][0]); dl = np.array(Lol.den[0][0])
Ks = np.concatenate([np.linspace(0, 0.012, 3000)])
fig, ax = plt.subplots(figsize=(7, 6))
for k in Ks:
    r = np.roots(np.polyadd(dl, k*nl)); ax.plot(r.real, r.imag, 'b.', ms=1)
ax.plot([0], [0], 'kx', ms=10, label="Polo doble (integradores)")
ax.plot([-pe], [0], 'bx', ms=10, label=f"Polo adelanto −{pe:.4f}")
ax.plot([-0.01, -zc], [0, 0], 'ko', mfc='none', ms=9, label="Ceros −0,01 y −0,1")
rd = np.roots(np.polyadd(dl, Ke*nl))
ax.plot(rd.real, rd.imag, 'r*', ms=12, label=f"Polos LC con K={Ke:.6f}")
th = np.linspace(0, 0.15, 2); a = np.arccos(zeta)
ax.plot(-th*np.cos(a), th*np.sin(a), 'g--', lw=0.8, label="ζ = 0,591 (Mp 10 %)")
ax.plot(-th*np.cos(a), -th*np.sin(a), 'g--', lw=0.8)
ax.axvline(-sig, color='m', ls='--', lw=0.8, label="σ = −1/30 (ts 120 s)")
ax.set_xlim(-0.16, 0.06); ax.set_ylim(-0.12, 0.12); ax.grid(alpha=0.3)
ax.axhline(0, color='k', lw=0.5); ax.axvline(0, color='k', lw=0.5)
ax.set_xlabel("Re"); ax.set_ylabel("Im"); ax.legend(loc='lower left', fontsize=8)
ax.set_title("Lugar de raíces con la red de adelanto (detalle)")
fig.tight_layout(); fig.savefig(os.path.join(CARPETA, "Sim7.png"), dpi=200)
print("Guardado:", os.path.abspath(os.path.join(CARPETA, "Sim7.png")))
# rango de estabilidad nuevo
Kg = np.linspace(1e-5, 0.02, 4000)
mr = np.array([max(np.roots(np.polyadd(dl, k*nl)).real) for k in Kg])
Kmax = Kg[np.where(mr >= 0)[0][0]]; print("Kmax nuevo =", Kmax, " MG =", Kmax/Ke, 20*np.log10(Kmax/Ke), "dB")

# ---------- Figura 3: error a la rampa ----------
tr = np.linspace(0, 1000, 100001)
fig, ax = plt.subplots(figsize=(10, 4))
for sys, lab, st in [(T_5, "1 GDL (sin prefiltro)", '--'), (Tf_5, "2 GDL (con prefiltro)", '-')]:
    _, yy = ct.forced_response(sys, T=tr, U=tr); ax.plot(tr, tr-yy, st, lw=1.8, label=lab)
ax.set_xlabel("t [s]"); ax.set_ylabel("e(t) = r(t) − y(t)"); ax.grid(alpha=0.3); ax.legend()
ax.set_title("Error ante rampa unitaria")
fig.tight_layout(); fig.savefig(os.path.join(CARPETA, "Sim8.png"), dpi=200)
print("Guardado:", os.path.abspath(os.path.join(CARPETA, "Sim8.png")))

plt.show()