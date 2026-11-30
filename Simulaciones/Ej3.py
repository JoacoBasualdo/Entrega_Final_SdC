"""
Ejercicio 3 - Lugar de raíces del sistema compensado del punto 2
L(s) = C(s) G(s)H(s),  C(s) = K (s + 0.01)/s^2,  retardo por Padé de orden 1

En forma de polos y ceros:
    L(s) = -800 K (s + 0.01)(s - 0.1) / [ s^2 (s + 0.1)(s + 80) ]
El signo negativo (cero de fase no mínima de Padé) hace que, para K > 0,
el lugar sea el COMPLEMENTARIO (condición de ángulo de 0°).
"""
import numpy as np
import matplotlib.pyplot as plt

# ---------------- Polinomios ----------------
N = np.polymul([1, 0.01], [1, -0.1])                         # ceros
D = np.polymul(np.polymul([1, 0, 0], [1, 0.1]), [1, 80])     # polos
polos, ceros = np.roots(D), np.roots(N)

# Ecuación característica: D(s) - 800 K N(s) = 0
def raices(K):
    return np.roots(np.polysub(D, 800 * K * N))

# ---------------- Cálculos clave ----------------
n, m = len(polos), len(ceros)
centroide = (polos.sum() - ceros.sum()).real / (n - m)
print(f"Polos: {np.round(polos.real, 3)}   Ceros: {np.round(ceros.real, 3)}")
print(f"Asíntotas: {n-m}, ángulos 0° y 180°, centroide = {centroide:.3f}")

# Puntos de ruptura: dK/ds = 0, con K(s) = D(s) / (800 N(s))
P = np.polysub(np.polymul(np.polyder(D), N), np.polymul(D, np.polyder(N)))
for r in np.roots(P):
    if abs(r.imag) < 1e-9:
        Kr = np.polyval(D, r.real) / (800 * np.polyval(N, r.real))
        estado = "válido" if Kr > 0 else "descartado (K < 0)"
        print(f"Candidato a ruptura s = {r.real:8.4f}  K = {Kr:9.5f}  -> {estado}")

s_rup = [r.real for r in np.roots(P) if abs(r.imag) < 1e-9 and r.real > 0.1][0]
K_rup = np.polyval(D, s_rup) / (800 * np.polyval(N, s_rup))

# Cruce con el eje imaginario (Routh)
b1_crit = 1.00125 / 9
K_crit = (1 - b1_crit) / 100.11236
w_crit = np.sqrt(0.1 * K_crit / b1_crit)
print(f"Cruce eje jw: K = {K_crit:.6f}, w = ±{w_crit:.4f} rad/s")

# Punto de diseño del ejercicio 2
K_dis = 0.0025
p_dis = raices(K_dis)
print(f"Polos con K = {K_dis}: {np.round(p_dis, 4)}")

# ---------------- Trazado del lugar ----------------
Ks = np.concatenate([np.logspace(-8, 0, 4000), np.logspace(0, 4, 500)])
R = np.array([raices(K) for K in Ks])

def graficar(ax, xlim, ylim, titulo, anotar):
    ax.plot(R.real.ravel(), R.imag.ravel(), ".", ms=1.5, color="C0")
    ax.plot(polos.real, polos.imag, "x", ms=10, mew=2, color="C3", label="Polos")
    ax.plot(ceros.real, ceros.imag, "o", ms=9, mfc="none", mew=2, color="C2", label="Ceros")
    ax.axhline(0, color="k", lw=0.6); ax.axvline(0, color="k", lw=0.6)
    ax.set(xlim=xlim, ylim=ylim, title=titulo, xlabel="Re(s)", ylabel="Im(s)")
    ax.grid(alpha=0.3)
    if anotar:
        ax.plot([0, 0], [w_crit, -w_crit], "D", color="C1", ms=7,
                label=f"Cruce jω: K = {K_crit:.5f}")
        ax.plot(s_rup, 0, "s", color="C4", ms=7,
                label=f"Ruptura: s = {s_rup:.3f}")
        ax.plot(p_dis.real, p_dis.imag, "*", color="k", ms=11,
                label=f"Diseño punto 2: K = {K_dis}")
    ax.legend(loc="lower left", fontsize=9)

fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.5))
graficar(a, (-100, 10), (-0.6, 0.6), "Lugar de raíces – vista general", False)
a.annotate("Asíntota hacia −∞", xy=(-95, 0), xytext=(-90, 0.3),
           arrowprops=dict(arrowstyle="->"))
graficar(b, (-0.15, 0.35), (-0.2, 0.2), "Detalle cerca del origen", True)
b.annotate("Asíntota hacia +∞", xy=(0.33, 0), xytext=(0.22, 0.12),
           arrowprops=dict(arrowstyle="->"))
b.text(0.33, -0.17, "Semiplano inestable →", ha="right", fontsize=9)
fig.suptitle(r"$L(s) = -800K\,\frac{(s+0{,}01)(s-0{,}1)}{s^2(s+0{,}1)(s+80)}$, $K > 0$",
             fontsize=13)
fig.tight_layout()
plt.show()