"""
Ejercicio 4 - Rango de estabilidad con ganancia variable
L(s) = K (s + 0.01)/s^2 * 10 (1 - 10 s) / ((1 + 0.0125 s)(1 + 10 s))
Polinomio característico: 0.125 s^4 + 10.0125 s^3 + (1-100K) s^2 + 9K s + 0.1K
"""
import numpy as np
import matplotlib.pyplot as plt
import control as ct

# ---------------- Límites obtenidos por Routh ----------------
b1 = lambda K: 1 - 100.11236 * K
K_b1 = 1 / 100.11236                       # b1 > 0
K_c1 = (1 - 1.00125 / 9) / 100.11236       # c1 > 0
print(f"Condición b1 > 0: K < {K_b1:.6f}")
print(f"Condición c1 > 0: K < {K_c1:.6f}")
print(f"Rango de estabilidad: 0 < K < {min(K_b1, K_c1):.6f}")

K_dis = 0.0025
MG = K_c1 / K_dis
print(f"Margen de ganancia del diseño: {MG:.2f} veces = {20*np.log10(MG):.1f} dB")

# ---------------- Verificación numérica ----------------
def polinomio(K):
    return [0.125, 10.0125, 1 - 100 * K, 9 * K, 0.1 * K]

Ks = np.linspace(-0.002, 0.012, 2000)
max_re = np.array([np.roots(polinomio(K)).real.max() for K in Ks])
K_num = Ks[(Ks > 0) & (max_re >= 0)][0]
print(f"Verificación numérica: el sistema se vuelve inestable en K ≈ {K_num:.5f}")

# ---------------- Planta y lazo cerrado ----------------
num_p, den_p = ct.pade(20, 1)
GH = ct.tf([10], [0.0125, 1]) * ct.tf(num_p, den_p)
s = ct.tf('s')

def lazo_cerrado(K):
    return ct.feedback(K * (s + 0.01) / s**2 * GH, 1)

# ---------------- Gráficos ----------------
fig, (a, b) = plt.subplots(2, 1, figsize=(9, 8))

# Parte real máxima de los polos en función de K
a.plot(Ks, max_re, "C0", lw=2)
a.axhline(0, color="k", lw=0.8)
a.axvspan(0, K_c1, color="C2", alpha=0.15, label=f"Zona estable: 0 < K < {K_c1:.5f}")
a.axvline(K_dis, color="k", ls="--", lw=1, label=f"Diseño punto 2: K = {K_dis}")
a.set(xlabel="Ganancia K", ylabel="Máx. parte real de los polos",
      title="Estabilidad del lazo cerrado en función de K", ylim=(-0.04, 0.03))
a.grid(alpha=0.3); a.legend(loc="lower right")

# Respuestas al escalón para tres ganancias
t = np.linspace(0, 600, 30001)
casos = [(K_dis, "C0", f"K = {K_dis} (estable)"),
         (K_c1, "C1", f"K = {K_c1:.5f} (límite)"),
         (0.0095, "C3", "K = 0.0095 (inestable)")]
for K, c, et in casos:
    _, y = ct.step_response(lazo_cerrado(K), T=t)
    b.plot(t, y, color=c, lw=1.6, label=et)
b.axhline(1, color="k", ls=":", lw=1)
b.set(xlabel="Tiempo [s]", ylabel="Salida y(t)", ylim=(-2, 4),
      title="Respuesta al escalón para distintas ganancias")
b.grid(alpha=0.3); b.legend(loc="upper left")

fig.tight_layout()
plt.show()