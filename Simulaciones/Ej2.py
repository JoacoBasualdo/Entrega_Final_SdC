"""
Ejercicio 2 - Lazo cerrado: error nulo al escalón y error a la rampa < 1 %
Planta: G(s)H(s) = 10 e^{-20s} / (1 + 0.0125 s), retardo aproximado por Padé (orden 1)
Realimentación unitaria sobre G(s)H(s).

Se comparan dos compensadores:
  - Tipo 1: C1(s) = K1/s            (un integrador, K1 dentro del rango estable)
  - Tipo 2: C2(s) = K (s + z)/s^2   (dos integradores + un cero) -> diseño adoptado
"""
import numpy as np
import matplotlib.pyplot as plt
import control as ct

# ---------------- Planta con Padé de orden 1 ----------------
num_p, den_p = ct.pade(20, 1)
GH = ct.tf([10], [0.0125, 1]) * ct.tf(num_p, den_p)
s = ct.tf('s')

# ---------------- Compensadores ----------------
K1 = 0.005                         # tipo 1 (estable si K1 < 0.00999)
C1 = K1 / s

K, z = 0.0025, 0.01                # tipo 2 (diseño adoptado)
C2 = K * (s + z) / s**2

T1 = ct.feedback(C1 * GH, 1)
T2 = ct.feedback(C2 * GH, 1)

# ---------------- Simulación ----------------
t = np.linspace(0, 600, 60001)

_, y1_esc = ct.step_response(T1, T=t)
_, y2_esc = ct.step_response(T2, T=t)
_, y1_ram = ct.forced_response(T1, T=t, U=t)
_, y2_ram = ct.forced_response(T2, T=t, U=t)

e1_esc, e2_esc = 1 - y1_esc, 1 - y2_esc
e1_ram, e2_ram = t - y1_ram, t - y2_ram

# ---------------- Resultados numéricos ----------------
print("Polos de lazo cerrado (tipo 2):", np.round(ct.poles(T2), 4))
print(f"\n{'':22s}{'Tipo 1':>12s}{'Tipo 2':>12s}")
print(f"{'Error final escalón':22s}{e1_esc[-1]:12.2e}{e2_esc[-1]:12.2e}")
print(f"{'Error final rampa':22s}{e1_ram[-1]:12.2f}{e2_ram[-1]:12.2e}")
print(f"{'Error rampa teórico':22s}{1/(10*K1):12.2f}{0:12.2f}")

# ---------------- Estilo común ----------------
est1 = dict(color="C1", lw=1.6, ls="--", label=r"Tipo 1: $C(s) = 0{,}005/s$")
est2 = dict(color="C0", lw=2.0, label=r"Tipo 2: $C(s) = 0{,}0025\,\frac{s+0{,}01}{s^2}$")
ref = dict(color="k", lw=1, ls=":", label="Referencia")
caja = dict(boxstyle="round", fc="white", ec="gray", alpha=0.9)

# ================= Figura 1: escalón =================
fig1, (a, b) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
fig1.suptitle("Respuesta al escalón unitario a lazo cerrado", fontsize=13)

a.plot(t, np.ones_like(t), **ref)
a.plot(t, y1_esc, **est1)
a.plot(t, y2_esc, **est2)
a.set(ylabel="Salida y(t)")
a.legend(loc="lower right")

b.axhline(0, color="k", lw=0.8)
b.plot(t, e1_esc, **est1)
b.plot(t, e2_esc, **est2)
b.set(xlabel="Tiempo [s]", ylabel="Error e(t) = r(t) − y(t)")
b.text(0.97, 0.9, "Ambos compensadores tienen al menos un integrador:\n"
       "el error al escalón tiende a 0 en los dos casos",
       transform=b.transAxes, ha="right", va="top", bbox=caja)

for ax in (a, b):
    ax.grid(alpha=0.3)
fig1.tight_layout()

# ================= Figura 2: rampa =================
fig2, (a, b) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
fig2.suptitle("Respuesta a la rampa unitaria a lazo cerrado", fontsize=13)

a.plot(t, t, **ref)
a.plot(t, y1_ram, **est1)
a.plot(t, y2_ram, **est2)
a.set(ylabel="Salida y(t)")
a.legend(loc="upper left")

b.axhline(0, color="k", lw=0.8)
b.plot(t, e1_ram, **est1)
b.plot(t, e2_ram, **est2)
b.axhline(1 / (10 * K1), color="C1", lw=0.8, ls=":")
b.set(xlabel="Tiempo [s]", ylabel="Error e(t) = r(t) − y(t)")
b.annotate(f"Tipo 1: el error se estabiliza en 1/Kv = {1/(10*K1):.0f}\n"
           f"({100/(10*K1):.0f} % de la pendiente)",
           xy=(450, 1 / (10 * K1)), xytext=(330, 30),
           arrowprops=dict(arrowstyle="->", color="C1"), bbox=caja)
b.annotate("Tipo 2: el error tiende a 0\n(cumple error < 1 %)",
           xy=(450, 0), xytext=(330, 8),
           arrowprops=dict(arrowstyle="->", color="C0"), bbox=caja)

for ax in (a, b):
    ax.grid(alpha=0.3)
fig2.tight_layout()

plt.show()