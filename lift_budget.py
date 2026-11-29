"""Подъёмная сила, проверка по «Веге», калибровка по JPL Flagship, баллоны для надува."""
import numpy as np
from common import *


def lift_table(heights=(50, 52, 55, 58, 60, 62, 65)):
    print("h, км | P, бар | T, °C | ρ, кг/м³ | подъёмная сила He, кг/м³ | H2, кг/м³")
    for h in heights:
        p, t, r = atm(h)
        print(f"{h:5d} | {p/1e5:6.3f} | {t-273.15:5.0f} | {r:6.2f} | {r*(1-M_HE/M_AIR):6.2f} | {r*(1-2.0/43.4):6.2f}")


def vega_check(D=3.54, P_bar=0.535, T_K=305.0):
    """Шар «Веги»: ⌀3,54 м; на высоте ~54 км (измеренные ≈0,535 бар, ≈305 К) вытесняет ≈21 кг = полная масса аппарата."""
    V = np.pi / 6 * D**3
    rho = P_bar * 1e5 * M_AIR / (R_GAS * T_K)
    return V, rho, rho * V


def jpl_calibration(h_top=62.0):
    """Калибровка: гондола 216 кг ↔ ZP ⌀15 м (потолок 62 км), масса при входе 1433 кг.

    Масса системы шаров (оболочки+SP+насос+подвес) = подъёмная сила ZP − гондола.
    Масштабирование массы шаров: M_ball = k · V^(2/3) (по площади).
    """
    Lnet = net_lift_he(h_top)
    V15 = np.pi / 6 * 15**3
    mb = Lnet * V15 - 216.0
    k = mb / V15 ** (2 / 3)
    he_vfm = (M_HE / M_AIR) * atm(h_top)[2] * V15
    tank_per_kg = tank_mass_per_kg_he()
    float_vfm = 216 + mb + he_vfm
    tanks_vfm = he_vfm * 1.2 * tank_per_kg
    sub = float_vfm + tanks_vfm + 40 + 0.10 * float_vfm
    aero_frac = 1 - sub / 1433.0          # доля аэрооболочки+ТЗП+парашюта в массе при входе
    return dict(Lnet=Lnet, V15=V15, mb=mb, k=k, he=he_vfm, aero_frac=aero_frac, float_mass=float_vfm)


def tank_mass_per_kg_he(P_bar=300.0, T=300.0, perf_km=25.0):
    """Масса композитного баллона на 1 кг гелия: P·V/(PF·g), PF≈25 км (Ti-лайнер + углепластик)."""
    rho = P_bar * 1e5 * M_HE / (R_GAS * T)            # идеальный газ (реальный ≈ на 15 % плотнее — запас)
    PV_per_kg = P_bar * 1e5 / rho
    return PV_per_kg / (perf_km * 1e3 * 9.81)


if __name__ == "__main__":
    lift_table()
    V, rho, m = vega_check()
    print(f"\nВега: V={V:.1f} м³, ρ={rho:.3f} кг/м³, вытесняет {m:.1f} кг (полная масса 21 кг)")
    c = jpl_calibration()
    print(f"Калибровка JPL: ZP 15 м → V={c['V15']:.0f} м³, подъёмная сила на 62 км {c['Lnet']*c['V15']:.0f} кг, "
          f"масса шаров {c['mb']:.0f} кг, k={c['k']:.2f} кг/м², He {c['he']:.1f} кг, доля аэрооболочки {c['aero_frac']:.3f}")
    print(f"Баллоны: {tank_mass_per_kg_he():.2f} кг на 1 кг He при 300 бар")
