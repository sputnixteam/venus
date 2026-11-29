"""Вход, спуск и надув: баллистический коэффициент, спуск под парашютом, ограничение ZP по гелию,
оседание с балластом, подъём после сброса, спуск зондов."""
import numpy as np
from common import *


def ballistic_coefficient(mass=1880.0, D=3.3, cd=1.05):
    return mass / (cd * np.pi * D**2 / 4)


def descend(h0_km, h1_km, m, cda, v0=60.0, dt=0.5):
    """Интегрирование спуска под парашютом: dv/dt = g − 0.5·ρ·CdA·v²/m. Возвращает массивы t, h, v."""
    h, t, v = h0_km * 1000.0, 0.0, v0
    T, H, V = [], [], []
    while h > h1_km * 1000:
        rho = atm(h / 1000)[2]
        v = max(v + (G_VENUS - 0.5 * rho * cda * v * v / m) * dt, 0.0)
        h -= v * dt; t += dt
        T.append(t); H.append(h / 1000); V.append(v)
    return np.array(T), np.array(H), np.array(V)


def zp_he_limit(V_zp=2300.0, heights=(72, 68, 65, 62, 58, 54)):
    """Максимум гелия, помещающийся в ZP на высоте h (газ при давлении среды): m = V·ρ_He."""
    return {h: V_zp * atm(h)[2] * M_HE / M_AIR for h in heights}


def ballast_sink_speed(ballast_kg, h=50.0, d_zp=16.4, d_frac=0.7, cd=0.8):
    """Скорость оседания надутого шара с прицепленным балластом (сопротивление частично наполненного шара)."""
    A = np.pi * (0.5 * d_zp * d_frac) ** 2
    return np.sqrt(2 * ballast_kg * G_VENUS / (atm(h)[2] * cd * A))


def ascent_speed(free_lift_kg, h=52.0, d_zp=16.4, d_frac=0.8, cd=0.8):
    A = np.pi * (0.5 * d_zp * d_frac) ** 2
    return np.sqrt(2 * free_lift_kg * G_VENUS / (atm(h)[2] * cd * A))


_SONDE_ALT = np.array([0, 10, 20, 30, 40, 45, 50, 52], float)
_SONDE_RHO = np.array([65, 38, 21, 11.5, 3.8, 2.2, 1.6, 1.3])


def sonde_descent_time(beta, h_start=52.0):
    """Время баллистического спуска зонда до поверхности при баллистическом коэффициенте beta, кг/м² (в часах)."""
    z = np.linspace(0, h_start, 400)
    v = np.sqrt(2 * beta * G_VENUS / np.interp(z, _SONDE_ALT, _SONDE_RHO))
    return np.trapezoid(1 / v, z * 1000) / 3600, v[0]


if __name__ == "__main__":
    print(f"Баллистический коэффициент аппарата входа: {ballistic_coefficient():.0f} кг/м² (Pioneer Venus ≈190)")
    pack = 805 + 15 + 226 + 40 + 81
    print(f"\nГруз под спусковым парашютом ≈{pack} кг; спуск 72→53 км (Cd=0,8):")
    for D in (6, 8, 10, 12):
        T, H, V = descend(72, 53, pack, 0.8 * np.pi * D**2 / 4)
        v60 = V[np.argmin(abs(H - 60))]
        q60 = 0.5 * atm(60)[2] * v60**2
        print(f"  ⌀{D:2d} м: {T[-1]/60:4.1f} мин, v_max {V.max():3.0f} м/с, v(60 км) {v60:3.0f}, v(53 км) {V[-1]:3.0f} м/с, q(60 км) {q60:3.0f} Па")
    print("\nМаксимум He в ZP (V=2300 м³), кг:", {h: round(float(m), 1) for h, m in zp_he_limit().items()})
    print("\nОседание с балластом (баллоны+узел+запас He ≈281 кг; +81 кг конструкции):")
    for b in (281, 362):
        v = ballast_sink_speed(b)
        print(f"  {b} кг: {v:.1f} м/с на 50 км → 54→46 км за {8000/v/60:.0f} мин")
    print("\nПодъём после сброса (свободная подъёмная сила → скорость, время 50→56 км):")
    for fl in (3, 8, 15):
        v = ascent_speed(fl)
        print(f"  {fl:2d} кг: {v:.2f} м/с, {6000/v/3600:.1f} ч")
    print("\nЗонды (спуск 52 км → поверхность):")
    for beta in (40, 60, 100):
        t, v0 = sonde_descent_time(beta)
        print(f"  β={beta:3d} кг/м²: {t:.2f} ч, у поверхности {v0:.1f} м/с")
