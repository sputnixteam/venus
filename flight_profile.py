"""Профиль полёта: ветры, длительность ночи, дрейф по широте (модель Хэдли), экскурсии,
подруливатель, энергобаланс по широтам, суточные потоки He."""
import numpy as np
from common import *

DAY = 86400.0
SOLAR_DAY_D = 116.75                    # солнечные сутки Венеры, сут
S0 = 2614.0                              # поток у Венеры на верхней границе, Вт/м²

# зональный ветер (м/с) на экваторе/низких широтах: Landis (45@45 км, 100@60 км) + «Вега» (~70 на 54 км)
WIND_H = np.array([45, 52, 54, 58, 60, 62, 65], float)
WIND_U = np.array([45, 62, 69, 88, 100, 100, 105], float)


def zonal_wind(h, lat):
    """Постоянен до 50° широты, затем линейно убывает до 0 у полюса."""
    base = np.interp(h, WIND_H, WIND_U)
    a = abs(lat)
    f = 1.0 if a <= 50 else max(0.01, 1 - (a - 50) / 40)
    return base * f


def circuit_and_night(h, lat):
    """Период обхода (сут) и длительность ночи (ч). Шар идёт на запад, подсолнечная точка — на восток:
    период относительно Солнца = 1/(1/T_обх + 1/116,75); ночь ≈ половина."""
    c = 2 * np.pi * R_VENUS * np.cos(np.radians(lat))
    per = c / zonal_wind(h, lat) / DAY
    rel = 1 / (1 / per + 1 / SOLAR_DAY_D)
    return per, rel, rel / 2 * 24


# ---------------- дрейф по широте: dφ/dt = V(h)·sin2φ / R ----------------
def v_merid(h, Vt, Vb):
    """Меридиональный ветер, м/с (+ к полюсу): линейно от −Vb на 52 км до +Vt на 62 км."""
    return -Vb + (Vt + Vb) * (h - 52) / 10


def time_drift(phi0, phi1, V):
    """Время дрейфа (сут) от φ0 до φ1 при постоянном V (знак — направление, величина — |V|)."""
    p0, p1 = np.radians(phi0), np.radians(phi1)
    I = 0.5 * (np.log(np.tan(p1)) - np.log(np.tan(p0)))
    return abs(I * R_VENUS / V / DAY)


SCENARIOS = {"A": (2.0, 1.0), "B": (5.0, 3.0), "C": (8.0, 5.0)}      # (Vt на 62 км, Vb на 52 км)


def latitude_excursion(Vt, Vb, thr=0.0, duty=0.5, phi0=10.0, phi_max=65.0, hold1=20, hold3=20,
                       dt=0.05, tmax=400):
    """Северная экскурсия 10° → 65° → выдержка → возврат. Фазы: 1 выдержка на высоте равновесия, 2 подъём на 61 км,
    3 выдержка, 4 спуск на 52,5 км. thr — тяга подруливателя, м/с, duty — доля времени (днём)."""
    hc = 52 + Vb * 10 / (Vt + Vb)
    phi, t, phase, tin = phi0, 0.0, 1, 0.0
    pts, marks = [], {}
    while t < tmax:
        if abs(t - round(t)) < 1e-6 and int(round(t)) % 5 == 0:
            pts.append((t, phi))
        h, u = {1: (hc, 0), 2: (61.0, thr * duty), 3: (hc, 0), 4: (52.5, -thr * duty)}.get(phase, (hc, 0))
        phi += np.degrees((v_merid(h, Vt, Vb) * np.sin(2 * np.radians(phi)) / R_VENUS + u / R_VENUS) * DAY * dt)
        t = round(t + dt, 6); tin += dt
        if phase == 1 and tin >= hold1: phase, tin = 2, 0; marks["подъём"] = t
        elif phase == 2 and phi >= phi_max: phase, tin = 3, 0; marks["высокие широты"] = t
        elif phase == 3 and tin >= hold3: phase, tin = 4, 0; marks["спуск"] = t
        elif phase == 4 and phi <= 10: marks["возврат"] = t; break
    return np.array(pts), marks


# ---------------- подруливатель ----------------
def thruster_power_sphere(D, h, v, cd=0.4, eta=0.6):
    """Сопротивление шара и электрическая мощность на скорости v (м/с): P = F·v/η (P ∝ v³)."""
    A = np.pi * (D / 2) ** 2
    F = cd * 0.5 * atm(h)[2] * v ** 2 * A
    return F, F * v / eta


def propeller_power_static(F, D_prop, rho, fm=0.6):
    """Идеальная мощность винта по теории идеального диска при тяге F: P = F·v_i/FM, v_i = sqrt(F/(2ρA))."""
    A = np.pi * (D_prop / 2) ** 2
    vi = np.sqrt(F / (2 * rho * A))
    return F * vi / fm


# ---------------- энергобаланс по широтам ----------------
def solar_fraction(h):
    """Доля нисходящего потока от внеатмосферного (Landis: 20–50 % на 50 км, ≈95 % на 65 км)."""
    return np.interp(h, [50, 52, 54, 58, 60, 62, 65], [0.30, 0.33, 0.40, 0.60, 0.80, 0.88, 0.95])


def energy_margin_flat(h, lat, A=15.0, bifacial=False, eta=0.25, deg=0.8, shade=0.9, load_W=150.0):
    """Диффузный свет, панели на гондоле (горизонтальные): среднее по циклу sin(elev) = cosφ/π.
    Запас = генерация за цикл / потребление за цикл (150 Вт средняя)."""
    _, rel, _ = circuit_and_night(h, lat)
    S = S0 * solar_fraction(h)
    avg_sin = np.cos(np.radians(lat)) / np.pi
    up_ratio = 0.9 if h >= 58 else 0.5          # допущение: отражённый/нисходящий свет
    gain = 1 + up_ratio if bifacial else 1.0
    gen = A * eta * deg * shade * S * avg_sin * gain * rel * 24 / 1000
    need = load_W * rel * 24 / 1000
    return rel, gen, need, gen / need


def pump_flow(he_moved_kg=25.4, hours=6.0, swing_km=8.0):
    rho_he52 = atm(52)[2] * M_HE / M_AIR
    return dict(kg_per_s=he_moved_kg / (hours * 3600), m3_per_h=he_moved_kg / rho_he52 / hours,
                vertical_m_s=swing_km * 1000 / (hours * 3600))


if __name__ == "__main__":
    print("ОБХОД И НОЧЬ: высота, широта → ветер, период обхода (сут), ночь (ч)")
    for h, lat in [(54, 0), (60, 0), (58, 45), (60, 60), (60, 70), (60, 80)]:
        per, rel, night = circuit_and_night(h, lat)
        print(f"  {h} км, {lat:2d}°: {zonal_wind(h, lat):4.0f} м/с, обход {per:4.1f} сут, ночь {night:4.0f} ч")
    print("\nСЦЕНАРИИ МЕРИДИОНАЛЬНОГО ДРЕЙФА (V на 60/52 км) и время 10°→60° / 60°→10°:")
    for name, (Vt, Vb) in SCENARIOS.items():
        v60, v52 = v_merid(60, Vt, Vb), v_merid(52, Vt, Vb)
        print(f"  {name}: {v60:+.1f}/{v52:+.1f} м/с: {time_drift(10, 60, v60):.0f} сут / {time_drift(10, 60, v52):.0f} сут")
    print("\nСЕВЕРНАЯ ЭКСКУРСИЯ (10°→65°, 20 сут наверху, возврат):")
    for name, (Vt, Vb, thr) in {"B": (5, 3, 0), "A": (2, 1, 0), "A + подруливатель 1 м/с (50 %)": (2, 1, 1.0),
                                "только подруливатель": (1e-4, 1e-4, 1.0)}.items():
        _, mk = latitude_excursion(Vt, Vb, thr=thr)
        print(f"  {name:32s} возврат на {mk['возврат']:.0f} сут")
    print("\nПОДРУЛИВАТЕЛЬ: шар ⌀15 м на 55 км (F, Н; P, Вт при η=0,6):")
    for v in (1, 2, 5, 10):
        F, P = thruster_power_sphere(15, 55, v)
        print(f"  v={v:2d} м/с: F={F:6.0f} Н, P={P/1000:6.2f} кВт")
    for F in (25, 100):
        print(f"  статическая тяга {F} Н, винт ⌀3 м (ρ на 55 км): {propeller_power_static(F, 3.0, atm(55)[2]):.0f} Вт")
    for A in (15.0, 10.0):
        note = "расчётная, как в массовом балансе" if A == 15.0 else "нижняя оценка"
        print(f"\nЭНЕРГОБАЛАНС, {A:.0f} м² панелей на гондоле ({note}; запас моно / двусторонние):")
        for h in (54, 58, 60):
            row = []
            for lat in (0, 30, 60, 70, 80):
                m1 = energy_margin_flat(h, lat, A=A)[3]; m2 = energy_margin_flat(h, lat, A=A, bifacial=True)[3]
                row.append(f"{lat}°: {m1:.1f}/{m2:.1f}")
            print(f"  {h} км: " + "  ".join(row))
    p = pump_flow()
    print(f"\nНАСОС: {p['kg_per_s']*1000:.2f} г/с He, {p['m3_per_h']:.0f} м³/ч на 52 км, вертикальная скорость {p['vertical_m_s']:.2f} м/с")
