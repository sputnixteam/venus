"""Видимость и суточный объём данных «аэростат → орбитер-ретранслятор» (S-диапазон).

Аэростат движется по окружности постоянной широты (период обхода Tb), орбитер — по кеплеровой
орбите. Связь возможна, если зенитный угол направления на орбитер в окне zmin..zmax (шар перекрывает
зенит ±24°, диполь работает от угла места ≈30°). Скорость = min(CN0 − Eb/N0, 500 кбит/с).
"""
import numpy as np
from common import MU_VENUS, R_VENUS

K_B = 1.380649e-23
LAM = 3e8 / 2.2e9                       # S-диапазон 2,2 ГГц
R_B = R_VENUS + 55e3                    # радиус полёта аэростата
RP = R_VENUS + 1000e3                   # радиус периапсиса орбитера


def kepler(M, e):
    E = M.copy()
    for _ in range(60):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    return E


def run(T_h, lat, Pt=30.0, Gr=15.0, omega=0.0, inc=90.0, Tb_d=5.0, days=30, dt=60.0,
        Gt=3.0, EbN0=5.0, Tsys=450.0, cap=500e3, zmin=24.0, zmax=60.0, rp=RP):
    """Возвращает (МБ/сут, часов связи в сутки). inc: 0 — экваториальная, 90 — полярная, 180 — ретроградная."""
    T = T_h * 3600
    a = (MU_VENUS * T**2 / (4 * np.pi**2)) ** (1 / 3)
    e = 1 - rp / a
    t = np.arange(0, days * 86400, dt)
    E = kepler((2 * np.pi * t / T) % (2 * np.pi), e)
    r = a * (1 - e * np.cos(E))
    nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
    u = nu + np.radians(omega); i = np.radians(inc)
    ox, oy, oz = r * np.cos(u), r * np.sin(u) * np.cos(i), r * np.sin(u) * np.sin(i)
    ph = np.radians(lat); lamb = -2 * np.pi * t / (Tb_d * 86400)          # аэростат идёт на запад
    bx, by, bz = R_B * np.cos(ph) * np.cos(lamb), R_B * np.cos(ph) * np.sin(lamb), R_B * np.sin(ph) * np.ones_like(t)
    dx, dy, dz = ox - bx, oy - by, oz - bz
    R = np.sqrt(dx**2 + dy**2 + dz**2)
    z = np.degrees(np.arccos(np.clip((bx * dx + by * dy + bz * dz) / (R_B * R), -1, 1)))
    vis = (z >= zmin) & (z <= zmax)
    fspl = 20 * np.log10(4 * np.pi * R / LAM)
    CN0 = 10 * np.log10(Pt) + Gt + Gr - fspl - 10 * np.log10(K_B * Tsys)
    rate = np.clip(10 ** ((CN0 - EbN0) / 10), 0, cap)
    rate[rate < 500] = 0
    rate *= vis
    return rate.sum() * dt / 8 / 1e6 / days, (rate > 0).sum() * dt / 3600 / days


LATS = [(0, 5.0), (30, 4.7), (60, 3.0), (70, 3.0)]          # (широта, период обхода, сут)


def row(**kw):
    return [run(lat=lat, Tb_d=Tb, **kw) for lat, Tb in LATS]


if __name__ == "__main__":
    print("ПРОВЕРКА по VLF: экваториальная ретроградная орбита 6 ч, 10 Вт, всенаправленная антенна 6 дБи (у экватора):")
    mb, h = run(6, 0, Pt=10, Gr=6, inc=180, omega=0)
    print(f"  {mb:.0f} МБ/сут, {h:.1f} ч/сут (VLF: 250 МБ за 14 сут ≈ 18 МБ/сут)")
    print("\nМБ/сут на широтах 0/30/60/70° (орбита 6 ч, периапсис 1000 км):")
    cases = {"экваториальная, 15 дБи, 30 Вт": dict(T_h=6, Gr=15, inc=0),
             "полярная, ω=0, 15 дБи, 30 Вт": dict(T_h=6, Gr=15, inc=90),
             "наклонение 70°, ω=0, 25 дБи, 30 Вт": dict(T_h=6, Gr=25, inc=70),
             "наклонение 70°, ω=0, 25 дБи, 10 Вт": dict(T_h=6, Gr=25, inc=70, Pt=10),
             "наклонение 70°, ω=0, 25 дБи, 5 Вт": dict(T_h=6, Gr=25, inc=70, Pt=5)}
    for name, kw in cases.items():
        v = row(**kw)
        print(f"  {name:40s}" + " / ".join(f"{x[0]:4.0f}" for x in v) + "   (ч/сут: " + "/".join(f"{x[1]:.1f}" for x in v) + ")")
    print("\nОрбиты 24 ч и 5 сут (25 дБи, 30 Вт, равноудалённый перебор ω, inc=70):")
    for T in (24, 120):
        v = row(T_h=T, Gr=25, inc=70)
        print(f"  T={T:3d} ч: " + " / ".join(f"{x[0]:4.0f}" for x in v))
    print("\nПеребор наклонения и аргумента периапсиса, 6 ч, 25 дБи, 30 Вт: (inc, ω) → МБ/сут на 0/30/60/70°, min")
    best = []
    for inc in (50, 60, 70, 80, 90):
        for om in (0, 30, 45, 60, 90, 120, 150):
            v = [x[0] for x in row(T_h=6, Gr=25, inc=inc, omega=om)]
            best.append((min(v), inc, om, v))
    for b in sorted(best, reverse=True)[:6]:
        print(f"  inc={b[1]:3d}, ω={b[2]:3d}: min {b[0]:4.0f}  → " + " / ".join(f"{x:4.0f}" for x in b[3]))
    print("\nШирокое окно (антенна на более длинном подвесе, зенитный угол 17–70°), 15 дБи, 30 Вт:")
    best = []
    for inc in (50, 60, 70, 80, 90):
        for om in (0, 30, 45, 60, 90):
            v = [x[0] for x in row(T_h=6, Gr=15, inc=inc, omega=om, zmin=17, zmax=70)]
            best.append((min(v), inc, om, v))
    b = sorted(best, reverse=True)[0]
    print(f"  лучший: inc={b[1]}, ω={b[2]}: min {b[0]:.0f} МБ/сут")
