"""Окна старта Земля–Венера (метод Ламберта, средние элементы орбит), торможение у Венеры,
массы орбитера, затмения, линия к Земле, фазирование и пролёт у периапсиса.

Точность: даты ±несколько суток, C3 ±1 км²/с² (приближённые эфемериды Standish, без пролётов планет).
"""
import collections
import datetime as dt
import numpy as np
from common import MU_VENUS, R_VENUS, VE

AU = 1.495978707e11
MU_SUN = 1.32712440018e20
RP = R_VENUS + 1000e3                   # периапсис орбиты ретранслятора

# элементы: a (а.е.), e, I (°), L (°), varpi (°), Omega (°) и их скорости за столетие (Standish, 1800–2050)
EL = {
    "venus": ([0.72333566, 0.00677672, 3.39467605, 181.97909950, 131.60246718, 76.67984255],
              [0.00000390, -0.00004107, -0.00078890, 58517.81538729, 0.00268329, -0.27769418]),
    "earth": ([1.00000261, 0.01671123, -0.00001531, 100.46457166, 102.93768193, 0.0],
              [0.00000562, -0.00004392, -0.01294668, 35999.37244981, 0.32327364, 0.0]),
}


def _kepler(M, e):
    E = M
    for _ in range(30):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    return E


def state(name, jd):
    """Гелиоцентрическое положение и скорость (эклиптика J2000), м и м/с."""
    T = (jd - 2451545.0) / 36525
    el0, rt = EL[name]
    a, e, I, L, vp, Om = [el0[i] + rt[i] * T for i in range(6)]
    M = np.radians((L - vp) % 360); w = np.radians(vp - Om); I = np.radians(I); Om = np.radians(Om)
    E = _kepler(M, e); a *= AU
    x, y = a * (np.cos(E) - e), a * np.sqrt(1 - e * e) * np.sin(E)
    r = a * (1 - e * np.cos(E))
    vx, vy = -np.sqrt(MU_SUN * a) / r * np.sin(E), np.sqrt(MU_SUN * a) / r * np.sqrt(1 - e * e) * np.cos(E)
    cw, sw, cO, sO, cI, sI = np.cos(w), np.sin(w), np.cos(Om), np.sin(Om), np.cos(I), np.sin(I)

    def rot(px, py):
        return np.array([(cO * cw - sO * sw * cI) * px + (-cO * sw - sO * cw * cI) * py,
                         (sO * cw + cO * sw * cI) * px + (-sO * sw + cO * cw * cI) * py,
                         (sw * sI) * px + (cw * sI) * py])
    return rot(x, y), rot(vx, vy)


def _stumpff(z):
    if z > 1e-6:
        s = np.sqrt(z); return (s - np.sin(s)) / s**3, (1 - np.cos(s)) / z
    if z < -1e-6:
        s = np.sqrt(-z); return (np.sinh(s) - s) / s**3, (np.cosh(s) - 1) / (-z)
    return 1 / 6, 0.5


def lambert(r1, r2, tof, mu=MU_SUN):
    """Универсальные переменные (Curtis), прямое движение. Возвращает (v1, v2) или None."""
    r1n, r2n = np.linalg.norm(r1), np.linalg.norm(r2)
    c = np.dot(r1, r2) / (r1n * r2n); cz = np.cross(r1, r2)[2]
    dth = np.arccos(np.clip(c, -1, 1))
    if cz < 0:
        dth = 2 * np.pi - dth
    A = np.sin(dth) * np.sqrt(r1n * r2n / (1 - np.cos(dth)))

    def F(z):
        S, C = _stumpff(z); y = r1n + r2n + A * (z * S - 1) / np.sqrt(C)
        if y < 0:
            return None, y
        return (y / C) ** 1.5 * S + A * np.sqrt(y) - np.sqrt(mu) * tof, y
    lo, hi = -4 * np.pi**2 + 1e-3, 4 * np.pi**2 - 1e-3
    zl = lo
    while F(zl)[0] is None:
        zl += 0.5
        if zl > hi:
            return None
    zh = hi; fl, fh = F(zl)[0], F(zh)[0]
    if fl is None or fh is None or fl * fh > 0:
        return None
    for _ in range(80):
        zm = 0.5 * (zl + zh); fm, _y = F(zm)
        if fm is None: zl = zm; continue
        if fl * fm <= 0: zh = zm
        else: zl, fl = zm, fm
    z = 0.5 * (zl + zh); S, C = _stumpff(z); y = r1n + r2n + A * (z * S - 1) / np.sqrt(C)
    f, g, gd = 1 - y / r1n, A * np.sqrt(y / mu), 1 - y / r2n
    return (r2 - f * r1) / g, (gd * r2 - r1) / g


def jd_of(d):
    return (d - dt.datetime(2000, 1, 1, 12)).total_seconds() / 86400 + 2451545.0


def date_of(jd):
    return dt.datetime(2000, 1, 1, 12) + dt.timedelta(days=jd - 2451545.0)


def a_of_T(T_h):
    return (MU_VENUS * (T_h * 3600) ** 2 / (4 * np.pi**2)) ** (1 / 3)


def v_peri(a, rp=RP):
    return np.sqrt(MU_VENUS * (2 / rp - 1 / a))


def insertion_dv(vinf, T_h=6.0, rp=RP):
    """ΔV торможения у периапсиса из гиперболы с V∞ (м/с) в орбиту периода T_h."""
    return np.sqrt(vinf**2 + 2 * MU_VENUS / rp) - v_peri(a_of_T(T_h), rp)


# Венерианский полюс (IAU) в эклиптических координатах
_ra, _de, _eps = np.radians(272.76), np.radians(67.16), np.radians(23.4393)
_pe = np.array([np.cos(_de) * np.cos(_ra), np.cos(_de) * np.sin(_ra), np.sin(_de)])
POLE = np.array([_pe[0], _pe[1] * np.cos(_eps) + _pe[2] * np.sin(_eps), -_pe[1] * np.sin(_eps) + _pe[2] * np.cos(_eps)])


def scan_windows(start=dt.datetime(2027, 10, 1), end=dt.datetime(2037, 1, 1), step_launch=4.0,
                 tof_range=(90, 260, 4.0), c3_max=60.0):
    res = []
    for jd0 in np.arange(jd_of(start), jd_of(end), step_launch):
        re, ve = state("earth", jd0)
        for tof in np.arange(*[tof_range[0], tof_range[1] + 1e-9, tof_range[2]]):
            rv, vv = state("venus", jd0 + tof)
            out = lambert(re, rv, tof * 86400)
            if out is None: continue
            v1, v2 = out
            c3 = np.sum((v1 - ve) ** 2) / 1e6
            if c3 < c3_max:
                res.append((jd0, tof, c3, np.linalg.norm(v2 - vv)))
    return np.array(res)


def window_table(res, syn=583.92, jd_ref=None):
    jd_ref = jd_ref or jd_of(dt.datetime(2028, 6, 1))
    groups = collections.defaultdict(list)
    for r in res:
        groups[int(round((r[0] + 150 - jd_ref) / syn))].append(r)
    rows = []
    for k in sorted(groups):
        g = np.array(groups[k]); jd0, tof, c3, vinf = g[np.argmin(g[:, 2])]
        near = g[g[:, 2] <= c3 + 2]
        re, ve = state("earth", jd0); rv, vv = state("venus", jd0 + tof)
        v2 = lambert(re, rv, tof * 86400)[1]
        vi = v2 - vv; uin = -vi / np.linalg.norm(vi); s = -rv / np.linalg.norm(rv)
        decl = np.degrees(np.arcsin(np.dot(vi / np.linalg.norm(vi), POLE)))
        proj = lambda v: v - np.dot(v, POLE) * POLE
        ang = np.degrees(np.arctan2(np.dot(POLE, np.cross(proj(s), proj(uin))), np.dot(proj(s), proj(uin))))
        lst = (12 - ang / 15) % 24                  # местное время точки подлёта (утро < 12 ч)
        rows.append(dict(launch=date_of(jd0).date(), c3=c3, tof=tof, arrival=date_of(jd0 + tof).date(), vinf=vinf / 1000,
                         dv=insertion_dv(vinf), lst=lst, decl=decl, length=near[:, 0].max() - near[:, 0].min() + 4,
                         jd0=jd0))
    return rows


# ---------------- орбитер: массы ----------------
def orbiter_masses(dv_ins, dv_defl=200.0, dv_early=170.0, dv_margin=100.0, mga=0.25, ev_mass=1880.0, adapters=80.0):
    """Сухая масса (итерация): (435 + 64 + 0,07·топливо)·(1+MGA), топливо по Циолковскому, Isp 320 с."""
    dv_tot = dv_ins + dv_defl + dv_early + dv_margin
    prop = 800.0
    for _ in range(50):
        dry = (435 + 64 + 0.07 * prop) * (1 + mga)
        prop = dry * (np.exp(dv_tot / VE) - 1)
    wet = dry + prop
    return dict(dv_tot=dv_tot, dry=dry, prop=prop, wet=wet, stack=wet + ev_mass + adapters)


def burn_time_min(dv_ins, thrust, wet, dv_prior=370.0):
    m0 = wet * np.exp(-dv_prior / VE)
    mp = m0 * (1 - np.exp(-dv_ins / VE))
    return mp / (thrust / VE) / 60


def max_eclipse_min(T_h=6.0, rp=RP):
    """Худший случай: плоскость орбиты содержит направление на Солнце, периапсис в тени."""
    a = a_of_T(T_h); e = 1 - rp / a; Th = T_h * 3600
    t = np.linspace(0, Th, 200001); M = 2 * np.pi * t / Th
    E = M.copy()
    for _ in range(60): E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    r = a * (1 - e * np.cos(E)); nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
    x, y = r * np.cos(nu + np.pi), r * np.sin(nu + np.pi)
    return ((x < 0) & (np.abs(y) < R_VENUS)).sum() * (t[1] - t[0]) / 60


def earth_link_kbps(dist_au, P_W=65.0, D_m=2.0, dsn_dbi=68.0, Tsys=25.0, f_hz=8.4e9, EbN0=5.0, loss=3.0, eta=0.6):
    lam = 3e8 / f_hz; R = dist_au * AU
    G = 10 * np.log10(eta * (np.pi * D_m / lam) ** 2)
    fspl = 20 * np.log10(4 * np.pi * R / lam)
    cn0 = 10 * np.log10(P_W) + G + dsn_dbi - fspl - loss - 10 * np.log10(1.38e-23 * Tsys)
    return 10 ** ((cn0 - EbN0) / 10) / 1e3


if __name__ == "__main__":
    print("Сканирование окон 2027-10 … 2036 (около минуты)…")
    rows = window_table(scan_windows())
    print("старт | C3 | полёт, сут | прилёт | V∞ | ΔV торм. (6 ч) | местное время подлёта | склонение | длина окна, сут | орбитер: сухой/топливо/стек, кг")
    for r in rows:
        m = orbiter_masses(r["dv"])
        print(f"{r['launch']} | {r['c3']:.1f} | {r['tof']:.0f} | {r['arrival']} | {r['vinf']:.2f} | {r['dv']:.0f} | {r['lst']:.1f} ч | {r['decl']:+.0f}° | {r['length']:.0f} | "
              f"{m['dry']:.0f}/{m['prop']:.0f}/{m['stack']:.0f}")
    vinf = 4.92e3
    print(f"\nОРБИТА ПЕРИОДОМ T при V∞=4,92 км/с, rp=1000 км: ΔV, a, e, высота апоцентра")
    for T in (6, 24, 120):
        a = a_of_T(T); print(f"  {T:3d} ч: ΔV={insertion_dv(vinf, T):.0f} м/с, a={a/1e3:.0f} км, e={1-RP/a:.3f}, апоцентр {(2*a-RP-R_VENUS)/1e3:.0f} км")
    print(f"  24 ч → 6 ч (аэроторможение) экономит {v_peri(a_of_T(24))-v_peri(a_of_T(6)):.0f} м/с; подъём периапсиса 135→1000 км на апоцентре 6 ч: "
          f"{np.sqrt(2*MU_VENUS*RP/((2*a_of_T(6)-RP)*(2*a_of_T(6)))) - np.sqrt(2*MU_VENUS*(R_VENUS+135e3)/((2*a_of_T(6)-RP)*((2*a_of_T(6)-RP)+R_VENUS+135e3))):.0f} м/с")
    for tsep in (30, 60):
        print(f"  прилёт на 1 сут раньше, манёвр за {tsep} сут до входа: {vinf*(tsep/(tsep-1)-1):.0f} м/с")
    a6 = a_of_T(6); dT = 1.5 * 6 * 3600 * (2 * a6**2 * v_peri(a6) / MU_VENUS) / a6
    print(f"  фазирование: 1 м/с на периапсисе сдвигает период на {dT:.0f} с за виток")
    m = orbiter_masses(insertion_dv(vinf))
    print(f"  время работы двигателя при {insertion_dv(vinf):.0f} м/с: " +
          ", ".join(f"{F} Н — {burn_time_min(insertion_dv(vinf), F, m['wet']):.0f} мин" for F in (450, 2000, 3000)))
    vh = np.sqrt(vinf**2 + 2 * MU_VENUS / RP); w = np.degrees(vh / RP)
    ch = np.degrees(np.arccos(R_VENUS / RP))
    print(f"  пролёт у периапсиса 1000 км на {vh/1e3:.1f} км/с: горизонт–горизонт ≈{2*ch/w/60:.0f} мин")
    r = R_VENUS + 180e3
    print(f"  скорость входа с 6-ч орбиты на 180 км: {np.sqrt(MU_VENUS*(2/r-1/a6))/1e3:.1f} км/с против {np.sqrt(vinf**2+2*MU_VENUS/r)/1e3:.1f} км/с прямого")
    print(f"  максимальное затмение на орбите 6 ч: {max_eclipse_min():.0f} мин")
    print("  линия к Земле (X, ⌀2 м, 65 Вт, DSN 34 м): " + ", ".join(f"{d} а.е. — {earth_link_kbps(d):.0f} кбит/с" for d in (0.3, 0.7, 1.0, 1.4, 1.74)))
