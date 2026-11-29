"""Массо-компоновочный расчёт аэростата класса L («шар в шаре»): гондола снизу вверх, замыкание
шаров по подъёмной силе, масса при входе, чувствительность, газовая система."""
import numpy as np
from common import *
from lift_budget import jpl_calibration, tank_mass_per_kg_he

CAL = jpl_calibration()
K_FILM = CAL["k"]
AERO_FRAC = CAL["aero_frac"]
TANK_PER_KG = tank_mass_per_kg_he()


def gondola(sci=50.0, day_W=200.0, night_W=100.0, night_h=80.0, flux=300.0, eff=0.28,
            lat_pen=2.0, deg=1.3, bat_Whkg=250.0, pack=1.25, dod=0.8, arr_kgm2=1.0, margin=0.20):
    """Гондола + БКМ снизу вверх. Возвращает (items, масса с запасом, параметры питания).

    Энергобаланс: батарея на ночь (night_W × night_h при глубине разряда dod), панели на дневную
    нагрузку + зарядку; запас ×2 на широту (низкое солнце) и ×1,3 на деградацию кислотой.
    flux — эффективный поток на панели, Вт/м² (допущение 200–400).

    night_h = 80 ч — расчётная ночь для батареи: ≈10 % запаса над ≈73 ч (54 км, экватор, flight_profile.py).
    Площадь панелей (≈15 м²) получается из пиковой мощности с множителями ×2 на широту и ×1,3 на деградацию;
    те же 15 м² используются в энергобалансе flight_profile.py.
    """
    E = night_W * night_h / 1000 / dod                           # кВт·ч (номинал)
    battery = E / (bat_Whkg / 1000) * pack
    avg_gen = day_W + (night_W * night_h / 1000 / 0.9) * 1000 / night_h
    peak = avg_gen / 0.64 * lat_pen * deg                         # 0,64 = среднее/пик за полусутки
    area = peak / (eff * flux)
    items = {
        "Научные приборы": sci,
        "Корпус гондолы + теплозащита": 0.18 * sci + 25,
        "Бортовой комплекс (БКУ, память, кабели)": 25,
        "Связь (антенны, передатчик)": 12,
        "Аккумуляторы": battery,
        "Солнечные панели": area * arr_kgm2,
        "Электроника питания": 0.06 * peak / 10 + 8,
        "Насос, клапаны, газовые магистрали": 15,
    }
    base = sum(items.values())
    return items, base * (1 + margin), dict(E_kWh=E, area_m2=area, peak_W=peak, base=base)


def close_balloon(Mg, h_top=62.0, longev=1.15, sp_ratio=0.5, k=None):
    """Замыкание: чистая подъёмная сила ZP на потолке = гондола + масса шаров (∝ V^(2/3))."""
    k = K_FILM if k is None else k
    L = net_lift_he(h_top)
    V = Mg / L
    for _ in range(500):
        Mb = k * longev * V ** (2 / 3)
        Vn = (Mg + Mb) / L
        if Vn > 1e7:
            return None
        V = Vn
    Mb = k * longev * V ** (2 / 3)
    D = (6 * V / np.pi) ** (1 / 3)
    he = (M_HE / M_AIR) * atm(h_top)[2] * V
    return dict(V=V, Mb=Mb, D_zp=D, D_sp=sp_ratio * D, he=he, float_mass=Mg + Mb + he, h_top=h_top)


def entry_mass(float_mass, he, reserve=1.2, infl_hw=40.0, sep_frac=0.10):
    """Масса при входе: полёт + запас He + баллоны + надув + разделение, делённое на (1 − доля аэрооболочки)."""
    he_res = he * reserve
    tanks = he_res * TANK_PER_KG
    sub = float_mass + (he_res - he) + tanks + infl_hw + sep_frac * float_mass
    mev = sub / (1 - AERO_FRAC)
    return dict(he_res=he_res, tanks=tanks, aero=mev * AERO_FRAC, mev=mev)


def full_case(sci=50.0, night_h=80.0, longev=1.15, flux=300.0, k_mult=1.0, h_top=62.0):
    _, Mg, info = gondola(sci=sci, night_h=night_h, flux=flux)
    b = close_balloon(Mg, h_top=h_top, longev=longev, k=K_FILM * k_mult)
    e = entry_mass(b["float_mass"], b["he"])
    return dict(gondola=Mg, **b, **e)


def sp_gas_fractions(he_kg, V_sp, dP=2000.0):
    """Доля гелия, находящаяся во внутреннем шаре SP на потолке (62 км) и на дне диапазона (52 км)."""
    n_tot = he_kg / M_HE
    p62, t62, _ = atm(62); p52, t52, r52 = atm(52)
    n62 = (p62 + dP) * V_sp / (R_GAS * t62)
    n52 = (p52 + dP) * V_sp / (R_GAS * t52)
    moved = (n52 - n62) * M_HE
    vol = moved / (r52 * M_HE / M_AIR)
    work_J = vol * dP
    return dict(frac62=n62 / n_tot, frac52=n52 / n_tot, moved_kg=moved, moved_m3=vol,
                pump_Wh_eff20=work_J / 0.2 / 3600, pump_W_6h=work_J / 0.2 / (6 * 3600))


if __name__ == "__main__":
    items, Mg, info = gondola()
    print("ГОНДОЛА + БКМ (кг):")
    for k, v in items.items():
        print(f"  {k:42s}{v:6.1f}")
    print(f"  сумма {info['base']:.1f}  → с запасом 20 %: {Mg:.0f} кг; батарея {info['E_kWh']:.1f} кВт·ч, панели {info['area_m2']:.1f} м², пик {info['peak_W']:.0f} Вт")
    c = full_case()
    print(f"\nПОТОЛОК 62 км: V={c['V']:.0f} м³, D_ZP={c['D_zp']:.1f} м, D_SP={c['D_sp']:.1f} м, шары {c['Mb']:.0f} кг, He {c['he']:.0f} кг, "
          f"полётная {c['float_mass']:.0f} кг; баллоны {c['tanks']:.0f}, масса при входе {c['mev']:.0f} кг")
    print("\nПОТОЛОК (гондола 260 кг):  h_top | D_ZP | шары | He | полётная | масса при входе")
    for h in (58, 60, 62, 63, 64):
        b = close_balloon(260, h_top=h)
        if b:
            e = entry_mass(b["float_mass"], b["he"])
            print(f"  {h} км | {b['D_zp']:5.1f} м | {b['Mb']:4.0f} | {b['he']:3.0f} | {b['float_mass']:5.0f} | {e['mev']:5.0f}")
        else:
            print(f"  {h} км | нет замыкания")
    print("\nЧУВСТВИТЕЛЬНОСТЬ (гондола, D_ZP, полётная, масса при входе):")
    for lab, kw in [("база", {}), ("наука 30 кг", dict(sci=30)), ("наука 80 кг", dict(sci=80)),
                    ("ночь 55 ч", dict(night_h=55)), ("ночь 115 ч", dict(night_h=115)),
                    ("плёнка +30 %", dict(k_mult=1.3)), ("плёнка −20 %", dict(k_mult=0.8)),
                    ("без запаса на ресурс", dict(longev=1.0)), ("поток 200 Вт/м²", dict(flux=200))]:
        c = full_case(**kw)
        print(f"  {lab:24s} {c['gondola']:5.0f} кг  D={c['D_zp']:5.1f} м  {c['float_mass']:5.0f} кг  {c['mev']:5.0f} кг")
    c = full_case()
    V_sp = np.pi / 6 * c["D_sp"] ** 3
    g = sp_gas_fractions(c["he"], V_sp)
    print(f"\nГАЗОВАЯ СИСТЕМА: доля He в SP: 62 км {g['frac62']:.2f}, 52 км {g['frac52']:.2f}; перекачка {g['moved_kg']:.0f} кг ({g['moved_m3']:.0f} м³), "
          f"работа насоса при КПД 20 %: {g['pump_Wh_eff20']:.0f} Вт·ч (≈{g['pump_W_6h']:.0f} Вт за 6 ч)")
