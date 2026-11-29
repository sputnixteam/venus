"""Самопроверка: воспроизводит ключевые числа конкурсной работы и сравнивает с заявленными.

Запуск: python check_numbers.py (≈5 с; окна старта здесь не сканируются — см. orbit_windows.py).
Допуск у каждой строки свой (округление в тексте работы); итог — число совпавших строк.
"""
import numpy as np
from common import *
import mass_layout as ml
import lift_budget as lb
import flight_profile as fp
import entry_edl as ee
import orbit_windows as ow

rows = []


def chk(name, claimed, got, tol):
    ok = abs(got - claimed) <= tol
    rows.append(ok)
    print(f"{'OK ' if ok else 'ОТЛ'} {name:52s} работа {claimed:>9.4g}   расчёт {got:>9.4g}")


# Подъёмная сила и проверка по «Веге»
chk("«Вега»: вытесненная масса, кг", 21.0, lb.vega_check()[2], 0.5)
chk("Чистая подъёмная сила He на 60 км, кг/м³", 0.43, net_lift_he(60), 0.01)
chk("Чистая подъёмная сила He на 62 км, кг/м³", 0.32, net_lift_he(62), 0.01)

# Массовый баланс
c = ml.full_case()
chk("Гондола с БКМ и запасом, кг", 260, c["gondola"], 1)
chk("⌀ ZP на потолке 62 км, м", 16.4, c["D_zp"], 0.05)
chk("⌀ SP, м", 8.2, c["D_sp"], 0.05)
chk("Шары и подвес, кг", 471, c["Mb"], 1)
chk("Гелий, кг", 74, c["he"], 1)
chk("Полётная масса, кг", 805, c["float_mass"], 1)
chk("Масса при входе, кг", 1880, c["mev"], 2)
for h, d, mf, me in [(58, 12.2, 574, 1360), (60, 13.9, 659, 1550), (64, 20.2, 1072, 2481)]:
    b = ml.close_balloon(260, h_top=h); en = ml.entry_mass(b["float_mass"], b["he"])
    chk(f"Потолок {h} км: ⌀ ZP, м", d, b["D_zp"], 0.05)
    chk(f"Потолок {h} км: полётная масса, кг", mf, b["float_mass"], 1)
    chk(f"Потолок {h} км: масса при входе, кг", me, en["mev"], 2)
chk("Плёнка +30 %: масса при входе, кг", 2620, ml.full_case(k_mult=1.3)["mev"], 5)
chk("Плёнка −20 %: масса при входе, кг", 1520, ml.full_case(k_mult=0.8)["mev"], 5)
V_sp = np.pi / 6 * c["D_sp"] ** 3
g = ml.sp_gas_fractions(c["he"], V_sp)
chk("Перекачка He 52↔60(62) км, кг", 25, g["moved_kg"], 1)
chk("Средняя мощность насоса за 6 ч, Вт", 100, g["pump_W_6h"], 5)

# Ночь и широта
chk("Ночь на 54 км, экватор, ч", 72, fp.circuit_and_night(54, 0)[2], 1.0)
chk("Ночь на 60 км, экватор, ч", 51, fp.circuit_and_night(60, 0)[2], 1.0)
for name, (Vt, Vb), t in [("A", fp.SCENARIOS["A"], 57), ("B", fp.SCENARIOS["B"], 24), ("C", fp.SCENARIOS["C"], 15)]:
    chk(f"Сценарий {name}: 10°→60°, сут", t, fp.time_drift(10, 60, fp.v_merid(60, Vt, Vb)), 1.0)
for name, (Vt, Vb, thr), t in [("B", (5, 3, 0), 95), ("A", (2, 1, 0), 194), ("A + подруливатель", (2, 1, 1.0), 134)]:
    chk(f"Северная экскурсия, {name}, сут", t, fp.latitude_excursion(Vt, Vb, thr=thr)[1]["возврат"], 1.0)

# Энергозапас (панели 15 м², как в массовом балансе)
chk("Запас по энергии, 54 км, 60° (моно)", 3.0, fp.energy_margin_flat(54, 60)[3], 0.1)
chk("Запас по энергии, 54 км, 70° (моно)", 2.0, fp.energy_margin_flat(54, 70)[3], 0.1)

# Вход и надув
chk("Баллистический коэффициент, кг/м²", 210, ee.ballistic_coefficient(), 2)
lim = ee.zp_he_limit()
for h, v in [(72, 13), (65, 45), (62, 74)]:
    chk(f"Предел He в ZP на {h} км, кг", v, float(lim[h]), 1)

# Орбитер: ΔV торможения при V∞ = 4,92 км/с
for T, dv in [(6, 2337), (24, 1626), (120, 1335)]:
    chk(f"ΔV торможения, орбита {T} ч, м/с", dv, ow.insertion_dv(4920.0, T_h=float(T)), 2)
chk("Максимальное затмение, орбита 6 ч, мин", 26, ow.max_eclipse_min(6.0), 1)

print(f"\nСовпало {sum(rows)} из {len(rows)}")
