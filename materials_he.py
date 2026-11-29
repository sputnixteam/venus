"""Оболочки снизу вверх (по плотностям плёнок) и утечка гелия сквозь целую плёнку."""
import numpy as np

RHO_FEP, RHO_KAPTON, RHO_TPU = 2.15, 1.42, 1.2          # г/см³ → г/м² на 1 мкм толщины


def zp_mass(D=16.4, fep_um=25.0, kapton_um=12.5, adhesive_metal_gm2=14.0, seams=0.25, tapes_kg=8.0, fittings_kg=6.0):
    """Масса внешнего шара ZP: плёнка + швы + несущие ленты + фитинги."""
    A = np.pi * D**2
    g = fep_um * RHO_FEP + kapton_um * RHO_KAPTON + adhesive_metal_gm2
    film = g * A / 1000
    return dict(area=A, gm2=g, film=film, total=film * (1 + seams) + tapes_kg + fittings_kg)


def sp_mass(D=8.2, layers=1, tpu_um=50.0, seams=0.2):
    """Внутренний шар SP: Vectran 200 den, 76 нитей/дюйм, корзинное плетение + полиуретановый вкладыш."""
    A = np.pi * D**2
    fabric = 76 * 39.37 * 2 * (200 / 9000)               # г/м² на слой
    g = layers * fabric + tpu_um * RHO_TPU
    return dict(area=A, gm2=g, total=g * A / 1000 * (1 + seams))


def he_permeation_kg_per_year(area, perm_cm3_m2_day=5.0, partial_pressure_factor=1.0, temp_factor=1.0):
    """Утечка гелия сквозь целую плёнку: проницаемость <5 см³/(м²·сут) (JPL); 1 м³ He при н.у. ≈ 0,1786 кг."""
    vol_m3_day = perm_cm3_m2_day * 1e-6 * area * partial_pressure_factor * temp_factor
    return vol_m3_day * 0.1786 * 365


if __name__ == "__main__":
    print("ZP (⌀16,4 м), по вариантам плёнки (FEP/Kapton, мкм):")
    for name, f, k in [("тонкая 25/12,5", 25, 12.5), ("средняя 25/25", 25, 25), ("толстая 50/25", 50, 25)]:
        z = zp_mass(fep_um=f, kapton_um=k)
        print(f"  {name}: {z['gm2']:.0f} г/м², плёнка {z['film']:.0f} кг, со швами/лентами/фитингами {z['total']:.0f} кг")
    print("SP (⌀8,2 м):")
    for layers, note in [(1, "давление 2–5 кПа"), (2, "давление 10+ кПа")]:
        s = sp_mass(layers=layers); print(f"  {layers} слой(ёв) ({note}): {s['gm2']:.0f} г/м², {s['total']:.0f} кг")
    A = zp_mass()["area"]
    print(f"\nУтечка He через целую плёнку ZP ({A:.0f} м²):")
    for pf in (0.3, 1.0):
        for tf in (1, 3):
            print(f"  доля парциального давления {pf}, температурный множитель {tf}: {he_permeation_kg_per_year(A, partial_pressure_factor=pf, temp_factor=tf):.2f} кг/год")
    print("  (заправка 74 кг → лимитируют проколы и сгибы, не диффузия)")
