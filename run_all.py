"""Запускает все модели по очереди (≈1–2 мин; основное время — сканирование окон старта)."""
import runpy
for name in ["lift_budget", "mass_layout", "materials_he", "flight_profile", "relay_link", "entry_edl", "orbit_windows", "check_numbers"]:
    print("\n" + "=" * 100 + f"\n{name}.py\n" + "=" * 100)
    runpy.run_module(name, run_name="__main__")
