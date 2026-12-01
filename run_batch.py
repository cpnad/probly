from datetime import datetime, timedelta

from simglucose.controller.basal_bolus_ctrller import BBController
from simglucose.simulation.scenario_gen import RandomScenario
from simglucose.simulation.user_interface import simulate

start_time = datetime.combine(datetime.now().date(), datetime.min.time())

# 10 verschiedene Patienten: Kinder, Jugendliche, Erwachsene
patients = [
    "child#001", "child#004", "child#007",
    "adolescent#002", "adolescent#005", "adolescent#008",
    "adult#001", "adult#003", "adult#006", "adult#009",
]

for i, patient in enumerate(patients, start=1):
    simulate(
        sim_time=timedelta(hours=24),
        scenario=RandomScenario(start_time=start_time, seed=i),  # zufällige Mahlzeiten
        controller=BBController(),
        patient_names=[patient],
        cgm_name="Dexcom",
        cgm_seed=i,
        insulin_pump_name="Insulet",
        start_time=start_time,
        save_path=f"./results/sim_{i:02d}",
        animate=False,
        parallel=False,
    )
