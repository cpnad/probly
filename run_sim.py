from datetime import datetime, timedelta

from simglucose.controller.basal_bolus_ctrller import BBController
from simglucose.simulation.scenario import CustomScenario
from simglucose.simulation.user_interface import simulate

# Startzeit: heute 00:00 Uhr
start_time = datetime.combine(datetime.now().date(), datetime.min.time())

# Mahlzeiten: (Stunden nach Start, Kohlenhydrate in g)
scenario = CustomScenario(start_time=start_time, scenario=[(7, 45), (12, 70), (18, 80)])

results = simulate(
    sim_time=timedelta(hours=24),
    scenario=scenario,
    controller=BBController(),          # Basal-Bolus-Regler
    patient_names=["adolescent#001"],   # z. B. auch "adult#001", "child#001"
    cgm_name="Dexcom",
    cgm_seed=1,
    insulin_pump_name="Insulet",
    start_time=start_time,
    save_path="./results",
    animate=False,
    parallel=False,
)

print(results.head())
