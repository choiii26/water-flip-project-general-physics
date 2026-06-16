import math
import random
from dataclasses import dataclass
from typing import List, Dict

import pandas as pd
import matplotlib.pyplot as plt


G = 9.81  # gravitational acceleration, m/s^2


@dataclass
class SimConfig:
    # Bottle geometry and mass
    H_cm: float = 23.0
    R_cm: float = 3.3
    bottle_mass_g: float = 25.0
    bottle_capacity_ml: float = 500.0

    # Fill conditions: water amount in percent
    fill_values: List[float] = None

    # Number of trials
    trials_per_condition: int = 300

    # Human throw variation
    mean_launch_speed: float = 3.0       # m/s
    std_launch_speed: float = 0.25       # m/s
    mean_throw_angle_deg: float = 60.0   # degrees
    std_throw_angle_deg: float = 5.0     # degrees
    mean_omega0: float = 13.0            # rad/s
    std_omega0: float = 1.8              # rad/s
    mean_release_height: float = 1.0     # m
    std_release_height: float = 0.05     # m

    # Sloshing model
    mean_spread_fraction: float = 0.55   # fraction of flight time until water spreads
    std_spread_fraction: float = 0.10

    # Success criteria
    landing_angle_tolerance_deg: float = 20.0
    max_final_omega_for_success: float = 7.0  # rad/s

    # Numeric settings
    dt: float = 0.002
    random_seed: int = 42


def smoothstep(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return 3 * x**2 - 2 * x**3


def flight_time(y0: float, speed: float, angle_rad: float) -> float:
    vy = speed * math.sin(angle_rad)
    disc = vy**2 + 2 * G * y0
    return (vy + math.sqrt(disc)) / G


def hcm_water_bottle(H: float, mb: float, mw: float, h: float) -> float:

    return (mb * (H / 2) + mw * (h / 2)) / (mb + mw)


def moment_of_inertia_water_bottle(H: float, R: float, mb: float, mw: float, h: float) -> float:
    hcm = hcm_water_bottle(H, mb, mw, h)

    I_b_center = mb * (6 * R**2 + H**2) / 12
    I_b = I_b_center + mb * (H / 2 - hcm)**2

    I_w_center = mw * h**2 / 12
    I_w = I_w_center + mw * (h / 2 - hcm)**2

    return I_b + I_w


def angle_error_from_upright(theta: float) -> float:
    return abs((theta + math.pi) % (2 * math.pi) - math.pi)


def simulate_one_trial(config: SimConfig, fill_value: float) -> Dict[str, float]:
    # Unit conversion
    H = config.H_cm / 100
    R = config.R_cm / 100
    mb = config.bottle_mass_g / 1000

    # Water amount is always treated as percent
    f = fill_value / 100
    f = max(0.0, min(1.0, f))

    water_ml = config.bottle_capacity_ml * f
    h0 = f * H

    # 1 mL water is approximately 1 g
    mw = water_ml / 1000  # kg

    # Human-like random variation in throwing conditions
    speed = max(0.1, random.gauss(config.mean_launch_speed, config.std_launch_speed))
    angle_deg = random.gauss(config.mean_throw_angle_deg, config.std_throw_angle_deg)
    angle_rad = math.radians(angle_deg)

    omega0 = max(0.1, random.gauss(config.mean_omega0, config.std_omega0))
    y0 = max(0.05, random.gauss(config.mean_release_height, config.std_release_height))

    tf = flight_time(y0, speed, angle_rad)

    spread_fraction = max(
        0.15,
        min(0.95, random.gauss(config.mean_spread_fraction, config.std_spread_fraction))
    )
    spread_time = spread_fraction * tf

    # Initial moment of inertia
    I0 = moment_of_inertia_water_bottle(H, R, mb, mw, max(h0, 1e-6))

    t = 0.0
    theta = 0.0
    omega_final = omega0
    I_final = I0

    while t < tf:
        # Water spreads from h0 to H during flight
        spread_progress = smoothstep(t / spread_time)
        h = h0 + (H - h0) * spread_progress

        I = moment_of_inertia_water_bottle(H, R, mb, mw, max(h, 1e-6))

        # Conservation of angular momentum: I0 * omega0 = I(t) * omega(t)
        omega = omega0 * I0 / I

        theta += omega * config.dt
        omega_final = omega
        I_final = I
        t += config.dt

    err = angle_error_from_upright(theta)
    angle_tol = math.radians(config.landing_angle_tolerance_deg)

    success = (err <= angle_tol) and (omega_final <= config.max_final_omega_for_success)

    return {
        "fill_percent": fill_value,
        "fill_fraction": f,
        "water_ml": water_ml,
        "success": int(success),
        "flight_time_s": tf,
        "launch_speed_m_s": speed,
        "throw_angle_deg": angle_deg,
        "omega0_rad_s": omega0,
        "omega_final_rad_s": omega_final,
        "theta_final_rad": theta,
        "landing_angle_error_deg": math.degrees(err),
        "I0": I0,
        "Ifinal": I_final,
        "I_ratio_final_over_initial": I_final / I0,
        "omega_ratio_final_over_initial": omega_final / omega0,
    }


def run_simulation(config: SimConfig):
    random.seed(config.random_seed)

    all_trials = []
    summary_rows = []

    for fill in config.fill_values:
        trials = [
            simulate_one_trial(config, fill)
            for _ in range(config.trials_per_condition)
        ]

        all_trials.extend(trials)

        success_count = sum(t["success"] for t in trials)
        n = len(trials)
        success_rate = success_count / n * 100

        summary_rows.append({
            "Water amount (%)": fill,
            "Average water amount (mL)": sum(t["water_ml"] for t in trials) / n,
            "Successful trials": success_count,
            "Total trials": n,
            "Success rate (%)": success_rate,
            "Average final angular velocity (rad/s)": sum(t["omega_final_rad_s"] for t in trials) / n,
            "Average final/initial angular velocity ratio": sum(t["omega_ratio_final_over_initial"] for t in trials) / n,
            "Average final/initial moment of inertia ratio": sum(t["I_ratio_final_over_initial"] for t in trials) / n,
            "Average landing angle error (deg)": sum(t["landing_angle_error_deg"] for t in trials) / n,
        })

    df_trials = pd.DataFrame(all_trials)
    df_summary = pd.DataFrame(summary_rows)

    print("\n=== Simulation Summary Results ===")
    print(df_summary.to_string(index=False))

    df_trials.to_csv("bottle_flip_trials.csv", index=False, encoding="utf-8-sig")
    df_summary.to_csv("bottle_flip_summary.csv", index=False, encoding="utf-8-sig")

    print("\nCSV files saved: bottle_flip_trials.csv, bottle_flip_summary.csv")

    # Success rate graph
    plt.figure()
    plt.plot(df_summary["Water amount (%)"], df_summary["Success rate (%)"], marker="o")
    plt.xlabel("Water amount (%)")
    plt.ylabel("Success rate (%)")
    plt.title("Water bottle flip simulation")
    plt.grid(True)
    plt.savefig("bottle_flip_success_rate.png", dpi=200, bbox_inches="tight")
    plt.show()

    # Angular velocity ratio graph
    plt.figure()
    plt.plot(df_summary["Water amount (%)"], df_summary["Average final/initial angular velocity ratio"], marker="o")
    plt.xlabel("Water amount (%)")
    plt.ylabel("Final omega / Initial omega")
    plt.title("Rotational slowing effect")
    plt.grid(True)
    plt.savefig("bottle_flip_omega_ratio.png", dpi=200, bbox_inches="tight")
    plt.show()

    print("Graphs saved: bottle_flip_success_rate.png, bottle_flip_omega_ratio.png")


def build_default_config():
    config = SimConfig()
    config.fill_values = [10, 20, 30, 40, 50]
    return config


def main():
    config = build_default_config()

    # You can change settings here if needed.
    # Example:
    # config.trials_per_condition = 500
    # config.mean_launch_speed = 3.2

    run_simulation(config)


if __name__ == "__main__":
    main()