# Autonomous Drone Swarm for Search and Rescue

Reinforcement learning project in which three simulated drones learn to reach an earthquake survivor.

Graduation project, BSc Software Engineering, Haliç University (Istanbul), 2026
Author: **Rofayda Taha** · Advisor: Dr. Mohanad Y. S. Alayedi

**Built with:** Python, PyTorch, Stable-Baselines3 (PPO), Gymnasium

## Why this project

In the first hours after a building collapse, survival chances are highest. This project explores how a small team of drones could learn to reach a survivor, using simulated thermal and ultra-wideband (UWB) radar signals to confirm the find.

## Results

| | Single drone | Three drones |
|---|---|---|
| Success rate | 83% | **93%** |
| Average steps in successful runs | 129 | **126** |
| Shortest successful run | 113 | **106** |

Measured by running each saved model for 300 episodes of up to 200 steps, with actions sampled from the policy (`deterministic=False`).

**What made the difference: reward design.** In the first training run, the single drone never found the victim in 100,000 steps: every episode hit the 200-step limit. After adding a reward for moving closer to the victim, it learned to reach the target. The logs are in `sar_results/` (`PPO_1` is the run that never succeeded).

## How it works

- **Environment:** a custom Gymnasium simulation on a 100×100 area with three altitude levels. The victim is at a fixed position, (55, 55).
- **Actions:** each drone can move north, south, east, west, up or down.
- **Control:** one PPO policy controls all three drones and receives a shared team reward.
- **What the policy sees:** the single drone sees its own position and its two sensor signals. The three-drone policy sees all drone positions and the victim's position.
- **Rewards:** a positive reward for moving closer, a small penalty for each step and a bonus of 100 for finding the victim.

**Confirming the victim** combines two simulated signals that fade with distance `d`. The radar signal works only at ground level:

```
thermal    = exp(-d / 15)
uwb        = exp(-d / 5)      (0 unless the drone is at ground level)
confidence = 0.5 * thermal + 0.5 * uwb
```

The victim is confirmed above 0.85 for three drones and above 0.80 for the single drone.

## Files

| File | What it is |
|---|---|
| `drone_sim.py` | Three-drone environment, training and dataset generation |
| `drone_sim_baseline.py` | Single-drone environment and training |
| `test_and_visualize.py` | Runs the trained three-drone model and prints each step |
| `sar_swarm_final_model.zip` | Trained three-drone model |
| `sar_model_final.zip` | Trained single-drone model |
| `drone_dataset.csv` | Recorded steps from 10 three-drone episodes |
| `sar_results/`, `swarm_logs/` | TensorBoard training logs |
| `RofaydaTaha_GradProject*.pdf` | Project paper |

## Run it

From this folder:

```bash
pip install -r requirements.txt
python test_and_visualize.py
```

The demo stops after 100 steps, which is slightly before the drones can reach the victim. Change `range(100)` to `range(200)` in `test_and_visualize.py` to see a full run.

To train again:

```bash
python drone_sim_baseline.py
python drone_sim.py
```

Training overwrites the saved models, and `drone_sim.py` also overwrites `drone_dataset.csv`.

## Limitations

- The victim's position is fixed, and the three-drone policy is told where it is. The task is learning to navigate there, not searching an unknown area.
- There are no obstacles, collisions, false heat sources or communication limits.
- The policy depends on sampled actions. With `deterministic=True`, neither saved model reached the victim.
- The paper describes a 20×20 grid and reports different figures. The results above come from the code and models in this repository.

**Next steps:** random victim positions, limited drone vision, obstacles and a 3D simulator such as AirSim or Gazebo.

## Contact

**Rofayda Taha** · [Portfolio](https://rofayda-portfolio.vercel.app) · [LinkedIn](https://www.linkedin.com/in/rofaydataha615/) · rofaydabadertaha@gmail.com
