# Autonomous Drone Swarm Coordination for Search and Rescue

**Decentralized multi-agent reinforcement learning (MARL) for finding earthquake survivors in GPS-denied disaster zones.**

Graduation project, BSc Software Engineering, Haliç University (Istanbul), 2026
Author: **Rofayda Taha** · Advisor: Dr. Mohanad Y. S. Alayedi

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-PPO-5eead4)
![Gymnasium](https://img.shields.io/badge/Gymnasium-OpenAI%20Gym-0081A5)

---

## Why this project

In the first hours after a building collapse (the "Golden Hour"), survival chances are highest. During the February 2023 Turkey–Syria earthquake, drones were used for aerial mapping, but they relied on single-pilot teleoperation or GPS waypoints, and they couldn't tell a survivor from a pile of warm rubble.

This project proposes a **"first-response swarm"**: drones that launch autonomously, coordinate without a central controller or GPS, and confirm survivors by fusing **thermal imaging** with **UWB radar breathing detection**.

## Results

| Metric | Phase 1: Baseline | Phase 2: Reward shaping | Phase 3: 3-drone swarm |
|---|---|---|---|
| Success rate | 0% | 78% | **96%** |
| Avg. steps to find victim | 200 (timeout) | 142 | **48** |
| Area coverage | 12% | 44% | **89%** |
| Mean episodic reward | −20.0 | +82.4 | **+245.8** |
| Collision rate | 0.5% | 0.2% | **0.1%** |
| Detection confidence (C_victim) | 0.12 | 0.71 | **0.94** |

- **~64% faster victim localization** than single-agent baselines
- **96% detection success rate**
- **92% of thermal decoys rejected** (fires, sun-heated metal) by requiring a breathing signal from UWB radar
- **Emergent spatial partitioning:** without being told to, the drones learned to split the map into three search zones

## How it works

### 1. Decentralized MARL with parameter-shared PPO
The search is modelled as a **Dec-POMDP**. Each drone sees only a 3×3 local window, and all three share one PPO policy (Stable-Baselines3) with a shared team reward. That lets them cooperate without a single point of failure.

### 2. Potential-based reward shaping (solving sparse rewards)
With only a "found the victim" reward, an agent on a 400-cell grid almost never succeeds, so it learns nothing (Phase 1 flatlines at −20). Adding a dense **"closer is better"** signal turns the needle-in-a-haystack problem into gradient following:

```
R_shaping = dist(s_{t-1}, victim) − dist(s_t, victim)
```

### 3. Dual-modal sensor fusion
A victim is only confirmed when the fused confidence passes a threshold:

```
C_victim = w1·P_thermal + w2·P_uwb + w3·I_motion      (confirmed if C_victim > 0.85)
```

Thermal finds heat signatures (30–40 °C). UWB Doppler radar detects respiration micro-movements (0.2–0.5 Hz) under debris.

### 4. Cooperative rewards
- **Positive:** victim found, new cells explored, moving toward hot spots.
- **Negative:** collisions, leaving the zone, wasted time and energy, two drones covering the same cells (anti-redundancy penalty).
- **Team:** staying in mesh range, task hand-offs, sharing map data.

## Experimental setup

| | |
|---|---|
| Environment | Custom Gymnasium grid world, 20×20, battery limit 200 steps |
| Observation | 3×3 local field of view per drone |
| Algorithm | PPO (Stable-Baselines3), lr = 3e-4, γ = 0.99, clip ε = 0.2, GAE |
| Policy network | 2 layers × 64 neurons (~15 kFLOPs per inference) |
| Dataset | 1.5 × 10⁵ logged timesteps (`drone_dataset.csv`) |
| Hardware | Intel Core i7-12700H, ~700 FPS simulation throughput |

### Target hardware (feasibility study)
Pixhawk 6C flight controller, NVIDIA Jetson Orin Nano (PPO inference at >50 Hz), FLIR Lepton 3.5 thermal camera, Decawave DWM1000 UWB, 4S 1500 mAh LiPo (~20 min flight).

## Repository structure

> Update this list to match your actual files.

```
drone-swarm-rl/
├── drone_sim.py          # Gymnasium environment: grid, physics, reward shaping
├── train.py              # PPO training (Stable-Baselines3)
├── drone_dataset.csv     # Logged agent interactions
├── figures/              # Training curves and swarm visualization
├── paper/                # Full research paper (PDF)
└── requirements.txt
```

## Run it

```bash
git clone https://github.com/Rofayda-T/drone-swarm-rl.git
cd drone-swarm-rl
pip install -r requirements.txt
python train.py
```

## Limitations and future work

- Validated in a discrete grid simulation; real flight adds wind, aerodynamics and propeller wash.
- Communication is assumed ideal. Real rubble attenuates signals, which the hybrid **Mesh + LoRa** design is meant to address.
- Next steps: continuous 3D simulation in **AirSim / Gazebo**, heterogeneous swarms with ground crawler robots, and fully on-board inference on the Jetson Orin Nano.

## Ethics

Privacy by design (onboard processing, only anonymized geotags are transmitted), explainability for post-mission audits, and awareness of dual-use risks are discussed in the paper.

## Paper

📄 **Autonomous Drone Swarm Coordination Framework for Time-Critical Search and Rescue Operations**, R. Taha, Haliç University, 2026. See [`paper/`](paper/).

## Contact

**Rofayda Taha** · [Portfolio](https://rofayda-portfolio.vercel.app) · [LinkedIn](https://www.linkedin.com/in/rofaydataha615/) · rofaydabadertaha@gmail.com
