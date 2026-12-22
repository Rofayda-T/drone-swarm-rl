import time
import numpy as np
from stable_baselines3 import PPO
from drone_sim import SARSwarmEnv # This imports the environment i just made

def visualize():
    # 1. Load the trained brain
    env = SARSwarmEnv()
    model = PPO.load("sar_swarm_final_model")
    
    obs, _ = env.reset()
    print("--- 🛸 DRONE SWARM MISSION START ---")
    print(f"Victim is at: {env.victim_pos}")
    
    for step in range(100):
        # AI decides what to do
        action, _ = model.predict(obs)
        obs, reward, terminated, truncated, _ = env.step(action)
        
        # Display the drones' positions
        d1, d2, d3 = env.states[0], env.states[1], env.states[2]
        print(f"Step {step} | D1: {d1[:2]} | D2: {d2[:2]} | D3: {d3[:2]} | Total Reward: {reward:.2f}")
        
        # Check if they found the victim
        if terminated:
            print("--- 🎉 VICTIM FOUND! MISSION SUCCESS ---")
            break
        
        time.sleep(0.1) # Slow down so you can see it move

if __name__ == "__main__":
    visualize()