import numpy as np
import gymnasium as gym
from stable_baselines3 import PPO
import pandas as pd # To save my Dataset
import os

# --- 1. THE SWARM ENVIRONMENT ---
class SARSwarmEnv(gym.Env):
    def __init__(self):
        super().__init__()
        self.num_drones = 3
        # Obs: [x1, y1, z1, x2, y2, z2, x3, y3, z3, Victim_X, Victim_Y]
        self.observation_space = gym.spaces.Box(low=0, high=100, shape=(self.num_drones * 3 + 2,), dtype=np.float32)
        # 3 drones, each with 6 actions
        self.action_space = gym.spaces.MultiDiscrete([6] * self.num_drones)
        
        self.victim_pos = np.array([55, 55])
        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # Initial positions: Drones start spread out at Alt 2
        self.states = np.array([[0, 0, 2], [5, 0, 2], [0, 5, 2]], dtype=np.float32)
        self.steps = 0
        return self._get_obs(), {}

    def _get_obs(self):
        obs = self.states.flatten()
        return np.concatenate([obs, self.victim_pos]).astype(np.float32)

    def step(self, actions):
        rewards = 0
        terminated = False
        
        # 1. Update each drone
        for i in range(self.num_drones):
            prev_dist = np.linalg.norm(self.states[i][:2] - self.victim_pos)
            
            # Movement logic
            act = actions[i]
            if act == 0 and self.states[i][1] < 100: self.states[i][1] += 1 # N
            elif act == 1 and self.states[i][1] > 0: self.states[i][1] -= 1 # S
            elif act == 2 and self.states[i][0] < 100: self.states[i][0] += 1 # E
            elif act == 3 and self.states[i][0] > 0: self.states[i][0] -= 1 # W
            elif act == 4 and self.states[i][2] < 2: self.states[i][2] += 1 # Up
            elif act == 5 and self.states[i][2] > 0: self.states[i][2] -= 1 # Down

            curr_dist = np.linalg.norm(self.states[i][:2] - self.victim_pos)
            
            # 2. Reward Shaping (Distance + Sensor Fusion)
            # Individual reward for moving closer
            rewards += (prev_dist - curr_dist) * 0.5 
            
            # 3. Detection Check
            thermal = np.exp(-curr_dist / 15.0)
            uwb = np.exp(-curr_dist / 5.0) if self.states[i][2] == 0 else 0.0
            if (0.5 * thermal + 0.5 * uwb) > 0.85:
                rewards += 100
                terminated = True # Team success!

        # Time penalty
        rewards -= 0.1
        self.steps += 1
        truncated = True if self.steps >= 200 else False
        
        return self._get_obs(), rewards, terminated, truncated, {}

# --- 2. THE DATASET GENERATOR ---
def generate_dataset(model, env, num_episodes=10):
    print("📊 Generating Dataset for USB...")
    data = []
    for ep in range(num_episodes):
        obs, _ = env.reset()
        done = False
        while not done:
            action, _ = model.predict(obs)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            data.append({"step": env.steps, "obs": obs.tolist(), "action": action.tolist(), "reward": reward})
            obs = next_obs
            done = terminated or truncated
    
    df = pd.DataFrame(data)
    df.to_csv("drone_dataset.csv", index=False)
    print("📂 Dataset saved as 'drone_dataset.csv'")

# --- 3. EXECUTION ---
if __name__ == "__main__":
    env = SARSwarmEnv()
    model = PPO("MlpPolicy", env, verbose=1, tensorboard_log="./swarm_logs/")

    print("🚀 Training SWARM for 150,000 steps...")
    model.learn(total_timesteps=150000)
    
    model.save("sar_swarm_final_model")
    generate_dataset(model, env) 