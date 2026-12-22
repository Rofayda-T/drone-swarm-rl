import numpy as np

import gymnasium as gym

from stable_baselines3 import PPO

import os



# --- 1. THE ENVIRONMENT ---

class EarthquakeSAR(gym.Env):

    def __init__(self):

        super().__init__()

        # Grid 100x100. Obs: [Agent_X, Agent_Y, Agent_Z, Thermal_Sig, UWB_Sig]

        self.observation_space = gym.spaces.Box(low=0, high=100, shape=(5,), dtype=np.float32)

        # 6 Actions: N, S, E, W, Up, Down

        self.action_space = gym.spaces.Discrete(6)

       

        # Scenario: Victim at (55, 55) under rubble

        self.victim_pos = np.array([55, 55])

        self.reset()



    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        self.state = np.array([0, 0, 2], dtype=np.float32) # Start at Base Station (Alt 2)

        self.steps = 0

        return self._get_obs(), {}



    def _get_obs(self):

        dist = np.linalg.norm(self.state[:2] - self.victim_pos)

        thermal = np.exp(-dist / 15.0)

        # UWB only works at Ground (Z=0)

        uwb = np.exp(-dist / 5.0) if self.state[2] == 0 else 0.0

        return np.array([self.state[0], self.state[1], self.state[2], thermal, uwb], dtype=np.float32)



    def step(self, action):

        # 1. CALCULATE DISTANCE BEFORE MOVEMENT (Potential function start)

        prev_dist = np.linalg.norm(self.state[:2] - self.victim_pos)



        # 2. MOVEMENT LOGIC

        if action == 0 and self.state[1] < 100: self.state[1] += 1

        elif action == 1 and self.state[1] > 0: self.state[1] -= 1

        elif action == 2 and self.state[0] < 100: self.state[0] += 1

        elif action == 3 and self.state[0] > 0: self.state[0] -= 1

        elif action == 4 and self.state[2] < 2: self.state[2] += 1

        elif action == 5 and self.state[2] > 0: self.state[2] -= 1



        # 3. GET NEW OBSERVATION & CALCULATE NEW DISTANCE

        obs = self._get_obs()

        current_dist = np.linalg.norm(self.state[:2] - self.victim_pos)

        conf = 0.5 * obs[3] + 0.5 * obs[4] # Sensor Fusion

       

        # 4. REWARD CALCULATION

        reward = -0.1 # Base time penalty

       

        # --- ADD REWARD SHAPING HERE ---

        # Reward the drone for reducing distance (Shaping factor k=1.0)

        dist_reward = (prev_dist - current_dist) * 1.0

        reward += dist_reward

        # -------------------------------



        terminated = False

        if conf > 0.8: # Success!

            reward += 100 # Keep the success bonus

            terminated = True

       

        self.steps += 1

        truncated = True if self.steps >= 200 else False

        return obs, reward, terminated, truncated, {}

   



# --- 2. TRAINING & LOGGING ---

if __name__ == "__main__":

    env = EarthquakeSAR()

   

    # We used a simple MlpPolicy because it runs fast on my i7 CPU

    model = PPO("MlpPolicy", env, verbose=1, tensorboard_log="./sar_results/")



    print(" Starting Simulation... Training for 100,000 steps.")

    model.learn(total_timesteps=100000)

   

    model.save("sar_model_final")

    print(" Training Complete. Data saved to folder: sar_results")