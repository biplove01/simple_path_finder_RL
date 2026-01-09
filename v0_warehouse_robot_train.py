import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import random
import pickle
import os
import v0_warehouse_robot_env

# Train using Q-Learning
def run_q(episodes, is_training=True, render=True):
  env = gym.make('warehouse_robot_v0', render_mode='human' if render else None)

  if is_training:
    # if training, initialize the Q table, a 5D vector: [robot_row_pos, robot_col_pos, target_row_pos, target_col_pos, actions]
    q = np.zeros((env.unwrapped.grid_rows, env.unwrapped.grid_cols, env.unwrapped.grid_rows, env.unwrapped.grid_cols, env.action_space.n))
  else:
    # If testing, load Q table from file
    f = open('v0_warehouse_solution.pkl', 'rb')
    q = pickle.load(f)
    f.close()

  # Hyperparameters
  learning_rate_a = 0.9     # alpha
  discount_factor_g = 0.9   # Gamma or discount rate
  epsilon = 1

  # Array to keep track of steps per episode for the robot to find the target
  # We know that the robot will inevitabely find the target, so the reward is always obtained
  # so we want to know if the robot is reaching the target efficiently
  steps_per_episode = np.zeros(episodes)

  step_count = 0

  for i in range(episodes):
    if render:
      print(f"Episode: {i}")

    state = env.reset()[0]
    terminated = False

    while not terminated:
      # select action based on epsilon greedy
      if is_training and random.random() < epsilon:
        # select random action
        action = env.action_space.sample()
      else:
        # convert state of [1,2,3,4] into (1,2,3,4). use this to index the 4th dimention of 5D array.
        q_state_idx = tuple(state)
        action = np.argmax(q[q_state_idx])

      # Perform action
      new_state, reward, terminated, _, _ = env.step(action)

      # convert state of [1,2,3,4] and action of [1] into (1,2,3,4,1), use this to index the 5th dimention of the 5D array
      q_state_action_idx = tuple(state) + (action,)

      # convert new_state of [1,2,3,4] into (1,2,3,4), use this to index into the 4th dimention of the 5D array.
      q_new_state_idx = tuple(new_state)

      if is_training:
        # update q table
        q[q_state_action_idx] = q[q_state_action_idx] + learning_rate_a * (
          reward + discount_factor_g * np.max(q[q_new_state_idx]) - q[q_state_action_idx]
          )

      # update current state
      state = new_state

      # record steps
      step_count += 1

      if terminated:
        steps_per_episode[i] = step_count
        step_count = 0

    # Decrearse epsilon
    epsilon = max(epsilon - 1/episodes, 0)

  env.close()


  # Graph steps
  sum_steps = np.zeros(episodes)
  for t in range(episodes):
    sum_steps[t] = np.mean(steps_per_episode[max(0, t-100): (t+1)])

  plt.plot(sum_steps)
  plt.savefig('v0_warehouse_solution.png')


  if is_training:
    f = open('v0_warehouse_solution.pkl', 'wb')
    pickle.dump(q, f)
    f.close()

if __name__ == '__main__':

  # Train/ test using Q-learning
  # run_q(1000, is_training=True, render= False)
  run_q(1, is_training=False, render= True)
