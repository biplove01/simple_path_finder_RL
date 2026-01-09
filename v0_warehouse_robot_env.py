import gymnasium as gym
from gymnasium import spaces
from gymnasium.envs.registration import register
from gymnasium.utils.env_checker import check_env

import v0_warehouse_robot as wr
import numpy as np

# register this module as a gym environment. Once registered, the id is usable in gym.make()
register(
  id="warehouse_robot_v0",                                # call it whatever you want
  entry_point='v0_warehouse_robot_env:WarehouseRobotEnv'  # module_name:class_name
)

# implement our own gym env, must inherit from gym.Env

class WarehouseRobotEnv(gym.Env):
  # metadata is a required attribute
  # render_modes in out environment is either None or 'human'
  # render_fps is not used in our env, but we are required to declare a non-zero value
  metadata = {"render_modes": ["human"], 'render_fps': 1}

  def __init__(self, grid_rows=4, grid_cols=5, render_mode=None):
    self.grid_rows = grid_rows
    self.grid_cols = grid_cols
    self.render_mode = render_mode

    # initialize the warehouseRobot problem
    self.warehouse_space_robot = wr.WarehouseRobot(grid_rows=grid_rows, grid_cols=grid_cols)

    # Gym requires defining the action space. The action space is robot's set of possible actions
    # Training code can call action_space.sample() to randomly select an action
    self.action_space = spaces.Discrete(len(wr.RobotAction))

    # Gym requires defining the observation space. The observation space consists of robot's target set of possible po
    # The observation space is used to validate teh observation returned by reset() and stop()
    # Use a 1D vector: [robot_row_pos, robot_col_pos, target_row_pos, target_col_pos]
    self.observation_space = spaces.Box(
      low= np.array([0,0,0,0], dtype=np.int32),
      high= np.array([self.grid_rows-1, self.grid_cols-1, self.grid_rows-1, self.grid_cols-1], dtype=np.int32),
      shape= (4,),
      dtype= np.int32
    )


  # Gym requires a function (and parameters) to reset the environment
  def reset(self, seed=None, options=None):
    super().reset(seed=seed) # gym requires this call to control randomness and reproduce scenarios.

    # Reset the warehouseRobot. Optionally, pass in seed control randomness and reproduct scenarios
    self.warehouse_space_robot.reset(seed=seed)

    # construct hte observation state:
    # [robot_row_pos, robot_col_pos, target_row_pos, target_col_pos]
    obs = np.concatenate((self.warehouse_space_robot.robot_pos, self.warehouse_space_robot.target_pos)).astype(np.int32)


    # Additional info to return. FOr debugging or whatever
    info = {}

    # Render environment
    if self.render_mode == 'human':
      self.render()

    return obs, info

  # Gym requires function (and parameters) to perfom an action
  def step(self, action):
    # Perform action
    target_reached = self.warehouse_space_robot.perform_action(wr.RobotAction(action))

    # Determine reward and termination
    reward = 0
    terminated = False

    if target_reached:
      reward = 1
      terminated = True

    # Construct hte observation state:
    # [robot_row_pos, robot_col_pos, target_row_pos, target_col_pos]
    obs = np.concatenate((self.warehouse_space_robot.robot_pos, self.warehouse_space_robot.target_pos)).astype(np.int32)

    # Additional info to return. FOr debugging or whatever
    info = {}

    # Render environment
    if self.render_mode == 'human':
      print(wr.RobotAction(action))
      self.render()

    # return observation, reward, terminated, truncated (not used), info
    return obs, reward, terminated, False, info


  # Gym requires function to render environment
  def render(self):
    self.warehouse_space_robot.render()


# For unit testing
if __name__ == "__main__":
  env = gym.make('warehouse_robot_v0', render_mode='human')

  # use this to check our custom env
  print("Check enviroment begin")
  check_env(env.unwrapped)
  print("Check environment end")

  # Reset environment
  obs = env.reset()[0]

  # Take some random action
  for i in range(10):
    rand_action = env.action_space.sample()
    obs, reward, terminated, _, _ = env.step(rand_action)
