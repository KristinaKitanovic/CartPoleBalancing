import gymnasium as gym
import numpy as np

# -----------------------------
# 1. Environment for training
# -----------------------------
# During training we do NOT use render_mode="human",
# because rendering slows training a lot.
env = gym.make("CartPole-v1", render_mode ="human")

# -----------------------------
# 2. Discretization setup
# -----------------------------
# We do not use the same number of bins for all variables.
# Pole angle and pole velocity are more important,
# so we give them a bit more detail.
cart_pos_bins = 8
cart_vel_bins = 8
pole_angle_bins = 12
pole_vel_bins = 12

# Q-table shape:
# (cart_pos, cart_vel, pole_angle, pole_vel, action)
q_table = np.zeros((
    cart_pos_bins,
    cart_vel_bins,
    pole_angle_bins,
    pole_vel_bins,
    env.action_space.n
))

# We save the best Q-table seen during training.
best_avg_reward = -float("inf")
best_q_table = np.copy(q_table)


def discretize_state(observation):
    """
    Converts continuous CartPole observation into discrete bins
    so we can use a Q-table.
    """
    cart_pos, cart_vel, pole_angle, pole_vel = observation

    bins = [
        np.linspace(-2.4, 2.4, cart_pos_bins - 1),
        np.linspace(-3.0, 3.0, cart_vel_bins - 1),
        np.linspace(-0.209, 0.209, pole_angle_bins - 1),  # about +/- 12 degrees
        np.linspace(-3.0, 3.0, pole_vel_bins - 1)
    ]

    state = (
        np.digitize(cart_pos, bins[0]),
        np.digitize(cart_vel, bins[1]),
        np.digitize(pole_angle, bins[2]),
        np.digitize(pole_vel, bins[3])
    )

    return state


# -----------------------------
# 3. Q-learning parameters
# -----------------------------
alpha = 0.1       # learning rate
gamma = 0.99      # discount factor

epsilon = 1.0     # exploration at the beginning
epsilon_decay = 0.999
epsilon_min = 0.05

num_episodes = 5000
rewards = []

# -----------------------------
# 4. Training
# -----------------------------
for episode in range(num_episodes):
    observation, info = env.reset()
    state = discretize_state(observation)

    done = False
    total_reward = 0

    while not done:
        # Epsilon-greedy:
        # sometimes random action (explore),
        # otherwise best known action (exploit)
        if np.random.random() < epsilon:
            action = env.action_space.sample()
        else:
            action = np.argmax(q_table[state])

        observation, reward, terminated, truncated, info = env.step(action)
        next_state = discretize_state(observation)

        done = terminated or truncated

        # Extra penalty if the pole actually falls
        # (terminated = failed)
        if terminated:
            reward = -10

        # Q-learning target
        if done:
            target = reward
        else:
            best_next_q = np.max(q_table[next_state])
            target = reward + gamma * best_next_q

        # Q-learning update
        q_table[state][action] = q_table[state][action] + alpha * (
            target - q_table[state][action]
        )

        state = next_state
        total_reward += reward

    rewards.append(total_reward)

    # Save best version of q_table based on last 100 episodes average
    if len(rewards) >= 100:
        avg_reward = np.mean(rewards[-100:])
        if avg_reward > best_avg_reward:
            best_avg_reward = avg_reward
            best_q_table = np.copy(q_table)

    # Reduce exploration gradually
    epsilon = max(epsilon_min, epsilon * epsilon_decay)

    print(f"Episode {episode + 1}: reward = {total_reward}")

print(f"\nTraining average reward: {np.mean(rewards):.2f}")
print(f"Best rolling average reward (last 100): {best_avg_reward:.2f}")

env.close()

# Use the best learned Q-table for testing
q_table = np.copy(best_q_table)

# -----------------------------
# 5. Testing
# -----------------------------
test_env = gym.make("CartPole-v1", render_mode="human")

test_rewards = []
num_test_episodes = 5

for test_episode in range(num_test_episodes):
    observation, info = test_env.reset()
    state = discretize_state(observation)

    done = False
    total_test_reward = 0

    while not done:
        # No random exploration in test phase
        action = np.argmax(q_table[state])

        observation, reward, terminated, truncated, info = test_env.step(action)
        state = discretize_state(observation)

        done = terminated or truncated
        total_test_reward += reward

    test_rewards.append(total_test_reward)
    print(f"Test episode {test_episode + 1}: reward = {total_test_reward}")

print(f"\nAverage test reward: {np.mean(test_rewards):.2f}")

test_env.close()