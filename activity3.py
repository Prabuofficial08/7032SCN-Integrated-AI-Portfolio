import numpy as np
import random

# -------------------------------
# Food Demand States and Actions
# -------------------------------

states = ["Low", "Medium", "High"]
actions = ["Prepare Less", "Prepare Normal", "Prepare More"]

num_states = len(states)
num_actions = len(actions)

# Q-learning Parameters

learning_rate = 0.1
discount_factor = 0.9
epsilon = 0.2
episodes = 500

# Q-table
Q = np.zeros((num_states, num_actions))

episode_rewards = []

# -------------------------------
# Reward Function
# -------------------------------

def get_reward(state, action):

    if state == action:
        return 10

    elif abs(state - action) == 1:
        return 2

    else:
        return -5


# -------------------------------
# Choose Action (Epsilon-Greedy)
# -------------------------------

def choose_action(state):

    if random.uniform(0, 1) < epsilon:
        return random.randint(0, num_actions - 1)

    return np.argmax(Q[state])


# -------------------------------
# Simulate Environment
# -------------------------------

def next_state():

    return random.randint(0, num_states - 1)


# -------------------------------
# Training
# -------------------------------

print("=" * 50)
print("Training Q-Learning Agent")
print("=" * 50)

for episode in range(episodes):

    state = random.randint(0, num_states - 1)

    total_reward = 0

    for step in range(10):

        action = choose_action(state)

        reward = get_reward(state, action)

        new_state = next_state()

        Q[state, action] = Q[state, action] + learning_rate * (
            reward
            + discount_factor * np.max(Q[new_state])
            - Q[state, action]
        )

        state = new_state

        total_reward += reward

    episode_rewards.append(total_reward)

print("Training Completed")
print()

# -------------------------------
# Display Learned Q-table
# -------------------------------

print("=" * 50)
print("Learned Q-table")
print("=" * 50)

print(Q)
print()

# -------------------------------
# Display Learned Policy
# -------------------------------

print("=" * 50)
print("Learned Policy")
print("=" * 50)

for i in range(num_states):

    best_action = np.argmax(Q[i])

    print(
        f"Demand Level: {states[i]:<8} ---> Recommended Action: {actions[best_action]}"
    )

print()

# -------------------------------
# Training Performance
# -------------------------------

print("=" * 50)
print("Training Performance")
print("=" * 50)

print(f"Episodes Trained : {episodes}")
print(f"Learning Rate    : {learning_rate}")
print(f"Discount Factor  : {discount_factor}")
print(f"Exploration Rate : {epsilon}")
print(f"Average Reward   : {np.mean(episode_rewards):.2f}")
print(f"Maximum Reward   : {np.max(episode_rewards)}")
print(f"Minimum Reward   : {np.min(episode_rewards)}")