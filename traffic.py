
import random


# =====================================
# PART 1: TRAFFIC ENVIRONMENT
# =====================================

class TrafficEnvironment:

    def __init__(self, seed=None):

        self.rng = random.Random(seed)

        self.north_south_cars = 0
        self.east_west_cars = 0

        self.current_light = "NS"
        self.time = 0

    def reset(self):

        self.north_south_cars = 0
        self.east_west_cars = 0

        self.current_light = "NS"
        self.time = 0

        return self.get_state()

    def get_state(self):

        ns_level = min(self.north_south_cars // 3, 2)
        ew_level = min(self.east_west_cars // 3, 2)

        return (ns_level, ew_level)

    def step(self, action):

        # 0 = North-South green
        # 1 = East-West green

        if action == 0:
            self.current_light = "NS"

        elif action == 1:
            self.current_light = "EW"

        else:
            raise ValueError("Invalid action")

        # New cars arrive
        if self.rng.random() < 0.7:
            self.north_south_cars += 1

        if self.rng.random() < 0.5:
            self.east_west_cars += 1

        # Cars pass through green light
        if self.current_light == "NS":

            passed = min(2, self.north_south_cars)

            self.north_south_cars -= passed

        else:

            passed = min(2, self.east_west_cars)

            self.east_west_cars -= passed

        # Calculate waiting cars
        total_waiting = (
            self.north_south_cars
            + self.east_west_cars
        )

        # Reward
        reward = -total_waiting

        self.time += 1

        next_state = self.get_state()

        return next_state, reward


# =====================================
# PART 2: Q-LEARNING AGENT
# =====================================

class QLearningAgent:

    def __init__(self):

        # Available actions
        self.actions = [0, 1]

        # Learning parameters
        self.alpha = 0.1
        self.gamma = 0.9
        self.epsilon = 0.1

        # Create Q-table
        self.q_table = {}

        for ns in range(3):

            for ew in range(3):

                state = (ns, ew)

                self.q_table[state] = [0.0, 0.0]

    def choose_action(self, state):

        # Exploration
        if random.random() < self.epsilon:

            return random.choice(self.actions)

        # Exploitation
        return self.q_table[state].index(
            max(self.q_table[state])
        )

    def learn(self, state, action, reward, next_state):

        old_value = self.q_table[state][action]

        future_value = max(
            self.q_table[next_state]
        )

        new_value = old_value + self.alpha * (
            reward
            + self.gamma * future_value
            - old_value
        )

        self.q_table[state][action] = new_value



# =====================================
# PART 3: TRAIN OUR AI
# =====================================

traffic = TrafficEnvironment()
agent = QLearningAgent()

# Number of training episodes
episodes = 5000

# Steps in each episode
steps_per_episode = 100

print("\nTraining started...")

for episode in range(episodes):

    # Reset the traffic environment
    traffic.reset()

    total_reward = 0

    for step in range(steps_per_episode):

        # 1. Observe current traffic
        state = traffic.get_state()

        # 2. Choose an action
        action = agent.choose_action(state)

        # 3. Perform action and receive feedback
        next_state, reward = traffic.step(action)

        # 4. Learn from experience
        agent.learn(
            state,
            action,
            reward,
            next_state
        )

        total_reward += reward

    # Reduce exploration gradually
    agent.epsilon = max(
        0.01,
        agent.epsilon * 0.995
    )

    # Show training progress
    if (episode + 1) % 500 == 0:

        print(
            f"Episode: {episode + 1} | "
            f"Reward: {total_reward} | "
            f"Epsilon: {agent.epsilon:.3f}"
        )


# =====================================
# PART 4: DISPLAY LEARNED KNOWLEDGE
# =====================================

print("\n========== TRAINING COMPLETE ==========")

print("\nFinal Q-table:")

for state, values in agent.q_table.items():

    print(
        f"State: {state} | "
        f"NS: {values[0]:.2f} | "
        f"EW: {values[1]:.2f}"
    )



# =====================================
# PART 5: COMPARE OUR AI WITH RANDOM
# =====================================

def evaluate_controller(controller, seed):

    # Create a new environment
    traffic = TrafficEnvironment(seed=seed)

    # Separate random generator for random controller
    random_agent = random.Random(seed + 10000)

    total_waiting = 0

    steps = 100

    for step in range(steps):

        state = traffic.get_state()

        # Choose action
        if controller == "AI":

            action = agent.choose_action(state)

        else:

            action = random_agent.choice([0, 1])

        # Execute action
        next_state, reward = traffic.step(action)

        # Measure waiting cars
        total_waiting += (
            traffic.north_south_cars
            + traffic.east_west_cars
        )

    average_waiting = total_waiting / steps

    return average_waiting


# Disable exploration during evaluation
agent.epsilon = 0

print("\n========== PERFORMANCE COMPARISON ==========")

ai_results = []
random_results = []

# Test both controllers on the same 100 traffic scenarios
for seed in range(100):

    ai_waiting = evaluate_controller("AI", seed)

    random_waiting = evaluate_controller("Random", seed)

    ai_results.append(ai_waiting)

    random_results.append(random_waiting)


# Calculate average performance
ai_average = sum(ai_results) / len(ai_results)

random_average = sum(random_results) / len(random_results)


print("\nRESULTS:")

print(f"AI average waiting cars: {ai_average:.2f}")

print(f"Random average waiting cars: {random_average:.2f}")


# Compare performance
if ai_average < random_average:

    improvement = (
        (random_average - ai_average)
        / random_average
    ) * 100

    print(f"\nAI reduced average waiting by {improvement:.2f}%")

else:

    print("\nAI did not outperform the random controller yet.")

print("\nEvaluation completed!")
