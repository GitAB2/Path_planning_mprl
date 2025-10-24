import random
import numpy as np
from collections import defaultdict
from environment import Env
from tqdm import tqdm
from method.a_star import AStarAgent

class QLearningAgent:
    def __init__(self, env, actions, n_episodes):
        self.actions = actions
        self.n_episodes = n_episodes
        self.env = env
        # Pre-cache legal actions for all possible states
        self.legal_actions_cache = defaultdict(list)
        for state in env.able_state:
            self._cache_legal_actions(state)

    def _cache_legal_actions(self, state):
        """Pre-calculate legal actions for specified state"""
        valid_actions = []
        for action in self.actions:
            next_state = self.env.get_state_action_space(state, action)
            if next_state in self.env.able_state:
                valid_actions.append(action)
        self.legal_actions_cache[state] = valid_actions

    def q_learning_with_human(self, alpha=0.1, gamma=0.9, epsilon=0.4, start=None, goals=None, human_simulator=None):
        if human_simulator is None:
            print("Please input human simulator")
            exit(1)
        Q = defaultdict(lambda: {})

        reward_iteration = []
        for i in tqdm(range(self.n_episodes), leave=False):
            state = start
            episode_reward = 0.0
            human_simulator.reset()
            while state != goals:
                if state not in Q:
                    Q[state] = {a: 0.0 for a in self.legal_actions_cache[state]}
                
                action = self._select_action(Q[state], epsilon)
                next_state, reward = self.env.step(state, action, 'train')
                human_state = [human.state for human in human_simulator.agents]
                human_simulator._simulate_step()
                for i, human in enumerate(human_simulator.agents):
                    if (human.state == next_state):
                        reward -= 2
                    if (human.state == state and human_state[i] == next_state):
                        reward -= 2

                    # Calculate Q-value for current state-action
                    episode_reward += reward

                if next_state not in Q:
                    Q[next_state] = {a: 0.0 for a in self.legal_actions_cache[next_state]}

                max_q = max(Q[next_state].values()) if Q[next_state] else 0
                current_q = Q[state][action] 
                Q[state][action] += alpha * (reward + gamma * max_q - current_q)
                
                state = next_state
        
            reward_iteration.append(episode_reward)
        return Q, reward_iteration

    def _select_action(self, action_values, epsilon):
        """Optimization: use numpy for faster random selection"""
        if np.random.random() < epsilon:
            return np.random.choice(list(action_values.keys()))
        max_value = max(action_values.values())
        max_actions = [a for a, v in action_values.items() if v == max_value]
        return np.random.choice(max_actions)

def path_generator_with_human(env, Q_dict, start, agent_goals, budget):
    state = start
    path = [state]
    t = 0
    while state != agent_goals and t < budget:
        # Get Q-values for all available actions at current state
        action_values = Q_dict.get(state)
        
        # Select actions with maximum Q-value
        max_q = max(action_values.values())
        best_actions = [a for a, q in action_values.items() if q == max_q]
        
        unvisited_optimal = []
        for action in best_actions:
            next_state, _ = env.step(state, action, 'path')
            if next_state not in path:
                unvisited_optimal.append((action, next_state))

        # 3. Unvisited optimal actions exist: randomly choose one
        if unvisited_optimal:
            chosen_action, next_state = random.choice(unvisited_optimal)
        
        # 4. No unvisited optimal actions: global search by Q-value descending order
        else:
            sorted_actions = sorted(action_values.items(), key=lambda x: -x[1])
            for action, q in sorted_actions:
                next_state, _ = env.step(state, action, 'path')
                if next_state not in path:
                    chosen_action = action
                    break
            else:  # All actions lead to cycles, force choose optimal action
                chosen_action = random.choice(best_actions)
                next_state, _ = env.step(state, chosen_action, 'path')
        state = next_state
        path.append(state)
        t += 1
   
    return path