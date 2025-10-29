import numpy as np
from collections import defaultdict
from tqdm import tqdm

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

    def q_learning(self, alpha=0.1, gamma=0.9, epsilon=0.4, start=None, goal=None):
        # Training
        Q = {}
        reward_iteration = []
        # test_reward = [] # To test

        for i in tqdm(range(self.n_episodes), leave=False):
            state = start
            episode_reward = 0.0
            t = 1
            while state != goal and t <= 100:

                if state not in Q:
                    Q[state] = {a: 0.0 for a in self.legal_actions_cache[state]}

                action = self._select_action(Q[state], epsilon)
                next_state, reward = self.env.step(state, action, 'train')
                episode_reward += reward

                if next_state not in Q:
                    Q[next_state] = {a: 0.0 for a in self.legal_actions_cache[next_state]}

                # Bellman equation update
                max_q = max(Q[next_state].values()) if Q[next_state] else 0
                
                current_q = Q[state][action] 
                Q[state][action] += alpha * (reward + gamma * max_q - current_q)

                state = next_state
        
            reward_iteration.append(episode_reward)
            # if (i+1) % 10 == 0:
            #     e_test_reward = self.test(Q, start, goal)
            #     test_reward.append(e_test_reward)

        return Q, reward_iteration

    def _select_action(self, action_values, epsilon):
        """Optimization: use numpy for faster random selection"""
        if np.random.random() < epsilon:
            return np.random.choice(list(action_values.keys()))
        max_value = max(action_values.values())
        max_actions = [a for a, v in action_values.items() if np.isclose(v, max_value)]
        return np.random.choice(max_actions)

    def test(self, Q, start, goals):
        reward_test = 0.0
        state = start
        t = 1
        while state != goals and t <= 100:
            action = self._select_action(Q[state], 0.0)
            next_state, reward = self.env.step(state, action, 'test')
            reward_test += reward
            t += 1
            state = next_state
        return reward_test

# Move the limit function here as it's used by MPRL
def limit(all_actions, previous_action=None):
    """
    Limit action sequence to avoid consecutive opposite actions
    """
    if previous_action is None:
        return all_actions  # Return all actions if no previous action
    
    # Define opposite action mapping
    opposite_actions = {
        0 : 1,
        1 : 0,
        2 : 3,
        3 : 2
    }
    
    # Filter out actions opposite to previous action
    return [action for action in all_actions if action != opposite_actions.get(previous_action)]

# Add SIM function here as it's used by MPRL
def SIM(env, path_set, beta=0.5):
    """Filter multiple paths to optimize runtime"""
    
    if not path_set:
        return []
    
    # Step 1: Select initial base paths
    min_length = min(len(path) for path in path_set)
    base_paths = [path for path in path_set if len(path) == min_length]
    
    # Calculate edge point count
    verge_point = []
    for path in base_paths:
        count = 0
        for point in path:
            if 0 in point or (hasattr(env, 'size') and env.size[0]-1 in point):
                count += 1
        verge_point.append(count)
    
    max_verge = max(verge_point)
    base_paths = [path for path, vp in zip(base_paths, verge_point) if vp == max_verge]
    
    better_path = base_paths.copy()
    path_set = [p for p in path_set if p not in better_path]
    
    if not path_set:
        return better_path
    
    # Step 2: Build initial similarity matrix
    value_array = np.array([[view_distance_with_cosine(env, p, bp)[0] for p in path_set] for bp in better_path])
    
    # Step 3: Dynamic path filtering
    while (len(path_set)>1):
        # Calculate mean and generate filter mask
        mean_value = np.mean(value_array, axis=1, keepdims=True)
        mask = np.all(value_array >= beta * mean_value, axis=0)
        filtered_indices = np.where(mask)[0]
        
        if filtered_indices.size == 0:
            break
            
        # Update path set and similarity matrix
        path_set = [path_set[i] for i in filtered_indices]
        value_array = value_array[:, filtered_indices]
        
        # Select optimal candidate path
        min_values = np.min(value_array, axis=0)
        best_idx = np.argmax(min_values)
        selected_path = path_set[best_idx]
        
        # Update data structure
        better_path.append(selected_path)
        path_set.pop(best_idx)
        value_array = np.delete(value_array, best_idx, axis=1)
        
        # Calculate similarity for new path and merge into matrix
        new_row = np.array([view_distance_with_cosine(env, p, selected_path)[0] for p in path_set])
        value_array = np.vstack([value_array, new_row]) if value_array.size else new_row.reshape(1, -1)

    return better_path

def view_distance_with_cosine(env, path_new,path_contrast):
    """
    Distance and cosine similarity calculation
    path_new: new path
    path_contrast: reference path
    """

    # Path lengths
    l = len(path_new)
    L = len(path_contrast)

    # Fill shorter path with goal position to make both paths same length
    if L < l:
        longpath = path_new
        current_path = path_contrast + [path_contrast[-1]]*(l-L) # Fill short path
    elif L > l:
        longpath = path_contrast
        current_path = path_new + [path_new[-1]]*(L-l)
    else:
        longpath = path_new
        current_path = path_contrast

    # Prepare for similarity calculation
    current_path_new_array = np.array(current_path) - current_path[0]
    current_path_new_array = current_path_new_array[1:]
    path_contrast_array = np.array(path_contrast) - path_contrast[0]
    path_contrast_array = path_contrast_array[1:]
    path_new_array = np.array(path_new) - path_new[0]
    path_new_array = path_new_array[1:]

    # Calculate cosine similarity
    dot_product = np.sum(current_path_new_array*path_contrast_array,axis=1) if L>l else np.sum(path_new_array*current_path_new_array,axis=1)
    norm_path_l = np.linalg.norm(current_path_new_array,axis=1) if L>l else np.linalg.norm(path_new_array,axis=1)
    norm_path_L = np.linalg.norm(path_contrast_array,axis=1) if L>l else np.linalg.norm(current_path_new_array,axis=1)
    multiplity = norm_path_l*norm_path_L
    cosine = dot_product/multiplity
    n_cosine = -cosine + 1 
    
    # Calculate distance similarity
    dis = [2/(env.height+env.width)*distance(x,y) for x,y in zip(longpath[1:],current_path[1:])] 
    
    # Combine similarity measures
    smi_max = [min(x,y) for x,y in zip(n_cosine,dis)]
    
    # Average similarity value
    maxvalue = sum(smi_max)/len(smi_max)

    return [maxvalue]

def distance(point1, point2):
    """
    Calculate distance between two points: Manhattan distance
    """
    d = abs(point1[0]-point2[0]) + abs(point1[1]-point2[1])
    return d