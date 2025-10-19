#encoding:UTF-8
import argparse
import heapq
import multiprocessing
from matplotlib import patches
import numpy as np
import random
import copy
import seaborn
import yaml
from environment import Env
from collections import Counter, defaultdict
import time
import matplotlib.pyplot as plt
from tqdm import tqdm
from abc import ABC, abstractmethod
from pathlib import Path
from mluti_paths import MultiPathGenerator
from method.a_star import AStarAgent
from method.mdp import QLearningAgent as MDPQLearningAgent, path_generator_with_human
from method.mprl import QLearningAgent as MPRLQLearningAgent, limit, SIM, view_distance_with_cosine, distance

class Agent(ABC):
    """Base agent class"""
    def __init__(self, start_state, goal_state, agent_id):
        self.state = start_state      # Current state
        self.goal = goal_state        # Goal state
        self.back_point = None       # Backtrack point
        self.path = [start_state]     # Path taken
        self.agent_id = agent_id      # Agent unique identifier
        self.num_neighbors = 0        # Number of neighbors
        
    @abstractmethod
    def get_next_state(self, occupied_positions):
        """Get next state (to be implemented in subclass)"""
        pass

class HumanAgent(Agent):
    """Human agent class"""
    def __init__(self,  env, start_state, goal_state, agent_id, factor):
        super().__init__(start_state, goal_state, agent_id)
        self.neighbors_cache = {}  # Neighbors cache
        self.factor = factor # Action factor
        self.env = env

    def get_neighbors(self):
        """Get valid neighbor states (considering obstacles and collisions)"""
        if self.state not in self.neighbors_cache:
            self.neighbors_cache[self.state] = self.env.get_legal_neighbors_human(self.state)
        return self.neighbors_cache[self.state]
    
    def get_next_state(self, occupied_positions):
        """Calculate next state for human agent (with collision detection)"""
        if self.state == self.goal:
            return self.state
            
        # Get candidate neighbors (exclude occupied positions)
        occupied_set = set(occupied_positions)
        next_states = [s for s in self.get_neighbors() if s not in occupied_set]
        
        # Goal priority check
        if self.goal in next_states:
            return self.goal

        # Handle waiting action
        if len(next_states) <= 1:
            return self.state
        else:
            some_condition = [self.state]
        
        # Exclude backtrack point
        if self.back_point and self.back_point != self.state:
            some_condition.append(self.back_point)
        checked_next_states = [s for s in copy.deepcopy(next_states) if s not in some_condition]

        if not checked_next_states:
            # Backtrack mechanism
            return self.back_point
            
        # Dynamic weight calculation
        distances = [self.env.manhattan_distance(s, self.goal) if s not in some_condition else float('inf') for s in next_states]
        min_dist = min(distances)
        min_indices = [i for i, d in enumerate(distances) if d == min_dist]
        n_valid = len(min_indices)
        weights = [0.0]*len(next_states)
        value = 1 - (len(next_states)-n_valid)*self.factor
        base_weight = value / n_valid
        weights = [base_weight if i in min_indices else self.factor for i,_ in enumerate(next_states)]

        # Random exploration for other states
        if len(next_states) != len(weights):
             print(f"Error: next_state length {len(next_states)}, probabilities length {len(weights)}")
        chosen = random.choices(next_states, weights=weights, k=1)[0]

        if chosen != self.state and self.state in occupied_positions:
            occupied_positions.remove(self.state)
        self.back_point = self.state if chosen != self.state else self.back_point
        return chosen

class MultiHumanSimulator:
    """多智能体模拟器"""
    def __init__(self, env, human_start, human_goal, n_humans, steps_per_sim=30):
        self.env = env
        self.num_agents = n_humans
        self.steps_per_sim = steps_per_sim
        self.agents = [HumanAgent(
            env,
            start_state = human_start[i],
            goal_state = human_goal[i],
            factor = 0.1,
            agent_id=i
        ) for i in range(n_humans)]
        self.conflict_count = 0

    def _get_next_state(self, agent, occupied):
        """计算代理的下一个状态（含碰撞检测）"""
        return agent.get_next_state(occupied)
    
    def _simulate_step(self):
        """单步模拟所有代理"""
        # 收集当前所有占用位置
        all_neigibors = []
        for agent in self.agents:
            neighbors = agent.get_neighbors()
            agent.num_neighbors = len(neighbors)
            all_neigibors.extend(neighbors)
        neighbors_count = Counter(all_neigibors)
        occupied = [point for point, count in neighbors_count.items() if count > 1]
        
        # 类似于并行运行，但是有一个先后顺序
        
        # 按照顺序来选择动作，同一时间步中避免冲突
        self.agents.sort(key=lambda x: x.num_neighbors, reverse=True)
        
        # 更新代理状态（冲突解决：优先保留原有位置的代理）
        for agent in self.agents:
            if agent.state == agent.goal:
                continue
            next_state = self._get_next_state(agent, occupied)
            agent.path.append(next_state)
            agent.state = next_state

            # 检查是否与其他代理的目标位置冲突
        for agent in self.agents:
            conflict = any(
                agent.state == other_agent.state 
                for other_agent in self.agents 
                if agent.agent_id != other_agent.agent_id)
            if conflict:
                self.conflict_count += 1
        
        # 执行状态更新
        # for agent in self.agents:
        #     agent.path.append(agent.next_state)
        #     agent.state = agent.next_state
    
    def simulate(self, num_sims=2000):
        """执行多次模拟"""
        all_paths = []
        for _ in range(num_sims):
            # 重置所有代理状态
            for agent in self.agents:
                agent.state = agent.path[0]
                agent.path = [agent.path[0]]
            
            # 运行完整模拟
            for _ in range(self.steps_per_sim):
                self._simulate_step()
            
            # 收集路径
            all_paths.extend([agent.path for agent in self.agents])

        for path in all_paths:
            if len(path) < self.steps_per_sim:
                path.extend([path[-1]]*(self.steps_per_sim-len(path)))
        # a_path = [path for path in all_paths if path[-1] == agent.goal]
        # print("人的路径：",a_path[0])
        return all_paths
    
    def reset(self):
        """重置模拟器状态"""
        for agent in self.agents:
            agent.state = agent.path[0]
            agent.path = [agent.path[0]]

class RiskCalculator:
    """Risk calculator (supports multi-agent)"""
    def __init__(self, all_paths, total_steps, num_sims, show = False):
        self.all_paths = all_paths
        self.total_steps = total_steps+1
        self.num_sims = num_sims
        self.show = show

    def calculate_risk(self,env):
        """Calculate comprehensive risk map"""
        risk_map = defaultdict(lambda: defaultdict(float))
        
        for step in range(self.total_steps):
            # Count all agent positions at this time step
            position_counts = Counter()
            for path in self.all_paths:
                if step < len(path):
                    position_counts[path[step]] += 1
            
            # Calculate risk values
            for pos, count in position_counts.items():
                density = count / self.num_sims
                risk = density
                risk_map[step][pos] = risk
        
        # Visualize risk map
        if self.show: 
            all_occu = copy.deepcopy(risk_map)
            for step in range(self.total_steps):
                fig = plt.figure(figsize=(10,10))
                ax = fig.add_subplot(1, 1, 1)
                ax.xaxis.tick_top()
                grid = [[0 for _ in range(env.width)] for _ in range(env.height)]
                for v in env.obstacles:
                    grid[v[1]][v[0]] = 1 
                for i in all_occu[step]:
                    grid[i[1]][i[0]] += all_occu[step][i]

                seaborn.heatmap(grid, square= True, cbar= False, cmap="Greys", linewidths = 1, linecolor="black", annot= True, fmt=".3g")
                for i in all_occu[step]:
                    ax.add_patch(patches.Rectangle((i[0], i[1]),1,1,edgecolor = 'red',facecolor = 'red',fill=False))

                ax.set_title('j')
                ax.set_ylabel('i')
                fig.savefig("log_path/constraint_"+"_TH_"+str(len(all_occu))+"_step_"+str(step)+".pdf")
                plt.clf()
                plt.close()
        return risk_map

def safer_path(path_set,risk_map):
    """
    Safe path selection in environment with random human movement
    """
    risk_set = []
    
    # Calculate risk value for each path: r = sum(Pt(i,j))
    for path in path_set: 
        r = 0
        for i in range(len(path)):
            r += risk_map[i].get(path[i]) if path[i] in risk_map[i].keys() else 0
            if i < len(path)-1:
                r += risk_map[i].get(path[i+1]) * risk_map[i+1].get(path[i]) if path[i] in risk_map[i+1].keys() and path[i+1] in risk_map[i].keys() else 0     
        risk_set.append(r)
    min_risk = min(risk_set)
    min_indices = [i for i,risk in enumerate(risk_set) if risk == min_risk]

    random_index = random.choice(min_indices)
    return path_set[random_index]

def simulation(env,step):
	# Human path at each time step
    plan = []
    state = human_start
    plan.append(state)
    back_point = None

    # Simulate human walking path, record all states
    for _ in range(step):
        next_state = env.human_next_state(state,human_goal,back_point)
        plan.append(next_state)
        back_point = state if next_state != state else back_point
        state = next_state

    return plan

def Evaluation_collision_with_human(path,simulator,agent_goal):
    """
    Simulate agent following safest path while humans start from their positions
    :param agent_path: Agent's safe path
    :param human_start: Human starting positions
    :param env: Environment object
    :param steps: Number of simulations
    :return: Collision count
    """
    collision_count = 0
    agent_state = path[0]
    human_path = []
    
    length = len(path)
    collision_position = []
    collision_step = []
    conflict = False
    reward = length*(-0.1)
    if path[-1] == agent_goal:
        reward += 10
    simulator.reset()
    
    for t in range(1,length):
        # Check for collisions between human and agent positions at each step
        agent_next_state = path[t]
        human_state = [human.state for human in simulator.agents]
        simulator._simulate_step()
        for i,human in enumerate(simulator.agents):
            if (human.state == agent_next_state):
                collision_count += 1
                reward -= 2
                collision_step.append(t)
            if t <= length-1:
                if (human.state == agent_state and human_state[i] == agent_next_state):
                    collision_count += 1
                    reward -= 2
                    collision_step.append(t)
        agent_state = agent_next_state
    if collision_count:
        conflict = True
        
    return collision_count, collision_step, collision_position, human_path, conflict, reward      

def save_plot_data_as_txt(x_data,y_data,filename):
    with open(filename, 'w') as f:
        f.write("step\tconflict_number\n")
        for x,y in zip(x_data,y_data):
            f.write(f"{x}\t{y}\n")

def count_txt_files(directory_path):
    """
    Count txt files in specified directory
    Parameters directory_path: Target directory path (string)
    Returns: txt file count
    """
    try:
        # Create Path object and resolve path
        path = Path(directory_path).expanduser().resolve()
        
        # Validate path validity
        if not path.exists():
            print(f"Error: Path '{path}' does not exist")
            return 0
        if not path.is_dir():
            print(f"Error: '{path}' is not a directory")
            return 0

        # Count txt files
        txt_count = 0
        for file in path.iterdir():
            if file.is_file() and file.suffix.lower() == '.txt':
                txt_count += 1

        return txt_count

    except Exception as e:
        print(f"Error occurred: {str(e)}")
        return 0

# Add a new function to get the next experiment number
def get_next_experiment_number(base_path, method_name):
    """
    Get the next experiment number for consistent naming
    """
    txt_count = count_txt_files(f'{base_path}/{method_name}/{method_name}_txt')
    return txt_count + 1

def evaluation_mprl(args):
    mul_path = []
    i,agent_start,agent_goal,obstacles,size,num_humans,human_simulations,budget,alpha,gamma,epsilon,n_episode,human_start,human_goal = args
    seed = 42 + i
    random.seed(seed)
    np.random.seed(seed)
    env = Env(agent_start, agent_goal, obstacles, size)
    agent = MPRLQLearningAgent(env,actions=list(range(env.n_actions)),n_episodes=n_episode)
    simulator = MultiHumanSimulator(env, human_start, human_goal, n_humans=num_humans,steps_per_sim=budget)
    start_time = time.time()
    Q, rewards_simulation = agent.q_learning(alpha,gamma,epsilon,agent_start,agent_goal)
    multi_generator = MultiPathGenerator(env, Q, agent_start, agent_goal, N=1000, T=budget)
    
    mul_path_tuple = multi_generator.generate_paths()
    mul_path = list(map(list, mul_path_tuple))
    slect_path = SIM(env,mul_path, beta=0.2)

    # Risk calculation and path selection
    all_paths = simulator.simulate(num_sims=human_simulations)
    risk_calc = RiskCalculator(all_paths, total_steps=budget, num_sims=human_simulations, show=False)
    risk_map = risk_calc.calculate_risk(env)
    safe_path = safer_path(slect_path, risk_map)
    end_time = time.time()
    Time = end_time - start_time
        
    # MPRL evaluation
    collision_count, collision_step, collision_postion, human_path, conflict, reward_mprl= Evaluation_collision_with_human(safe_path,simulator,agent_goal)
    mprl_success = 1 if (not conflict) and (safe_path[-1] == agent_goal) else 0
    if i % 100 == 0:
        env.create_grid_map('result/mprl/Map_{}/human_{}/mprl/mprl_safe/mprl-path_al_{}_ga_{}_eps_{}_epis_{}_iter{}.pdf'.format(size[0],num_humans,alpha,gamma,epsilon,n_episode,i), path=safe_path, rows=size[0],cols=size[1])
    if i % 100 == 0:
        plt.figure(figsize=(10, 6))
        plt.plot(range(len(rewards_simulation)), rewards_simulation, '--', linewidth=2)
        plt.title('trian_alpha={}, gamma={}, epsilon={}, episode={}'.format(alpha,gamma,epsilon,n_episode))
        plt.xlabel('episode')
        plt.ylabel('Reward')
        plt.savefig('result/mprl/Map_{}/human_{}/mprl/mprl_train/train-reward_al_{}_ga_{}_eps_{}_epi_{}_iter_{}.pdf'.format(size[0],num_humans,alpha,gamma,epsilon,n_episode,i),dpi=300,bbox_inches='tight')
        plt.close()
    del env
    return {
        'mprl': (collision_count, mprl_success, reward_mprl, collision_step, Time)
    }

def evaluation_mdp(args):
    i,agent_start,agent_goal,obstacles,size,num_humans,human_simulations,budget,alpha,gamma,epsilon,n_episode,human_start,human_goal = args
    seed = 42 + i
    random.seed(seed)
    np.random.seed(seed)
    env = Env(agent_start, agent_goal, obstacles, size)
    agent = MDPQLearningAgent(env,actions=list(range(env.n_actions)),n_episodes=n_episode)
    simulator = MultiHumanSimulator(env, human_start, human_goal, n_humans=num_humans)
    start_time = time.time()
    Q_human, reward_with_human = agent.q_learning_with_human(alpha,gamma,epsilon,agent_start,agent_goal,simulator)
    classical_path = path_generator_with_human(env, Q_human,agent_start,agent_goal,budget)
    end_time = time.time()
    Time = end_time - start_time
    collision_count_human, collision_step_human, collision_postion_human, human_path, conflict_human, reward_mdp = Evaluation_collision_with_human(classical_path, simulator,agent_goal)
    mdp_success = 1 if (not conflict_human) and (classical_path[-1] == agent_goal) else 0
    if i % 100 == 0:
        env.create_grid_map('result/mprl/Map_{}/human_{}/mdp/mdp_path/mdp-path_al_{}_ga_{}_eps_{}_epis_{}_iter_{}.pdf'.format(size[0],num_humans,alpha,gamma,epsilon,n_episode,i), path=classical_path, rows=size[0],cols=size[1])
    if i % 100 == 0:
        plt.figure(figsize=(10, 6))
        plt.plot(range(len(reward_with_human)), reward_with_human, '--', linewidth=2)
        plt.title('trian_alpha={}, gamma={}, epsilon={}, episode={}'.format(alpha,gamma,epsilon,n_episode))
        plt.xlabel('episode')
        plt.ylabel('Reward')
        plt.savefig('result/mprl/Map_{}/human_{}/mdp/mdp_train/train_reward_al_{}_ga_{}_eps_{}_epis_{}_iter_{}.pdf'.format(size[0],num_humans,alpha,gamma,epsilon,n_episode,i),dpi=300,bbox_inches='tight')
        plt.close()
    del env
    return {
       'mdp': (collision_count_human, mdp_success, reward_mdp, collision_step_human, Time)
    }

def evaluation_a_star(args):
    i,agent_start,agent_goal,obstacles,size,num_humans,human_simulations,budget,alpha,gamma,epsilon,n_episode,human_start,human_goal = args
    seed = 42 + i
    random.seed(seed)
    np.random.seed(seed)
    env = Env(agent_start, agent_goal, obstacles, size)
    simulator = MultiHumanSimulator(env, human_start, human_goal, n_humans=num_humans)
    start_time = time.time()
    a_star_agent = AStarAgent(env)
    end_time = time.time()
    Time = end_time - start_time
    path = a_star_agent.a_star_search(agent_start,agent_goal)
    collision_count_a_star, collision_step_a_star, collision_postion_a_star, a_star_human_path, conflict, reward_a_star = Evaluation_collision_with_human(path, simulator,agent_goal)
    a_star_success = 1 if (not conflict) and (path[-1] == agent_goal) else 0
    if i % 100 == 0:
        env.create_grid_map('result/mprl/Map_{}/human_{}/a_star/a_star_path/a_star-path_al_{}_ga_{}_eps_{}_epis_{}_iter={}.pdf'.format(size[0],num_humans,alpha,gamma,epsilon,n_episode,i), path=path, rows=size[0],cols=size[1])
    del env
    return {
        'a_star': (collision_count_a_star, a_star_success, reward_a_star, collision_step_a_star, Time)
    }

# multi-processing(8 kernel)
def main(name,args):
    col_number = []
    success_list = []
    reward_list = []
    Time_list = []
    middle_dict = {step:0 for step in range(1,budget+1)}
    if name == 'a_star':
        with multiprocessing.Pool(8) as pool:
            results = list(tqdm(pool.imap_unordered(evaluation_a_star,args),total=simulation_times))
    elif name == 'mprl':
        with multiprocessing.Pool(8) as pool:
            results = list(tqdm(pool.imap_unordered(evaluation_mprl,args),total=simulation_times))
    elif name == 'mdp' :
        with multiprocessing.Pool(8) as pool:
            results = list(tqdm(pool.imap_unordered(evaluation_mdp,args),total=simulation_times))
    else:
        print("Error: Invalid method name", name)
    
    for result in results:
        col, success, reward, col_steps, Time = result[name]
        col_number.append(col)
        success_list.append(success)
        reward_list.append(reward)
        Time_list.append(Time)
        if col_steps:
            for step in col_steps:
                middle_dict[step] += 1
    
        # Use consistent experiment numbering
        experiment_number = get_next_experiment_number(
            f'result/mprl/Map_{size[0]}/human_{num_humans}', name)
        
        filename = 'result/mprl/Map_{}/human_{}/{}/{}_result/data_{}.txt'.format(
            size[0], num_humans, name, name, experiment_number)
        
        # Ensure directories exist
        Path(filename).parent.mkdir(parents=True, exist_ok=True)
        
        with open(filename, 'w', encoding='utf-8') as f:
            # Write conflict rate, success rate and reward
            f.write("{}成功率:{}\n".format(name,success_list))
            f.write("{}成功率均值:{}\n".format(name,np.mean(success_list)))
            f.write("{}成功率标准差:{}\n".format(name,np.std(success_list)))
        
            f.write("{}冲突率:{}\n".format(name,col_number))
            f.write("{}冲突率均值:{}\n".format(name,np.mean(col_number)))
            f.write("{}冲突率标准差:{}\n".format(name,np.std(col_number)))  
            
            f.write("{}回报:{}\n".format(name,reward_list))
            f.write("{}回报均值:{}\n".format(name,np.mean(reward_list)))
            f.write("{}回报标准差:{}\n".format(name,np.std(reward_list)))

            f.write("{}时间:{}\n".format(name,Time_list))
            f.write("{}时间均值:{}\n".format(name,np.mean(Time_list)))
            f.write("{}时间标准差:{}\n".format(name,np.std(Time_list)))
        
        x_values = list(middle_dict.keys())
        y_values = list(middle_dict.values())
        
        # Ensure directories exist for conflict data
        conflict_dir = 'result/mprl/Map_{}/human_{}/{}/{}_txt'.format(
            size[0], num_humans, name, name)
        Path(conflict_dir).mkdir(parents=True, exist_ok=True)
        
        save_plot_data_as_txt(x_values, y_values, 
                            '{}/conflict_{}_{}.txt'.format(conflict_dir, name, experiment_number))
        
        # Ensure directories exist for pictures
        picture_dir = 'result/mprl/Map_{}/human_{}/{}/{}_conflict'.format(
            size[0], num_humans, name, name)
        Path(picture_dir).mkdir(parents=True, exist_ok=True)
        
        plt.rcParams['figure.figsize'] = (10, 6)
        plt.plot(x_values, y_values, color='blue', marker='o', label=name)
        plt.title('conflict')
        plt.xticks(range(0,budget+1,1))
        plt.xlabel('step')
        plt.ylabel('conflict numbers')
        plt.legend()
        plt.savefig('{}/conflict_{}_{}.pdf'.format(picture_dir, name, experiment_number),
                    dpi=300,bbox_inches='tight')
        plt.close()  # 关闭图形，不显示

# --------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--alpha', type=float, default=0.7, help='learning rate')
    parser.add_argument('--gamma', type=float, default=0.9, help='discount factor')
    parser.add_argument('--epsilon', type=float, default=0.7, help='exploration rate')
    parser.add_argument('--episode', type=int, default=4000, help='number of episodes')
    parser.add_argument('--simulation', type=int, default=100, help='number of simulations for evaluation')
    parser.add_argument('--human_simulations', type=int, default=2000, help='the number of human simulations')
    parser.add_argument('--budget', type=int, default=20, help='number of simulations for evaluation')
    parser.add_argument('--num_humans', type=int, default=1, help='the number of human')
    parser.add_argument('--method', type=str, default='a_star', help='the method,like mprl,a_star,mdp')
    parser.add_argument('--param', type=str, default='yaml/10x10.yaml', help='the information of map')
    
    args = parser.parse_args()
    alpha = args.alpha
    gamma = args.gamma
    epsilon = args.epsilon
    n_episode = args.episode
    simulation_times = args.simulation
    human_simulations = args.human_simulations
    budget = args.budget
    num_humans = args.num_humans
    method = args.method
    
    
    # Set global random seeds for reproducibility
    random.seed(42)
    np.random.seed(42)
    
    # the YAML file(./yaml/*.yaml) contains the information of map, agent and human.
    with open(args.param, 'r') as param_file:
        try:
            param = yaml.load(param_file, Loader=yaml.FullLoader)
        except yaml.YAMLError as exc:
            print(exc)
    agent_goal = tuple(param['agents']['goal'])
    agent_start = tuple(param['agents']['start'])
    size = tuple(param['map']['dimensions'])
    obstacles =set(param['map']['obstacles'])

    if num_humans > len(param['humans']):
        print('The number of humans in the YAML file is less than the number of humans in the parameter')
        exit()

    human_start = []
    human_goal = []
    for i in range(1,num_humans+1):
        human_start.append(tuple(param['humans']['human{}'.format(i)]['start']))
        human_goal.append(tuple(param['humans']['human{}'.format(i)]['goal']))
     
    print(size)
    print(agent_start)
    print(agent_goal)
    print(human_goal)
    print(human_start)
    
    #parameter
    args = [(i,agent_start,agent_goal,obstacles,size,num_humans,human_simulations,budget,alpha,gamma,
                        epsilon,n_episode,human_start,human_goal) for i in range(1,simulation_times+1)]
    main(method,args)
    
    #the data in the result folder
    print('The algorithm is done! Thanks for your patience!')
    