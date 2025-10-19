import copy
from itertools import count
import random
from typing import List, Dict, Set, Tuple, Optional
from environment import Env

class MultiPathGenerator:
    def __init__(self,env, Q: Dict[Tuple, Dict[Tuple, float]], s0: Tuple, sg: Tuple, N = 1000, T=20):
        """
        Initialize multi-path generator
        """
        self.env = env
        self.Q = Q
        self.s0 = s0
        self.sg = sg
        self.N = N
        self.T = T
        self.X_bar = []
        self.A_actions = []
        self.X_opt = []
        self.X_s = []
        self.P_list = {}
        self.B_list = {}
        
    def greedy_policy(self, current_state: Tuple, Action=None, Actions=None, Previous_path=None, visited: Optional[Set[Tuple]] = None) -> List[Tuple]:
        """
        Generate path using greedy policy
        """
        if visited is None:
            visited = set()
        
        if Previous_path:
            path_sequence = Previous_path
            cutoff_index = path_sequence.index(current_state)
            path = list(path_sequence[:cutoff_index])   
            actions = list(Actions[:cutoff_index])
            limit_t = cutoff_index
        else:
            path = []
            actions = []
            limit_t = -1
        path.append(current_state)
        visited = set(path)
        t = len(path)-1
       
        while current_state != self.sg and t <= self.T and self.manhattan_distance(current_state,self.sg) <= self.T-t:
            if current_state in self.B_list.keys():
                a = Action
                if not self.B_list[current_state]:
                    if a not in self.B_list[current_state]:
                        print('actions:',current_state, a, self.B_list)
                    self.B_list[current_state].remove(a)
                    if not self.B_list[current_state]:
                        del self.B_list[current_state]
            else:
                a = max(self.Q[current_state].keys(), key=lambda a: self.Q[current_state][a])
            actions.append(a)
            next_state = self._apply_action(current_state, a)
            
            if next_state in visited:
                break
        
            current_state = next_state
            path.append(current_state)
            visited.add(current_state)
            
            t += 1

        return tuple(path), tuple(actions), limit_t

    def sub_greedy_policy(self, current_state: Tuple, Action=None, Actions=None, Previous_path=None, visited: Optional[Set[Tuple]] = None) -> List[Tuple]:
        """
        Generate path using greedy policy
        """
        if visited is None:
            visited = set()
        
        if Previous_path:
            path_sequence = Previous_path
            if current_state not in path_sequence:
                print(path_sequence)
                print(current_state)
                print(self.B_list)
            cutoff_index = path_sequence.index(current_state)
            path = list(path_sequence[:cutoff_index])   
            actions = list(Actions[:cutoff_index])
            limit_t = cutoff_index
        else:
            path = []
            actions = []
            limit_t = -1
        path.append(current_state)
        visited = set(path)
        t = len(path)-1
       
        while current_state != self.sg and t <= self.T and self.manhattan_distance(current_state,self.sg) <=+self.T-t:
            if current_state in self.P_list.keys():
                a = Action
                if not self.P_list[current_state]:
                    if a not in self.P_list[current_state]:
                        print('actions:',current_state, a, self.P_list)
                    self.P_list[current_state].remove(a)
                    if not self.P_list[current_state]:
                        del self.P_list[current_state]
            else:
                all_a = list(self.Q[current_state].keys())
                best_action = [a for a in all_a if abs(self.Q[current_state][a] - max(self.Q[current_state].values())) < 1e-3]
                a_reverse = self.limit_action(actions[-1])
                if a_reverse in best_action:
                    best_action.remove(a_reverse)
                if best_action:
                    a = random.choice(best_action)
                else:
                    a = random.choice(list(set(all_a) - set(best_action)))
            actions.append(a)
            next_state = self._apply_action(current_state, a)
            
            if next_state in visited:
                break
        
            current_state = next_state
            path.append(current_state)
            visited.add(current_state)
            
            t += 1

        return tuple(path), tuple(actions), limit_t
    
    def _apply_action(self, state: Tuple, action: Tuple) -> Tuple:
        """
        Apply action to state to get new state
        """
        next_state, _ = self.env.step(state, action)
        return next_state
    
    def find_potential_anchors(self, Path: Tuple[Tuple]) -> List[Tuple]:
        """
        Find potential anchors in path
        """
        anchors = []
        for state in Path[:-1]:
            if state == self.s0 and len(self.Q[state]) >= 2:
                anchors.append(state)
            else:    
                if state in self.Q and len(self.Q[state]) >= 3:
                    anchors.append(state)
        return anchors
    
    def update_lists(self, Path: Tuple[Tuple], Actions: List[int], limit_t: int):
        """
        Update P_list and B_list
        """
        anchors = self.find_potential_anchors(Path)
        actions = list(Actions)
        self.B_list.clear()

        for anchor in anchors:
            i = Path.index(anchor)
            if i <= limit_t:
                continue
            max_value = max(self.Q[anchor].values())
            all_a = list(self.Q[anchor].keys())
            all_a.remove(actions[i])
            if i > 0:
                all_a.remove(self.limit_action(actions[i-1]))
                a_list = [a for a in all_a if abs(max_value - self.Q[anchor][a]) < 1e-3]
                random.shuffle(a_list)
                if a_list:
                    self.B_list.update({anchor:a_list})
            else:
                if all_a:
                    self.B_list.update({anchor:all_a})
            
    def update_lists_suboptimal(self, Path: List[Tuple], Actions: List[int], limit_t: int):
        """
        Update lists for suboptimal paths
        """
        anchors = self.find_potential_anchors(Path)
        actions = list(Actions)
        self.P_list.clear()

        for anchor in anchors:
            i = Path.index(anchor)
            if i <= limit_t:
                continue
            max_value = max(self.Q[anchor].values())
            all_a = list(self.Q[anchor].keys())
            all_a.remove(actions[i])
            if i > 0:
                all_a.remove(self.limit_action(actions[i-1]))
                a_list = [a for a in all_a if abs(max_value - self.Q[anchor][a]) > 1e-3]
                a_list.sort(key=lambda x: self.Q[anchor][x], reverse=True)
                if a_list:
                    self.P_list.update({anchor:a_list})
            else:
                a_list = [a for a in all_a if abs(max_value - self.Q[anchor][a]) > 1e-3]
                if a_list:
                    self.P_list.update({anchor:a_list})     
            
    def limit_action(self, previous_action=None):
        """
        Limit action sequence to avoid consecutive opposite actions
        """
        opposite_actions = {
            0 : 1,
            1 : 0,
            2 : 3,
            3 : 2
        }
        action = opposite_actions.get(previous_action)
        return action
  
    def generate_paths(self) -> List[List[Tuple]]:
        """
        Main function: generate multiple paths
        """
        base_path, actions, t = self.greedy_policy(self.s0)
        if not base_path:
            print('have no path')
            return []
        self.X_bar = {}
        self.X_bar.update({
            base_path:{
                'limit_t':t,
                'actions':actions}
                })
        
        next_path = {}
        next_path.update(self.X_bar)
        before_path = {}
        flag = 0
    
        while len(self.X_bar) < self.N:
            before_path = copy.deepcopy(next_path)
            next_path.clear()
            for _,(base,base_dict) in enumerate(before_path.items()):
                actions = base_dict['actions']
                limit_t = base_dict['limit_t']
                self.update_lists(base,actions,limit_t)
                if not self.B_list:
                    continue
                for anchor in self.B_list.keys():
                    for a in self.B_list[anchor]:
                        new_path, all_a, t = self.greedy_policy(anchor, a, Previous_path = base, Actions = actions)
                        if new_path and new_path[-1] == self.sg and len(new_path) <= self.T:
                            next_path.update({new_path:{'limit_t':t,'actions':all_a}})
                            if len(self.X_bar) < self.N:
                                self.X_bar.update({new_path:{'limit_t':t,'actions':all_a}})
                            else:
                                flag = 1
                                break
                    if flag:
                        break
                if flag:
                    break
            if not next_path:
                break

        first_next_path = {}
        second_next_path = copy.deepcopy(self.X_bar)

        while len(self.X_bar) < self.N:
            before_path = copy.deepcopy(second_next_path)
            first_next_path.clear()
            second_next_path.clear()
            for _,(base,base_dict) in enumerate(before_path.items()):
                actions = base_dict['actions']
                limit_t = base_dict['limit_t']
                self.update_lists_suboptimal(base, actions, limit_t)
                if not self.P_list:
                    continue
                for anchor in self.P_list.keys():
                    for a in self.P_list[anchor]:
                        first_new_path, all_a, t = self.sub_greedy_policy(anchor, a, Previous_path = base, Actions = actions)
                        if first_new_path and first_new_path[-1] == self.sg and len(first_new_path) <= self.T:
                            first_next_path.update({first_new_path:{'limit_t':t,'actions':all_a}})
                            if len(self.X_bar) < self.N:
                                self.X_bar.update({first_new_path:{'limit_t':t,'actions':all_a}})
                            else:
                                flag = 1
                                break
                    if flag:
                        break
                if flag:
                    break
            if not first_next_path:
                break
            for _, (base, base_dict) in enumerate(first_next_path.items()):
                actions = base_dict['actions']
                limit_t = base_dict['limit_t']
                self.update_lists(base, actions, limit_t)
                if not self.B_list:
                    continue
                for anchor in self.B_list.keys():
                    for a in self.B_list[anchor]:
                        second_new_path, all_a, t = self.greedy_policy(anchor, a, Previous_path = base, Actions = actions)
                        if second_new_path and second_new_path[-1] == self.sg and len(second_new_path) <= self.T:
                            second_next_path.update({second_new_path:{'limit_t':t,'actions':all_a}})
                            if len(self.X_bar) < self.N:
                                self.X_bar.update({second_new_path:{'limit_t':t,'actions':all_a}})
                            else:
                                flag = 1
                                break
                    if flag:
                        break
                if flag:
                    break
            if not second_next_path:
                break
            second_next_path.update(first_next_path)
                                
        return self.X_bar

    def manhattan_distance(self, state1: Tuple, state2: Tuple) -> int:
        """
        Calculate Manhattan distance
        """
        return abs(state1[0] - state2[0]) + abs(state1[1] - state2[1])

if __name__ == "__main__":
    try:
        Q = {
            (0, 0): { (0, 1): 1.0, (1, 0): 0.9 },
            (0, 1): { (0, 2): 1.0, (1, 1): 0.8 },
            (1, 0): { (1, 1): 0.7, (2, 0): 0.6 },
            (0, 2): { (0, 3): 1.0, (1, 2): 0.5 },
            (1, 1): { (1, 2): 0.6, (0, 1): 0.4 },
            (2, 0): { (2, 1): 0.5, (1, 0): 0.3 },
            (1, 2): { (1, 3): 0.7, (0, 2): 0.2 },
            (2, 1): { (2, 2): 0.4, (1, 1): 0.3 },
            (1, 3): {},
            (2, 2): { (2, 3): 0.3, (1, 2): 0.2 },
            (0, 3): {},
            (2, 3): {}
        }
        
        s0 = (0, 0)
        sg = (0, 3)
        N = 10
        T = 10
        env = Env(s0, sg)
        generator = MultiPathGenerator(env, Q, s0, sg, N, T)
        paths = generator.generate_paths()
        
        print(f"Generated {len(paths)} paths:")
        for i, path in enumerate(paths, 1):
            print(f"Path {i}: {path}")
    except Exception as e:
        print(f"An error occurred: {e}")