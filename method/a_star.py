import heapq
import random
import numpy as np
from environment import Env
from collections import defaultdict

class AStarAgent:
    def __init__(self, env):
        self.env = env

    def heuristic(self, a, b):
        """Manhattan distance heuristic function"""
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def a_star_search(self, start, goal):
        """A* search algorithm"""
        open_set = []
        # Add random number to break ties
        heapq.heappush(open_set, (self.heuristic(start, goal), random.random(), start))
        came_from = {}
        g_score = {pos: float('inf') for pos in self.env.able_state}
        g_score[start] = 0
        f_score = {pos: float('inf') for pos in self.env.able_state}
        f_score[start] = self.heuristic(start, goal)

        while open_set:
            # Pop and ignore random number used for sorting
            current_f, _, current = heapq.heappop(open_set)

            if current == goal:
                # Path reconstruction
                path = []
                while current in came_from:
                    path.append(current)
                    current = came_from[current]
                path.append(start)
                path.reverse()
                return path

            # Randomize action order
            for action in range(self.env.n_actions):
                next_state, _ = self.env.step(current, action, 'path')
                if next_state not in self.env.able_state:
                    continue
                tentative_g_score = g_score[current] + 1

                if tentative_g_score < g_score[next_state]:
                    came_from[next_state] = current
                    g_score[next_state] = tentative_g_score
                    new_f = tentative_g_score + self.heuristic(next_state, goal)
                    f_score[next_state] = new_f
                    # Add random number to break ties
                    heapq.heappush(open_set, (new_f, random.random(), next_state))
        return None