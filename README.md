# Path Planning with MPRL

This project implements the MPRL (Multiple Paths Reinforcement Learning) algorithm for robot navigation in the environments with human interactions.

## File Descriptions

### Main Files
- **main.py**: Main entry point for running experiments with different parameters
- **environment.py**: Environment definition and grid map creation
- **mluti_paths.py**: Multi-path generation for MPRL algorithm
- **create_grid_map.py**: Grid map generation utility

### Algorithm Implementations
- **method/mprl.py**:The Reinforcement Learning algorithm

### Configuration Files
- **yaml/experiment_config.yaml**: Global experiment configuration
- **yaml/*.yaml**: Map-specific configurations with agent/human start/goal positions and obstacles

## Key Functions

### Environment Functions
- `Env`: Main environment class for path planning
- `create_grid_map()`: Generate PDF visualization of grid map with paths
- `get_legal_neighbors_human()`: Get valid neighboring states for human agents

### Agent Functions
- `HumanAgent`: Human agent model with collision avoidance
- `MultiHumanSimulator`: Multi-agent simulator for human movement
- `RiskCalculator`: Calculate risk maps based on human movement patterns
- `safer_path()`: Select safest path from multiple candidates
- `Evaluation_collision_with_human()`: Evaluate collision count between agent and humans

### Algorithm Functions
- `QLearningAgent.q_learning()`: Q-learning implementation for MPRL
- `SIM()`: Path filtering algorithm for diverse path selection
- `MultiPathGenerator.generate_paths()`: Generate multiple paths for MPRL
- `AStarAgent.a_star_search()`: A* pathfinding implementation
- `QLearningAgent.q_learning_with_human()`: MDP Q-learning with human interaction

### Utility Functions
- `limit()`: Action sequence limitation to avoid oscillations
- `view_distance_with_cosine()`: Path similarity calculation
- `distance()`: Manhattan distance calculation
- `save_plot_data_as_txt()`: Save plot data to text files
- `count_txt_files()`: Count text files in directory
- `get_next_experiment_number()`: Get next experiment number for consistent naming

### Analysis Functions
- `load_and_plot_rewards()`: Load and plot training/testing rewards
- `load_and_plot_multiple_parameters_*()`: Compare performance across different parameter values

## Installation
```bash
pip install -r requirements.txt
```

## Usage
```bash
python main.py --method mprl --param yaml/10x10.yaml
```