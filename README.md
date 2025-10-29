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
- **yaml/*.yaml**: Map-specific configurations with agent/human start/goal positions and obstacles

## Key Functions

### Environment.py
- `Env`: Main environment class for path planning
- `create_grid_map()`: Generate PDF visualization of grid map with paths

### Main.py
- `HumanAgent`: Human agent model with collision avoidance
- `MultiHumanSimulator`: Multi-agent simulator for human movement
- `RiskCalculator`: Calculate risk maps based on human movement patterns
- `safer_path()`: Select safest path from multiple candidates
- `Evaluation_collision_with_human()`: Evaluate collision count between agent and humans

### Mprl.py
- `QLearningAgent.q_learning()`: Q-learning implementation for MPRL
- `SIM()`: Path filtering algorithm for diverse path selection
- `MultiPathGenerator.generate_paths()`: Generate multiple paths for MPRL

## Installation
```bash
pip install -r requirements.txt
```

## Usage
```bash
python main.py --method mprl --param yaml/10x10.yaml
```