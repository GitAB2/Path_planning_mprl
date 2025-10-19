# Path Planning with Multi-Path Reinforcement Learning (MPRL)

This project implements path planning algorithms in dynamic environments with human agents, using Multi-Path Reinforcement Learning (MPRL) approach. The system evaluates different path planning methods including A*, MDP, and MPRL in grid-based environments with moving human agents.

## Features

- **Multiple Path Planning Algorithms**: Implementation of A*, MDP, and MPRL algorithms
- **Human Agent Simulation**: Dynamic human movement simulation with collision avoidance
- **Risk Assessment**: Comprehensive risk mapping based on human movement patterns
- **Multi-Map Support**: Configurable grid maps with obstacles (10x10, 20x20, 40x40)
- **Batch Experimentation**: Automated experiment running and result analysis
- **Visualization**: Path and risk map visualization in PDF format

## Project Structure

```
Path_planning_mprl/
├── yaml/                    # Map configuration files
├── result/                  # Experiment results
│   └── mprl/
│       ├── Map_10/         # Results for 10x10 maps
│       ├── Map_20/         # Results for 20x20 maps
│       └── Map_40/         # Results for 40x40 maps
├── method/                  # Path planning method implementations
│   ├── a_star.py           # A* algorithm implementation
│   ├── mdp.py              # MDP algorithm implementation
│   └── mprl.py             # MPRL algorithm implementation
├── main.py                 # Main execution script
├── environment.py          # Environment and agent definitions
├── mluti_paths.py          # Multi-path generation algorithms
├── create_grid_map.py      # Grid map PDF generation
├── run_experiments.py      # Batch experiment runner
└── analyze_results.py      # Result analysis tool
```

## Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd Path_planning_mprl
   ```

2. Install required dependencies:
   ```bash
   pip install numpy matplotlib seaborn reportlab tqdm pyyaml
   ```

## Usage

### Single Experiment

Run a single experiment with specific parameters:

```bash
python main.py --method mprl --param yaml/10x10.yaml --budget 20 --simulation 100
```

Parameters:
- `--method`: Path planning method (a_star, mdp, mprl)
- `--param`: Map configuration file
- `--budget`: Path length limit
- `--simulation`: Number of simulation runs

### Batch Experiments

Run multiple experiments automatically:

```bash
python run_experiments.py --config yaml/experiment_config.yaml
```

### Result Analysis

Analyze and compare experiment results:

```bash
python analyze_results.py --config yaml/experiment_config.yaml
```

## Configuration

### Map Configuration

Map configurations are defined in YAML files under the `yaml/` directory. Each file specifies:
- Map dimensions
- Obstacle positions
- Agent start and goal positions
- Human agent start and goal positions

### Experiment Configuration

Batch experiment parameters are defined in `yaml/experiment_config.yaml`:
- Global experiment settings
- Map-specific configurations
- Method-specific parameters

## Results

Results are saved in the `result/` directory with the following structure:
- Text files with detailed metrics (success rate, conflict rate, rewards, time)
- PDF visualizations of paths and conflict distributions
- Statistical analysis of experiment batches

## Contributing

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Create a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Path planning algorithms implementation
- Reinforcement learning framework
- Human agent behavior modeling