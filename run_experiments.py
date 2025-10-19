#!/usr/bin/env python3
#encoding:UTF-8
"""
Experiment batch runner for path planning algorithms
"""
import argparse
import subprocess
import yaml
import time
from pathlib import Path
import matplotlib
matplotlib.use('Agg')  # 设置为非交互式后端，不显示图形界面

def load_experiment_config(config_path):
    """Load experiment configuration from YAML file"""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def run_single_experiment(method, param_file, output_dir, config):
    """Run a single experiment with given parameters"""
    cmd = [
        'python', 'main.py',
        '--method', method,
        '--param', param_file,
        '--alpha', str(config['alpha']),
        '--gamma', str(config['gamma']),
        '--epsilon', str(config['epsilon']),
        '--episode', str(config['episode']),
        '--simulation', str(config['simulation']),
        '--human_simulations', str(config['human_simulations']),
        '--budget', str(config['budget']),
        '--num_humans', str(config['num_humans'])
    ]
    
    print(f"Running experiment: {method} on {param_file}")
    print(f"Command: {' '.join(cmd)}")
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)  # 1 hour timeout
        if result.returncode == 0:
            print(f"Experiment {method} on {param_file} completed successfully")
            return True
        else:
            print(f"Experiment {method} on {param_file} failed with error:")
            print(result.stderr)
            return False
    except subprocess.TimeoutExpired:
        print(f"Experiment {method} on {param_file} timed out")
        return False
    except Exception as e:
        print(f"Experiment {method} on {param_file} failed with exception: {e}")
        return False

def run_batch_experiments(config_path):
    """Run batch experiments according to configuration"""
    config = load_experiment_config(config_path)
    exp_config = config['experiment']
    global_settings = exp_config['global']
    
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_base = f"results/experiment_batch_{timestamp}"
    Path(output_base).mkdir(parents=True, exist_ok=True)
    
    success_count = 0
    total_count = 0
    
    # Run experiments for each map
    for map_config in exp_config['maps']:
        print(f"\n--- Running experiments for map: {map_config['name']} ---")
        
        # Run experiments for each method
        for method in map_config['methods']:
            total_count += 1
            success = run_single_experiment(
                method, 
                map_config['param_file'], 
                output_base,
                global_settings
            )
            
            if success:
                success_count += 1
            
            # Add delay between experiments to avoid resource contention
            time.sleep(5)
    
    print(f"\n--- Batch Experiment Summary ---")
    print(f"Total experiments: {total_count}")
    print(f"Successful experiments: {success_count}")
    print(f"Failed experiments: {total_count - success_count}")
    print(f"Success rate: {success_count/total_count*100:.2f}%")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run batch experiments for path planning algorithms")
    parser.add_argument('--config', type=str, default='yaml/experiment_config.yaml', 
                       help='Path to experiment configuration file')
    
    args = parser.parse_args()
    run_batch_experiments(args.config)