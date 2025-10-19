#!/usr/bin/env python3
#encoding:UTF-8
"""
Result analysis tool for path planning experiments
"""
import argparse
import numpy as np
import yaml
from pathlib import Path
import re
import json
import matplotlib
matplotlib.use('Agg')  # 设置为非交互式后端，不显示图形界面
import matplotlib.pyplot as plt

def parse_result_file(file_path):
    """Parse a result file and extract metrics"""
    metrics = {}
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
            
        # Extract metrics using regex
        patterns = {
            'success_rate_mean': r'(.+?)成功率均值:([0-9.\[\],\s-]+)',
            'success_rate_std': r'(.+?)成功率标准差:([0-9.\[\],\s-]+)',
            'conflict_rate_mean': r'(.+?)冲突率均值:([0-9.\[\],\s-]+)',
            'conflict_rate_std': r'(.+?)冲突率标准差:([0-9.\[\],\s-]+)',
            'reward_mean': r'(.+?)回报均值:([0-9.\[\],\s-]+)',
            'reward_std': r'(.+?)回报标准差:([0-9.\[\],\s-]+)',
            'time_mean': r'(.+?)时间均值:([0-9.\[\],\s-]+)',
            'time_std': r'(.+?)时间标准差:([0-9.\[\],\s-]+)'
        }
        
        for metric_name, pattern in patterns.items():
            match = re.search(pattern, content)
            if match:
                method = match.group(1)
                values_str = match.group(2).strip('[]')
                if values_str:
                    # Handle array values
                    try:
                        if ',' in values_str:
                            values = [float(x.strip()) for x in values_str.split(',') if x.strip()]
                        else:
                            values = [float(values_str)]
                        metrics[metric_name] = values[0] if len(values) == 1 else values
                    except ValueError:
                        metrics[metric_name] = values_str
                else:
                    metrics[metric_name] = 0.0
        
        return metrics
    except Exception as e:
        print(f"Error parsing {file_path}: {e}")
        return None

def analyze_method_results(base_path, method_name, map_name, human_count):
    """Analyze results for a specific method on a specific map"""
    result_dir = Path(base_path) / f"Map_{map_name}" / f"human_{human_count}" / method_name / f"{method_name}_result"
    
    if not result_dir.exists():
        print(f"Result directory not found: {result_dir}")
        return None
    
    all_metrics = []
    file_count = 0
    
    # Parse all result files
    for result_file in result_dir.glob("data_*"):
        metrics = parse_result_file(result_file)
        if metrics:
            metrics['experiment_file'] = result_file.name
            all_metrics.append(metrics)
            file_count += 1
    
    if not all_metrics:
        return None
    
    # Calculate summary statistics
    summary = {
        'method': method_name,
        'map': map_name,
        'human_count': human_count,
        'experiment_count': file_count,
        'metrics': {}
    }
    
    # Aggregate metrics across experiments
    metric_keys = ['success_rate_mean', 'success_rate_std', 'conflict_rate_mean', 
                   'conflict_rate_std', 'reward_mean', 'reward_std', 'time_mean', 'time_std']
    
    for key in metric_keys:
        values = [m[key] for m in all_metrics if key in m and isinstance(m[key], (int, float))]
        if values:
            summary['metrics'][key] = {
                'mean': np.mean(values),
                'std': np.std(values),
                'min': np.min(values),
                'max': np.max(values),
                'count': len(values)
            }
    
    return summary

def compare_methods(config_path, base_result_path="result/mprl"):
    """Compare different methods across maps"""
    # Load experiment configuration
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    exp_config = config['experiment']
    comparison_results = []
    
    # Analyze results for each map and method combination
    for map_config in exp_config['maps']:
        map_name = map_config['name'].split('x')[0]  # Extract dimension
        print(f"\n--- Analyzing results for map: {map_config['name']} ---")
        
        for method in map_config['methods']:
            print(f"  Analyzing method: {method}")
            result = analyze_method_results(
                base_result_path, 
                method, 
                map_name, 
                exp_config['global']['num_humans']
            )
            
            if result:
                comparison_results.append(result)
                print(f"    Found {result['experiment_count']} experiments")
                if 'success_rate_mean' in result['metrics']:
                    sr = result['metrics']['success_rate_mean']
                    print(f"    Average success rate: {sr['mean']:.4f} ± {sr['std']:.4f}")
    
    return comparison_results

def save_comparison_report(results, output_file):
    """Save comparison results to a JSON file"""
    # Convert numpy types to native Python types for JSON serialization
    def convert_types(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {key: convert_types(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [convert_types(item) for item in obj]
        return obj
    
    serializable_results = convert_types(results)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(serializable_results, f, indent=2, ensure_ascii=False)
    
    print(f"Comparison report saved to: {output_file}")

def main():
    parser = argparse.ArgumentParser(description="Analyze path planning experiment results")
    parser.add_argument('--config', type=str, default='yaml/experiment_config.yaml', 
                       help='Path to experiment configuration file')
    parser.add_argument('--results', type=str, default='result/mprl', 
                       help='Base path for result files')
    parser.add_argument('--output', type=str, default='result_comparison.json', 
                       help='Output file for comparison report')
    
    args = parser.parse_args()
    
    print("Analyzing experiment results...")
    results = compare_methods(args.config, args.results)
    
    if results:
        save_comparison_report(results, args.output)
        print(f"\nAnalysis complete. Found results for {len(results)} method-map combinations.")
    else:
        print("No results found for analysis.")

if __name__ == "__main__":
    main()