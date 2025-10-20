#!/usr/bin/env python3
"""
Example usage of MPSA Defense System in Federated Learning

This script demonstrates how to use the MPSA (Multi-module, High-robustness 
Layered Defense System) in a federated learning scenario with backdoor attacks.

Usage:
    python3 example_mpsa_usage.py --aggr mpsa --data cifar10 --attack badnet --num_corrupt 4
"""

import sys
import os
sys.path.append('src')

import subprocess
import argparse

def run_federated_learning_with_mpsa():
    """
    Run federated learning with MPSA defense against backdoor attacks
    """
    
    print("=" * 80)
    print("MPSA Defense System - Federated Learning Example")
    print("=" * 80)
    print()
    
    # Example configurations for different scenarios
    scenarios = [
        {
            "name": "MPSA vs BadNet Attack",
            "args": [
                "--aggr", "mpsa",
                "--data", "cifar10", 
                "--attack", "badnet",
                "--num_corrupt", "4",
                "--poison_frac", "0.3",
                "--rounds", "20",
                "--num_agents", "20"
            ]
        },
        {
            "name": "Comparison: FedAvg vs BadNet Attack", 
            "args": [
                "--aggr", "avg",
                "--data", "cifar10",
                "--attack", "badnet", 
                "--num_corrupt", "4",
                "--poison_frac", "0.3",
                "--rounds", "20",
                "--num_agents", "20"
            ]
        }
    ]
    
    print("Available test scenarios:")
    for i, scenario in enumerate(scenarios, 1):
        print(f"{i}. {scenario['name']}")
    
    print("\nTo run a scenario manually, use:")
    print("cd src && python3 federated.py [arguments]")
    print("\nExample MPSA command:")
    print("cd src && python3 federated.py --aggr mpsa --data cifar10 --attack badnet --num_corrupt 4 --poison_frac 0.3")
    print()
    
    # Provide information about MPSA parameters
    print("MPSA Defense Features:")
    print("=" * 40)
    print("✓ Layer-wise Input Processing")
    print("  - Splits model updates into individual layers")
    print("  - Enables fine-grained analysis")
    print()
    print("✓ Multi-dimensional Feature Extraction:")
    print("  1. Norm Features: Detects magnitude-based attacks")
    print("  2. S²A Features: Detects sparse, precise modifications")  
    print("  3. AOF Features: Detects collaborative attacks")
    print()
    print("✓ Robust Anomaly Scoring:")
    print("  - Uses median and MAD for robust statistics")
    print("  - Combines multiple feature dimensions")
    print()
    print("✓ Historical Trust Decision (HTD):")
    print("  - Maintains client reputation over time")
    print("  - Uses exponential moving average")
    print("  - Applies Huber-type penalty function")
    print()
    print("✓ Weighted Aggregation:")
    print("  - Trust-based client weighting")
    print("  - Automatic malicious client filtering")
    print()
    
    print("Key Advantages:")
    print("=" * 40)
    print("• No assumptions about 'critical layers'")
    print("• Comprehensive multi-layer analysis")
    print("• Robust against various attack types:")
    print("  - Magnitude-based attacks (BadNet, PGD)")
    print("  - Sparse attacks (Neurotoxin)")
    print("  - Collaborative attacks")
    print("• Adaptive to Non-IID data distributions")
    print("• Historical memory for persistent defense")
    print()

if __name__ == "__main__":
    run_federated_learning_with_mpsa()