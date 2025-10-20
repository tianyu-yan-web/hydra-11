#!/usr/bin/env python3
"""
Test script for MPSA Defense System
Tests the implementation with a simple federated learning scenario
"""

import sys
import os
sys.path.append('src')

import torch
import numpy as np
import logging
from mpsa_defense import MPSADefense
import models
import argparse

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def create_mock_args():
    """Create mock arguments for testing"""
    args = argparse.Namespace()
    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.data = "cifar10"
    args.num_agents = 10
    args.num_corrupt = 3
    args.sparsity = 0.3
    return args

def create_test_model():
    """Create a simple test model"""
    args = create_mock_args()
    model = models.get_model(args.data, args)
    return model

def generate_mock_updates(model, n_clients=10, n_malicious=3):
    """Generate mock client updates for testing"""
    # Get model parameter count
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    updates_dict = {}
    
    # Generate benign updates (small, similar)
    for i in range(n_malicious, n_clients):
        update = torch.randn(n_params) * 0.01  # Small benign updates
        updates_dict[i] = update
    
    # Generate malicious updates (different patterns)
    for i in range(n_malicious):
        if i == 0:
            # Large magnitude attack
            update = torch.randn(n_params) * 0.1
        elif i == 1:
            # Sparse attack
            update = torch.zeros(n_params)
            sparse_indices = torch.randperm(n_params)[:int(0.1 * n_params)]
            update[sparse_indices] = torch.randn(len(sparse_indices)) * 0.05
        else:
            # Coordinated attack
            update = torch.randn(n_params) * 0.02
            update[:1000] *= 2  # Amplify first 1000 parameters
        
        updates_dict[i] = update
    
    return updates_dict

def test_mpsa_defense():
    """Test the MPSA defense system"""
    print("=" * 60)
    print("Testing MPSA Defense System")
    print("=" * 60)
    
    # Create test environment
    args = create_mock_args()
    model = create_test_model()
    
    # Create agent data sizes
    agent_data_sizes = {i: 100 + np.random.randint(0, 50) for i in range(args.num_agents)}
    
    # Get model parameter count
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model has {n_params} parameters")
    
    # Initialize MPSA defense
    mpsa_defense = MPSADefense(args, n_params, agent_data_sizes)
    
    # Test multiple rounds
    for round_num in range(3):
        print(f"\n--- Round {round_num + 1} ---")
        
        # Generate mock updates
        agent_updates_dict = generate_mock_updates(model, args.num_agents, args.num_corrupt)
        
        print(f"Generated updates for {len(agent_updates_dict)} clients")
        print(f"Malicious clients: {list(range(args.num_corrupt))}")
        
        # Test aggregation
        try:
            aggregated_update = mpsa_defense.aggregate_updates(model, agent_updates_dict)
            print(f"Aggregation successful! Update norm: {torch.norm(aggregated_update):.6f}")
            
            # Display trust scores
            print("Trust scores:", {k: f"{v:.3f}" for k, v in mpsa_defense.historical_trust.items()})
            
        except Exception as e:
            print(f"Error during aggregation: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    print("\n" + "=" * 60)
    print("MPSA Defense Test Completed Successfully!")
    print("=" * 60)
    return True

def test_layer_processing():
    """Test layer-wise processing functionality"""
    print("\n--- Testing Layer-wise Processing ---")
    
    args = create_mock_args()
    model = create_test_model()
    agent_data_sizes = {i: 100 for i in range(5)}
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    mpsa_defense = MPSADefense(args, n_params, agent_data_sizes)
    
    # Generate simple updates
    agent_updates_dict = {
        0: torch.randn(n_params) * 0.01,
        1: torch.randn(n_params) * 0.02,
        2: torch.randn(n_params) * 0.01,
    }
    
    # Test layer splitting
    layered_updates = mpsa_defense._split_updates_by_layers(agent_updates_dict, model)
    
    print(f"Split updates into layers:")
    for client_id, layers in layered_updates.items():
        print(f"  Client {client_id}: {len(layers)} layers")
        for layer_name, layer_update in layers.items():
            print(f"    {layer_name}: {layer_update.shape}")
    
    return True

if __name__ == "__main__":
    print("Starting MPSA Defense Tests...")
    
    # Test layer processing
    test_layer_processing()
    
    # Test full defense system
    success = test_mpsa_defense()
    
    if success:
        print("\n✅ All tests passed!")
    else:
        print("\n❌ Some tests failed!")
        sys.exit(1)