"""
多模块、高鲁棒性分层防御体系 (MPSA Defense)
Multi-module, High-robustness Layered Defense System

This module implements a comprehensive defense system against backdoor attacks
in federated learning, featuring:
1. Layer-wise input processing
2. Multi-dimensional feature extraction (Norm, S²A, AOF)
3. Robust anomaly scoring
4. Historical trust decision (HTD)
5. Weighted aggregation

Author: Based on the innovative defense method described in the user's specification
"""

import torch
import numpy as np
import logging
from typing import Dict, List, Tuple, Optional
from torch.nn.utils import parameters_to_vector
import copy
from sklearn.neighbors import NearestNeighbors
from scipy.stats import median_abs_deviation
import warnings

warnings.filterwarnings("ignore")


class MPSADefense:
    """
    Multi-module, High-robustness Layered Defense System
    """
    
    def __init__(self, args, n_params: int, agent_data_sizes: Dict[int, int]):
        self.args = args
        self.n_params = n_params
        self.agent_data_sizes = agent_data_sizes
        self.device = args.device
        
        # Historical trust scores for all clients
        self.historical_trust = {}
        self.alpha = 0.75  # Decay factor for historical trust
        self.tau = 2.0     # Huber function parameter
        
        # Layer structure cache
        self.layer_structure = None
        self.layer_names = None
        
        logging.info("MPSA Defense System initialized")
    
    def _extract_layer_structure(self, global_model) -> Tuple[List[str], List[int]]:
        """
        Extract layer structure from the global model
        Returns layer names and their parameter counts
        """
        if self.layer_structure is not None:
            return self.layer_names, self.layer_structure
            
        layer_names = []
        layer_sizes = []
        
        for name, param in global_model.named_parameters():
            if param.requires_grad:
                layer_names.append(name)
                layer_sizes.append(param.numel())
        
        self.layer_names = layer_names
        self.layer_structure = layer_sizes
        
        logging.info(f"Extracted {len(layer_names)} layers with sizes: {layer_sizes}")
        return layer_names, layer_sizes
    
    def _split_updates_by_layers(self, agent_updates_dict: Dict[int, torch.Tensor], 
                                global_model) -> Dict[int, Dict[str, torch.Tensor]]:
        """
        Step 1: Input and Layer-wise Processing
        Split flattened model updates into layer-wise blocks
        
        Args:
            agent_updates_dict: {client_id: flattened_update_vector}
            global_model: Global model for structure reference
            
        Returns:
            {client_id: {layer_name: layer_update_tensor}}
        """
        layer_names, layer_sizes = self._extract_layer_structure(global_model)
        
        layered_updates = {}
        
        for client_id, flat_update in agent_updates_dict.items():
            client_layers = {}
            start_idx = 0
            
            for layer_name, layer_size in zip(layer_names, layer_sizes):
                end_idx = start_idx + layer_size
                layer_update = flat_update[start_idx:end_idx]
                client_layers[layer_name] = layer_update
                start_idx = end_idx
            
            layered_updates[client_id] = client_layers
        
        logging.info(f"Split updates for {len(agent_updates_dict)} clients into {len(layer_names)} layers")
        return layered_updates
    
    def _compute_norm_features(self, layered_updates: Dict[int, Dict[str, torch.Tensor]]) -> Dict[str, Dict[int, float]]:
        """
        Sub-module 1: Norm Features - Basic Behavior Inspection
        Compute L2 norm for each client's update in each layer
        
        Returns:
            {layer_name: {client_id: norm_value}}
        """
        norm_features = {}
        
        for layer_name in self.layer_names:
            layer_norms = {}
            for client_id, client_layers in layered_updates.items():
                if layer_name in client_layers:
                    norm_value = torch.norm(client_layers[layer_name], p=2).item()
                    layer_norms[client_id] = norm_value
            norm_features[layer_name] = layer_norms
        
        logging.info("Computed norm features for all layers")
        return norm_features
    
    def _compute_s2a_features(self, layered_updates: Dict[int, Dict[str, torch.Tensor]]) -> Dict[str, Dict[int, float]]:
        """
        Sub-module 2: Sparse-Sign Joint Anomaly (S²A) - Covert Behavior Detection
        Detect clients with sparse, precise parameter modifications
        
        Returns:
            {layer_name: {client_id: s2a_score}}
        """
        s2a_features = {}
        
        for layer_name in self.layer_names:
            layer_s2a = {}
            
            # Collect all client updates for this layer
            layer_updates = []
            client_ids = []
            for client_id, client_layers in layered_updates.items():
                if layer_name in client_layers:
                    layer_updates.append(client_layers[layer_name])
                    client_ids.append(client_id)
            
            if len(layer_updates) == 0:
                s2a_features[layer_name] = {}
                continue
            
            # Stack updates for batch processing
            updates_tensor = torch.stack(layer_updates, dim=0)  # [n_clients, layer_size]
            
            # Compute average update
            avg_update = torch.mean(updates_tensor, dim=0)
            
            # Find top 20% parameters by absolute value (Group Focus Parameters)
            abs_avg = torch.abs(avg_update)
            k = max(1, int(0.2 * len(abs_avg)))
            _, focus_indices = torch.topk(abs_avg, k)
            
            # Compute majority sign vector for focus parameters
            focus_updates = updates_tensor[:, focus_indices]  # [n_clients, k]
            sign_updates = torch.sign(focus_updates)
            majority_signs = torch.sign(torch.sum(sign_updates, dim=0))
            
            # Compute sign consistency and sparsity for each client
            for i, client_id in enumerate(client_ids):
                client_update = updates_tensor[i]
                client_focus = client_update[focus_indices]
                client_signs = torch.sign(client_focus)
                
                # Sign consistency (sign-S²A)
                sign_consistency = torch.mean((client_signs == majority_signs).float()).item()
                
                # Sparsity ratio (L1/L2)
                l1_norm = torch.norm(client_update, p=1).item()
                l2_norm = torch.norm(client_update, p=2).item()
                sparsity = l1_norm / (l2_norm + 1e-8)
                
                # Joint penalty: sign+ = sign-S²A * sparsity
                s2a_score = sign_consistency * sparsity
                layer_s2a[client_id] = s2a_score
            
            s2a_features[layer_name] = layer_s2a
        
        logging.info("Computed S²A features for all layers")
        return s2a_features
    
    def _compute_aof_features(self, layered_updates: Dict[int, Dict[str, torch.Tensor]]) -> Dict[str, Dict[int, float]]:
        """
        Sub-module 3: Angle Outlier Factor (AOF) - Collaborative Attack Detection
        Detect clients that form tight clusters away from benign clients
        
        Returns:
            {layer_name: {client_id: aof_score}}
        """
        aof_features = {}
        
        for layer_name in self.layer_names:
            layer_aof = {}
            
            # Collect all client updates for this layer
            layer_updates = []
            client_ids = []
            for client_id, client_layers in layered_updates.items():
                if layer_name in client_layers:
                    layer_updates.append(client_layers[layer_name])
                    client_ids.append(client_id)
            
            if len(layer_updates) < 2:
                for client_id in client_ids:
                    layer_aof[client_id] = 0.0
                aof_features[layer_name] = layer_aof
                continue
            
            # Stack and normalize updates
            updates_tensor = torch.stack(layer_updates, dim=0)  # [n_clients, layer_size]
            
            # Compute robust center using iterative reweighted median (simplified version)
            robust_center = self._compute_robust_center(updates_tensor)
            
            # Compute AOF for each client using k-nearest neighbors
            k = max(1, min(len(client_ids) // 5, len(client_ids) - 1))
            
            for i, client_id in enumerate(client_ids):
                client_update = updates_tensor[i]
                
                # Find k nearest neighbors
                distances = []
                for j, other_update in enumerate(updates_tensor):
                    if i != j:
                        # Compute cosine distance
                        cos_sim = torch.cosine_similarity(client_update.unsqueeze(0), 
                                                        other_update.unsqueeze(0))
                        angle = torch.acos(torch.clamp(cos_sim, -1+1e-7, 1-1e-7))
                        distances.append((angle.item(), j))
                
                # Sort by distance and take k nearest
                distances.sort()
                k_nearest = distances[:k]
                
                # Compute average angle to k nearest neighbors
                avg_angle = sum([dist for dist, _ in k_nearest]) / len(k_nearest)
                layer_aof[client_id] = avg_angle
            
            aof_features[layer_name] = layer_aof
        
        logging.info("Computed AOF features for all layers")
        return aof_features
    
    def _compute_robust_center(self, updates_tensor: torch.Tensor, max_iterations: int = 3) -> torch.Tensor:
        """
        Compute robust center using iterative reweighted median
        """
        center = torch.median(updates_tensor, dim=0)[0]
        
        for _ in range(max_iterations):
            distances = torch.norm(updates_tensor - center.unsqueeze(0), dim=1)
            weights = 1.0 / (distances + 1e-8)
            weights = weights / torch.sum(weights)
            
            # Weighted median approximation
            center = torch.sum(updates_tensor * weights.unsqueeze(1), dim=0)
        
        return center
    
    def _compute_layer_anomaly_scores(self, norm_features: Dict[str, Dict[int, float]],
                                    s2a_features: Dict[str, Dict[int, float]],
                                    aof_features: Dict[str, Dict[int, float]]) -> Dict[int, Dict[str, float]]:
        """
        Step 3: Layer-wise Anomaly Score Calculation
        Convert multi-dimensional features to unified anomaly scores using robust Z-scores
        
        Returns:
            {client_id: {layer_name: anomaly_score}}
        """
        client_layer_scores = {}
        
        # Initialize client score dictionaries
        all_clients = set()
        for layer_features in [norm_features, s2a_features, aof_features]:
            for layer_name, client_dict in layer_features.items():
                all_clients.update(client_dict.keys())
        
        for client_id in all_clients:
            client_layer_scores[client_id] = {}
        
        # Process each layer
        for layer_name in self.layer_names:
            # Collect all feature values for this layer
            norm_values = list(norm_features.get(layer_name, {}).values())
            s2a_values = list(s2a_features.get(layer_name, {}).values())
            aof_values = list(aof_features.get(layer_name, {}).values())
            
            if not norm_values:
                continue
            
            # Compute robust statistics (median and MAD)
            norm_median = np.median(norm_values)
            norm_mad = median_abs_deviation(norm_values)
            
            s2a_median = np.median(s2a_values) if s2a_values else 0
            s2a_mad = median_abs_deviation(s2a_values) if s2a_values else 1
            
            aof_median = np.median(aof_values) if aof_values else 0
            aof_mad = median_abs_deviation(aof_values) if aof_values else 1
            
            # Compute robust Z-scores for each client
            for client_id in all_clients:
                if client_id not in norm_features.get(layer_name, {}):
                    continue
                
                # Get client's feature values
                norm_val = norm_features[layer_name].get(client_id, 0)
                s2a_val = s2a_features[layer_name].get(client_id, 0)
                aof_val = aof_features[layer_name].get(client_id, 0)
                
                # Compute robust Z-scores
                norm_z = abs(norm_val - norm_median) / (norm_mad + 1e-8)
                s2a_z = abs(s2a_val - s2a_median) / (s2a_mad + 1e-8)
                aof_z = abs(aof_val - aof_median) / (aof_mad + 1e-8)
                
                # Sum absolute Z-scores
                layer_anomaly_score = norm_z + s2a_z + aof_z
                client_layer_scores[client_id][layer_name] = layer_anomaly_score
        
        logging.info("Computed layer-wise anomaly scores")
        return client_layer_scores
    
    def _compute_htd_scores(self, client_layer_scores: Dict[int, Dict[str, float]]) -> Dict[int, float]:
        """
        Step 4: Historical Trust Decision (HTD) Module
        Compute final trust scores incorporating historical reputation
        
        Returns:
            {client_id: final_trust_score}
        """
        final_trust_scores = {}
        
        for client_id, layer_scores in client_layer_scores.items():
            # Compute total anomaly score across all layers
            total_anomaly = sum(layer_scores.values())
            
            # Compute single-round reputation using Huber-type function
            all_anomalies = [sum(scores.values()) for scores in client_layer_scores.values()]
            anomaly_median = np.median(all_anomalies)
            anomaly_mad = median_abs_deviation(all_anomalies)
            
            # Normalized anomaly score
            normalized_anomaly = (total_anomaly - anomaly_median) / (self.tau * anomaly_mad + 1e-8)
            
            # Huber-type truncation function
            huber_penalty = max(0, min(1, normalized_anomaly))
            single_round_reputation = max(0, 1 - huber_penalty) ** 2
            
            # Update historical trust with exponential moving average
            if client_id not in self.historical_trust:
                self.historical_trust[client_id] = 1.0  # Initialize with full trust
            
            # Combine with historical trust
            historical_score = self.historical_trust[client_id]
            final_trust = (1 - self.alpha) * single_round_reputation + self.alpha * historical_score
            
            # Update historical trust for next round
            self.historical_trust[client_id] = final_trust
            final_trust_scores[client_id] = final_trust
        
        logging.info(f"Computed HTD scores: {[f'{k}:{v:.3f}' for k, v in final_trust_scores.items()]}")
        return final_trust_scores
    
    def _weighted_aggregation(self, agent_updates_dict: Dict[int, torch.Tensor],
                            trust_scores: Dict[int, float]) -> torch.Tensor:
        """
        Step 5: Weighted Aggregation and Output
        Aggregate client updates using trust scores as weights
        
        Returns:
            Aggregated update tensor
        """
        if not agent_updates_dict or not trust_scores:
            return torch.zeros(self.n_params, device=self.device)
        
        # Normalize trust scores
        total_trust = sum(trust_scores.values())
        if total_trust == 0:
            return torch.zeros(self.n_params, device=self.device)
        
        # Weighted aggregation
        aggregated_update = torch.zeros(self.n_params, device=self.device)
        
        for client_id, update in agent_updates_dict.items():
            if client_id in trust_scores:
                weight = trust_scores[client_id] / total_trust
                aggregated_update += weight * update
        
        # Log aggregation statistics
        selected_clients = [k for k, v in trust_scores.items() if v > 0.1]
        malicious_selected = [k for k in selected_clients if k < self.args.num_corrupt]
        
        logging.info(f"Selected {len(selected_clients)} clients for aggregation")
        logging.info(f"Malicious clients selected: {len(malicious_selected)}/{len(selected_clients)} -> {malicious_selected}")
        
        return aggregated_update
    
    def aggregate_updates(self, global_model, agent_updates_dict: Dict[int, torch.Tensor]) -> torch.Tensor:
        """
        Main aggregation function implementing the full MPSA defense pipeline
        
        Args:
            global_model: Current global model
            agent_updates_dict: {client_id: flattened_update_vector}
            
        Returns:
            Aggregated update tensor
        """
        logging.info("=== Starting MPSA Defense Aggregation ===")
        
        if not agent_updates_dict:
            return torch.zeros(self.n_params, device=self.device)
        
        # Step 1: Input and Layer-wise Processing
        layered_updates = self._split_updates_by_layers(agent_updates_dict, global_model)
        
        # Step 2: Parallel Feature Extraction (Three Sub-modules)
        norm_features = self._compute_norm_features(layered_updates)
        s2a_features = self._compute_s2a_features(layered_updates)
        aof_features = self._compute_aof_features(layered_updates)
        
        # Step 3: Layer-wise Anomaly Score Calculation
        client_layer_scores = self._compute_layer_anomaly_scores(norm_features, s2a_features, aof_features)
        
        # Step 4: Historical Trust Decision (HTD) Module
        trust_scores = self._compute_htd_scores(client_layer_scores)
        
        # Step 5: Weighted Aggregation and Output
        aggregated_update = self._weighted_aggregation(agent_updates_dict, trust_scores)
        
        logging.info("=== MPSA Defense Aggregation Completed ===")
        return aggregated_update