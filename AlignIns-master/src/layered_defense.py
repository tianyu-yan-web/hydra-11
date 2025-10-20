"""
多模块、高鲁棒性的分层防御体系 (Multi-Module Robust Layered Defense System)

该模块实现了一个纵深防御体系，包含以下核心组件：
1. 输入与分层处理 (基础)
2. 并行特征提取 (三大子模块)
   - 幅值特征 (Norm)
   - 稀疏-符号联合异常 (S²A) 
   - 角度离群因子 (AOF)
3. 层级异常分数计算
4. 历史信誉裁决 (HTD 模块)
5. 加权聚合与输出
"""

import torch
import numpy as np
import logging
import copy
from typing import Dict, List, Tuple, Optional
from torch.nn.utils import parameters_to_vector
from sklearn.neighbors import NearestNeighbors
import warnings
warnings.filterwarnings("ignore")


class LayeredDefenseSystem:
    """
    多模块、高鲁棒性的分层防御体系
    """
    
    def __init__(self, args, model_template, n_agents: int):
        """
        初始化分层防御系统
        
        Args:
            args: 参数配置
            model_template: 模型模板，用于获取层结构
            n_agents: 客户端数量
        """
        self.args = args
        self.n_agents = n_agents
        self.device = args.device
        
        # 获取模型层结构信息
        self.layer_info = self._extract_layer_info(model_template)
        self.total_layers = len(self.layer_info)
        
        # 历史信誉分数 (HTD模块)
        self.reputation_scores = torch.ones(n_agents, device=self.device)
        self.reputation_decay = getattr(args, 'reputation_decay', 0.75)  # α参数
        
        # 防御参数
        self.tau = getattr(args, 'tau', 2.0)  # Huber函数参数
        self.k_neighbors = max(2, n_agents // 5)  # AOF的k近邻参数
        self.irw_iterations = 3  # IRW-median迭代次数
        
        logging.info(f"LayeredDefenseSystem初始化完成: {self.total_layers}层, {n_agents}个客户端")
        logging.info(f"层结构: {[(name, info['size']) for name, info in self.layer_info.items()]}")
    
    def _extract_layer_info(self, model_template) -> Dict:
        """
        提取模型的层结构信息
        
        Args:
            model_template: 模型模板
            
        Returns:
            Dict: 层信息字典 {layer_name: {'start_idx': int, 'end_idx': int, 'size': int}}
        """
        layer_info = {}
        current_idx = 0
        
        for name, param in model_template.named_parameters():
            param_size = param.numel()
            layer_info[name] = {
                'start_idx': current_idx,
                'end_idx': current_idx + param_size,
                'size': param_size,
                'shape': param.shape
            }
            current_idx += param_size
            
        return layer_info
    
    def aggregate_updates(self, agent_updates_dict: Dict[int, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        执行分层防御聚合
        
        Args:
            agent_updates_dict: 客户端更新字典 {client_id: update_vector}
            
        Returns:
            Tuple[torch.Tensor, torch.Tensor]: (聚合后的更新, 更新后的信誉分数)
        """
        logging.info("=== 开始分层防御聚合 ===")
        
        # 第1步：输入与分层处理
        layered_updates = self._step1_layered_processing(agent_updates_dict)
        
        # 第2步：并行特征提取
        layer_features = self._step2_parallel_feature_extraction(layered_updates)
        
        # 第3步：层级异常分数计算
        layer_anomaly_scores = self._step3_layer_anomaly_scoring(layer_features)
        
        # 第4步：历史信誉裁决 (HTD模块)
        final_weights = self._step4_historical_trust_decision(layer_anomaly_scores, agent_updates_dict)
        
        # 第5步：加权聚合与输出
        aggregated_update = self._step5_weighted_aggregation(agent_updates_dict, final_weights)
        
        logging.info("=== 分层防御聚合完成 ===")
        return aggregated_update, self.reputation_scores
    
    def _step1_layered_processing(self, agent_updates_dict: Dict[int, torch.Tensor]) -> Dict[str, Dict[int, torch.Tensor]]:
        """
        第1步：输入与分层处理
        将扁平化的更新向量按照神经网络结构重新组织成分层数据
        
        Args:
            agent_updates_dict: 客户端更新字典
            
        Returns:
            Dict: 分层更新 {layer_name: {client_id: layer_update}}
        """
        logging.info("第1步：输入与分层处理")
        
        layered_updates = {}
        
        # 为每一层初始化字典
        for layer_name in self.layer_info.keys():
            layered_updates[layer_name] = {}
        
        # 将每个客户端的扁平化更新按层分解
        for client_id, update_vector in agent_updates_dict.items():
            for layer_name, layer_info in self.layer_info.items():
                start_idx = layer_info['start_idx']
                end_idx = layer_info['end_idx']
                
                # 提取该层的更新
                layer_update = update_vector[start_idx:end_idx]
                layered_updates[layer_name][client_id] = layer_update
        
        logging.info(f"成功将{len(agent_updates_dict)}个客户端的更新分解为{len(layered_updates)}层")
        return layered_updates
    
    def _step2_parallel_feature_extraction(self, layered_updates: Dict[str, Dict[int, torch.Tensor]]) -> Dict[str, Dict]:
        """
        第2步：并行特征提取 (三大子模块)
        对每一层并行提取三个维度的核心特征
        
        Args:
            layered_updates: 分层更新数据
            
        Returns:
            Dict: 层级特征 {layer_name: {'norm': [], 'sign_plus': [], 'aof': []}}
        """
        logging.info("第2步：并行特征提取 (三大子模块)")
        
        layer_features = {}
        
        for layer_name, client_updates in layered_updates.items():
            if not client_updates:
                continue
                
            logging.info(f"处理层: {layer_name}")
            
            # 获取该层所有客户端的更新
            client_ids = list(client_updates.keys())
            updates_list = [client_updates[cid] for cid in client_ids]
            
            # 子模块1：幅值特征 (Norm)
            norm_features = self._extract_norm_features(updates_list)
            
            # 子模块2：稀疏-符号联合异常 (S²A)
            sign_plus_features = self._extract_s2a_features(updates_list)
            
            # 子模块3：角度离群因子 (AOF)
            aof_features = self._extract_aof_features(updates_list)
            
            layer_features[layer_name] = {
                'client_ids': client_ids,
                'norm': norm_features,
                'sign_plus': sign_plus_features,
                'aof': aof_features
            }
        
        return layer_features
    
    def _extract_norm_features(self, updates_list: List[torch.Tensor]) -> List[float]:
        """
        子模块1：幅值特征 (Norm) —— 基础行为审查
        计算每个客户端更新的L2范数
        """
        norm_features = []
        for update in updates_list:
            norm_val = torch.norm(update, p=2).item()
            norm_features.append(norm_val)
        return norm_features
    
    def _extract_s2a_features(self, updates_list: List[torch.Tensor]) -> List[float]:
        """
        子模块2：稀疏-符号联合异常 (S²A) —— 隐蔽行为甄别
        """
        if len(updates_list) == 0:
            return []
        
        # 计算平均更新
        avg_update = torch.mean(torch.stack(updates_list), dim=0)
        
        # 找出"群体焦点参数集" (前20%的重要参数)
        abs_avg = torch.abs(avg_update)
        k_top = max(1, min(int(0.2 * len(abs_avg)), len(abs_avg)))
        if k_top > len(abs_avg):
            k_top = len(abs_avg)
        _, top_indices = torch.topk(abs_avg, k_top)
        
        # 计算主符号向量
        sign_matrix = torch.stack([torch.sign(update) for update in updates_list])
        majority_sign = torch.sign(torch.sum(sign_matrix, dim=0))
        
        sign_plus_features = []
        
        for update in updates_list:
            # 计算结构化符号一致性
            update_sign = torch.sign(update)
            sign_agreement = torch.sum(update_sign[top_indices] == majority_sign[top_indices]).float()
            sign_s2a = (sign_agreement / len(top_indices)).item()
            
            # 计算稀疏能量比
            l1_norm = torch.norm(update, p=1)
            l2_norm = torch.norm(update, p=2)
            sparse_ratio = (l1_norm / (l2_norm + 1e-8)).item()
            
            # 联合惩罚
            sign_plus = sign_s2a * sparse_ratio
            sign_plus_features.append(sign_plus)
        
        return sign_plus_features
    
    def _extract_aof_features(self, updates_list: List[torch.Tensor]) -> List[float]:
        """
        子模块3：角度离群因子 (AOF) —— 协同攻击检测
        """
        if len(updates_list) <= 1:
            return [0.0] * len(updates_list)
        
        # 使用迭代重加权中位数找到鲁棒中心方向
        robust_center = self._compute_irw_median(updates_list)
        
        aof_features = []
        n_clients = len(updates_list)
        k = min(self.k_neighbors, n_clients - 1)
        
        if k <= 0:
            return [0.0] * len(updates_list)
        
        # 计算所有客户端之间的余弦相似度矩阵
        cos_sim_matrix = torch.zeros(n_clients, n_clients)
        
        for i in range(n_clients):
            for j in range(n_clients):
                if i != j:
                    cos_sim = torch.cosine_similarity(
                        updates_list[i].unsqueeze(0), 
                        updates_list[j].unsqueeze(0)
                    ).item()
                    cos_sim_matrix[i, j] = cos_sim
        
        # 为每个客户端计算AOF
        for i in range(n_clients):
            # 找到k个最近邻
            similarities = cos_sim_matrix[i]
            _, neighbor_indices = torch.topk(similarities, k)
            
            # 计算与k个最近邻的平均角度
            angles = []
            for j in neighbor_indices:
                cos_sim = similarities[j].item()
                # 确保cos_sim在[-1, 1]范围内
                cos_sim = max(-1.0, min(1.0, cos_sim))
                angle = np.arccos(cos_sim)
                angles.append(angle)
            
            aof = np.mean(angles)
            aof_features.append(aof)
        
        return aof_features
    
    def _compute_irw_median(self, updates_list: List[torch.Tensor]) -> torch.Tensor:
        """
        计算迭代重加权中位数 (IRW-median)
        """
        if len(updates_list) == 1:
            return updates_list[0]
        
        # 初始化为几何中位数
        current_median = torch.median(torch.stack(updates_list), dim=0)[0]
        
        for iteration in range(self.irw_iterations):
            # 计算权重
            weights = []
            for update in updates_list:
                dist = torch.norm(update - current_median)
                weight = 1.0 / (dist + 1e-8)
                weights.append(weight)
            
            # 重新计算加权中位数
            weights = torch.tensor(weights, device=self.device)
            weights = weights / torch.sum(weights)
            
            # 加权平均作为下一次迭代的中位数
            weighted_sum = torch.zeros_like(current_median)
            for i, update in enumerate(updates_list):
                weighted_sum += weights[i] * update
            
            current_median = weighted_sum
        
        return current_median
    
    def _step3_layer_anomaly_scoring(self, layer_features: Dict[str, Dict]) -> Dict[int, List[float]]:
        """
        第3步：层级异常分数计算
        将三个不同性质的特征转化为统一的异常分数
        
        Args:
            layer_features: 层级特征数据
            
        Returns:
            Dict: 客户端层级异常分数 {client_id: [layer1_score, layer2_score, ...]}
        """
        logging.info("第3步：层级异常分数计算")
        
        client_layer_scores = {}
        
        # 初始化每个客户端的分数列表
        all_client_ids = set()
        for layer_data in layer_features.values():
            if 'client_ids' in layer_data:
                all_client_ids.update(layer_data['client_ids'])
        
        for client_id in all_client_ids:
            client_layer_scores[client_id] = []
        
        # 为每一层计算异常分数
        for layer_name, layer_data in layer_features.items():
            if not layer_data or 'client_ids' not in layer_data:
                continue
            
            client_ids = layer_data['client_ids']
            norm_features = np.array(layer_data['norm'])
            sign_plus_features = np.array(layer_data['sign_plus'])
            aof_features = np.array(layer_data['aof'])
            
            # 计算每个特征的鲁棒Z分数
            norm_z_scores = self._compute_robust_z_scores(norm_features)
            sign_plus_z_scores = self._compute_robust_z_scores(sign_plus_features)
            aof_z_scores = self._compute_robust_z_scores(aof_features)
            
            # 计算层异常总分
            for i, client_id in enumerate(client_ids):
                layer_anomaly_score = (
                    abs(norm_z_scores[i]) + 
                    abs(sign_plus_z_scores[i]) + 
                    abs(aof_z_scores[i])
                )
                client_layer_scores[client_id].append(layer_anomaly_score)
        
        # 确保所有客户端都有相同数量的层分数
        max_layers = max(len(scores) for scores in client_layer_scores.values()) if client_layer_scores else 0
        for client_id in client_layer_scores:
            while len(client_layer_scores[client_id]) < max_layers:
                client_layer_scores[client_id].append(0.0)
        
        return client_layer_scores
    
    def _compute_robust_z_scores(self, features: np.ndarray) -> np.ndarray:
        """
        计算鲁棒Z分数 (使用中位数和MAD)
        """
        if len(features) == 0:
            return np.array([])
        
        median_val = np.median(features)
        mad_val = np.median(np.abs(features - median_val))
        
        # 避免除零
        if mad_val < 1e-8:
            mad_val = 1.4826 * np.std(features)  # 使用标准差作为后备
            if mad_val < 1e-8:
                mad_val = 1e-8
        
        z_scores = (features - median_val) / mad_val
        return z_scores
    
    def _step4_historical_trust_decision(self, layer_anomaly_scores: Dict[int, List[float]], 
                                       agent_updates_dict: Dict[int, torch.Tensor]) -> torch.Tensor:
        """
        第4步：历史信誉裁决 (HTD 模块)
        结合历史信誉进行最终裁决
        
        Args:
            layer_anomaly_scores: 客户端层级异常分数
            agent_updates_dict: 客户端更新字典
            
        Returns:
            torch.Tensor: 最终权重向量
        """
        logging.info("第4步：历史信誉裁决 (HTD 模块)")
        
        client_ids = list(agent_updates_dict.keys())
        n_clients = len(client_ids)
        
        # 计算全局异常汇总
        global_anomaly_scores = []
        for client_id in client_ids:
            if client_id in layer_anomaly_scores:
                total_anomaly = sum(layer_anomaly_scores[client_id])
            else:
                total_anomaly = 0.0
            global_anomaly_scores.append(total_anomaly)
        
        global_anomaly_scores = np.array(global_anomaly_scores)
        
        # 计算单轮信誉
        current_reputation = self._compute_current_reputation(global_anomaly_scores)
        
        # 更新历史信誉 (指数移动平均)
        for i, client_id in enumerate(client_ids):
            # 确保索引在范围内
            if client_id < len(self.reputation_scores):
                old_reputation = self.reputation_scores[client_id].item()
                new_reputation = (1 - self.reputation_decay) * current_reputation[i] + self.reputation_decay * old_reputation
                self.reputation_scores[client_id] = torch.tensor(new_reputation, device=self.device)
        
        # 计算最终权重 (归一化信誉分数)
        final_weights = torch.zeros(n_clients, device=self.device)
        for i, client_id in enumerate(client_ids):
            if client_id < len(self.reputation_scores):
                final_weights[i] = self.reputation_scores[client_id]
        
        # 归一化权重
        weight_sum = torch.sum(final_weights)
        if weight_sum > 1e-8:
            final_weights = final_weights / weight_sum
        else:
            final_weights = torch.ones(n_clients, device=self.device) / n_clients
        
        # 记录信誉分数
        reputation_info = [f"{client_ids[i]}:{final_weights[i].item():.4f}" for i in range(n_clients)]
        logging.info(f"最终权重: {reputation_info}")
        
        return final_weights
    
    def _compute_current_reputation(self, global_anomaly_scores: np.ndarray) -> np.ndarray:
        """
        计算单轮信誉分数 (使用Huber型截断函数)
        """
        if len(global_anomaly_scores) == 0:
            return np.array([])
        
        # 计算鲁棒统计量
        mu_lambda = np.median(global_anomaly_scores)
        sigma_lambda = np.median(np.abs(global_anomaly_scores - mu_lambda))
        
        if sigma_lambda < 1e-8:
            sigma_lambda = 1.4826 * np.std(global_anomaly_scores)
            if sigma_lambda < 1e-8:
                sigma_lambda = 1e-8
        
        # 应用Huber型截断函数
        current_reputation = []
        for anomaly_score in global_anomaly_scores:
            normalized_score = (anomaly_score - mu_lambda) / (self.tau * sigma_lambda)
            
            # Huber函数
            if abs(normalized_score) <= 1:
                huber_val = 0.5 * normalized_score ** 2
            else:
                huber_val = abs(normalized_score) - 0.5
            
            # 转换为信誉分数
            reputation = max(0.0, 1.0 - huber_val) ** 2
            current_reputation.append(reputation)
        
        return np.array(current_reputation)
    
    def _step5_weighted_aggregation(self, agent_updates_dict: Dict[int, torch.Tensor], 
                                  final_weights: torch.Tensor) -> torch.Tensor:
        """
        第5步：加权聚合与输出
        根据最终信誉完成安全的模型聚合
        
        Args:
            agent_updates_dict: 客户端更新字典
            final_weights: 最终权重
            
        Returns:
            torch.Tensor: 聚合后的更新
        """
        logging.info("第5步：加权聚合与输出")
        
        client_ids = list(agent_updates_dict.keys())
        
        if len(client_ids) == 0:
            # 返回零向量
            return torch.zeros_like(list(agent_updates_dict.values())[0]) if agent_updates_dict else torch.zeros(1)
        
        # 加权聚合
        aggregated_update = torch.zeros_like(list(agent_updates_dict.values())[0])
        
        for i, client_id in enumerate(client_ids):
            if i < len(final_weights):
                weight = final_weights[i]
                update = agent_updates_dict[client_id]
                aggregated_update += weight * update
        
        logging.info("分层防御聚合完成")
        return aggregated_update