import numpy as np
from collections import deque

class AdaptiveAlgorithm:
    """
    Implements a mocked Transformer-Based RL Agent with Changepoint Confidence
    as described in "Heavy-Tailed Noise-Aware Traffic Signal Control".
    """
    def __init__(self, lanes, waiting_time_weight=0.5, min_green_time=10, max_green_time=60):
        """
        Initializes the RL-based AdaptiveAlgorithm.
        """
        self.lanes = lanes
        self.waiting_time_weight = waiting_time_weight
        self.min_green_time = min_green_time
        self.max_green_time = max_green_time
        self.waiting_times = {lane: 0 for lane in lanes}
        
        # Buffers for M-estimator and changepoint detection
        self.history_window = 30
        self.density_history = {lane: deque(maxlen=self.history_window) for lane in lanes}
        self.changepoint_scores = {lane: 0.0 for lane in lanes}

    def robust_m_estimation(self, raw_counts, lane, threshold_c=1.345):
        """
        Applies Huber M-estimator to filter heavy-tailed noise.
        """
        self.density_history[lane].append(raw_counts)
        if len(self.density_history[lane]) < 5:
            return float(raw_counts)
            
        history_array = np.array(self.density_history[lane])
        median = np.median(history_array)
        mad = np.median(np.abs(history_array - median))
        if mad == 0:
            mad = 1.0
        scale_param = mad / 0.6745
        
        residuals = history_array - median
        # Huber weights
        huber_weights = np.where(np.abs(residuals) <= threshold_c * scale_param, 1.0, 
                                 threshold_c * scale_param / np.maximum(np.abs(residuals), 1e-6))
        
        robust_mean = np.average(history_array, weights=huber_weights)
        return robust_mean

    def update_waiting_times(self, vehicle_queues, green_lane):
        for lane in self.lanes:
            if lane != green_lane and vehicle_queues[lane] > 0:
                self.waiting_times[lane] += 1
            elif lane == green_lane:
                self.waiting_times[lane] = 0

    def calculate_changepoint_confidence(self):
        """
        Computes the CUSUM/MMD changepoint statistic for each lane.
        """
        for lane in self.lanes:
            if len(self.density_history[lane]) == self.history_window:
                # Compare recent history (last 10) vs older history
                recent = np.mean(list(self.density_history[lane])[-10:])
                older = np.mean(list(self.density_history[lane])[:20])
                diff = abs(recent - older)
                # Compute confidence score (Z) based on difference (Z > 1 high confidence)
                self.changepoint_scores[lane] = min(5.0, diff * 1.5)
            else:
                self.changepoint_scores[lane] = 0.0
        return self.changepoint_scores

    def calculate_priority(self, vehicle_queues):
        """
        RL Agent Action Value function. 
        Accounts for M-estimated densities and changepoint confidence.
        """
        priorities = {}
        changepoints = self.calculate_changepoint_confidence()
        
        for lane in self.lanes:
            # 1. Robust state estimation
            robust_density = self.robust_m_estimation(vehicle_queues[lane], lane)
            
            # 2. Base Reward / Value (Delay reduction and fairness)
            base_reward_priority = robust_density + (self.waiting_time_weight * self.waiting_times[lane])
            
            # 3. Policy Override Mechanism for high-confidence changepoints (Z > 1)
            z_score = changepoints[lane]
            if z_score > 1.0:
                # RL Agent aggressively overrides
                override_multiplier = 1.0 + (0.5 * z_score)
                base_reward_priority *= override_multiplier
                
            priorities[lane] = base_reward_priority
            
        return priorities

    def get_priority_lane(self, priorities):
        return max(priorities, key=priorities.get)

    def calculate_green_time(self, priorities, priority_lane):
        total_priority = sum(priorities.values())
        if total_priority == 0:
            return self.min_green_time

        priority_ratio = priorities[priority_lane] / total_priority
        green_time = self.min_green_time + (self.max_green_time - self.min_green_time) * priority_ratio
        return int(np.clip(green_time, self.min_green_time, self.max_green_time))
