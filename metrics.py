import numpy as np

class Metrics:
    """
    Tracks and calculates simulation metrics.
    """
    def __init__(self, lanes):
        """
        Initializes the Metrics tracker.

        Args:
            lanes (list): A list of lane names.
        """
        self.lanes = lanes
        self.reset()

    def reset(self):
        """
        Resets all metrics to their initial state.
        """
        self.total_vehicles_cleared = 0
        self.total_waiting_time = 0
        self.max_queue_length = 0
        self.idle_green_time = 0
        self.congestion_scores = []
        self.queue_lengths_over_time = {lane: [] for lane in self.lanes}
        self.waiting_times_over_time = []

    def update_metrics(self, vehicle_queues, vehicles_cleared_this_step, green_lane, green_light_active):
        """
        Updates the metrics at each simulation step.

        Args:
            vehicle_queues (dict): Current vehicle counts for each lane.
            vehicles_cleared_this_step (int): Number of vehicles cleared in the current step.
            green_lane (str): The lane that is currently green.
            green_light_active (bool): Whether the green light is currently active for any lane.
        """
        self.total_vehicles_cleared += vehicles_cleared_this_step

        # Calculate total waiting vehicles (all lanes except green one)
        waiting_vehicles = sum(vehicle_queues[lane] for lane in self.lanes if lane != green_lane)
        self.total_waiting_time += waiting_vehicles

        # Update max queue length
        current_max_queue = max(vehicle_queues.values())
        if current_max_queue > self.max_queue_length:
            self.max_queue_length = current_max_queue

        # Update queue lengths over time for plotting
        for lane in self.lanes:
            self.queue_lengths_over_time[lane].append(vehicle_queues[lane])
        
        # Calculate average waiting time per vehicle
        if self.total_vehicles_cleared > 0:
            avg_wait_time = self.total_waiting_time / self.total_vehicles_cleared
            self.waiting_times_over_time.append(avg_wait_time)
        else:
            self.waiting_times_over_time.append(0)


        # Update idle green time
        if green_light_active and vehicle_queues[green_lane] == 0:
            self.idle_green_time += 1

        # Calculate congestion score
        congestion_score = sum(vehicle_queues.values())
        self.congestion_scores.append(congestion_score)

    def get_average_waiting_time(self):
        """
        Calculates the average waiting time per vehicle.

        Returns:
            float: The average waiting time.
        """
        if self.total_vehicles_cleared == 0:
            return 0
        return self.total_waiting_time / self.total_vehicles_cleared

    def get_congestion_score(self):
        """
        Calculates the average congestion score.

        Returns:
            float: The average congestion score.
        """
        if not self.congestion_scores:
            return 0
        return np.mean(self.congestion_scores)
