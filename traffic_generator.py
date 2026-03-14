import numpy as np

class TrafficGenerator:
    """
    Generates incoming traffic for each lane, applying heavy-tailed noise
    to simulate real-world camera detection errors (e.g., occlusions, malfunctions).
    """
    def __init__(self, lanes, traffic_intensity, noise_df=3):
        """
        Initializes the TrafficGenerator.

        Args:
            lanes (list): A list of lane names.
            traffic_intensity (float): A factor to control the rate of vehicle arrivals.
            noise_df (int): Degrees of freedom for the Student's t-distribution noise.
        """
        self.lanes = lanes
        self.traffic_intensity = traffic_intensity
        self.noise_df = noise_df

    def generate_vehicles(self):
        """
        Generates a new vehicle count for each lane, integrating heavy-tailed noise.

        Returns:
            dict: A dictionary with the lane and the number of new noisy vehicles.
        """
        new_vehicles = {}
        for lane in self.lanes:
            # True arrival based on intensity
            true_arrival = 1 if np.random.rand() < self.traffic_intensity else 0
            
            # Incorporate heavy-tailed noise (Student's t-distribution)
            # This simulates non-Gaussian measurement errors frequently seen in robust traffic detection
            noise = np.random.standard_t(self.noise_df)
            
            # Scale noise to simulate occasional large detection errors
            noisy_count = true_arrival + int(noise * 0.4)
            # Ensure we don't return negative counts
            new_vehicles[lane] = max(0, noisy_count)
            
        return new_vehicles

    def update_traffic_intensity(self, new_intensity):
        """
        Updates the traffic intensity.

        Args:
            new_intensity (float): The new traffic intensity value.
        """
        self.traffic_intensity = new_intensity
