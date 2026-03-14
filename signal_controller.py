import time

class SignalController:
    """
    Manages the traffic signal logic for different modes.
    """
    def __init__(self, lanes):
        """
        Initializes the SignalController.

        Args:
            lanes (list): A list of lane names.
        """
        self.lanes = lanes
        self.cycle_order = lanes  # North -> East -> South -> West
        self.current_lane_index = 0
        self.green_light_duration = 30  # Default for fixed timer
        self.green_light_start_time = time.time()

    def get_current_green_lane(self):
        """
        Gets the lane that currently has a green signal.

        Returns:
            str: The name of the current green lane.
        """
        return self.cycle_order[self.current_lane_index]

    def switch_signal(self):
        """
        Switches the green light to the next lane in the cycle.
        """
        self.current_lane_index = (self.current_lane_index + 1) % len(self.cycle_order)
        self.green_light_start_time = time.time()

    def get_remaining_green_time(self):
        """
        Calculates the remaining time for the current green light.

        Returns:
            float: The remaining green light time in seconds.
        """
        elapsed_time = time.time() - self.green_light_start_time
        return max(0, self.green_light_duration - elapsed_time)

    def update_fixed_timer(self):
        """
        Updates the signal based on the fixed timer logic.
        """
        if self.get_remaining_green_time() == 0:
            self.switch_signal()

    def update_adaptive_timer(self, priority_lane, green_time):
        """
        Updates the signal based on the adaptive AI timer logic.

        Args:
            priority_lane (str): The lane with the highest priority.
            green_time (int): The calculated green time for the priority lane.
        """
        # If the current green lane is not the priority lane, switch to it
        if self.get_current_green_lane() != priority_lane:
            try:
                self.current_lane_index = self.cycle_order.index(priority_lane)
                self.green_light_duration = green_time
                self.green_light_start_time = time.time()
            except ValueError:
                # This could happen if priority_lane is not in the cycle_order,
                # which would be an error condition. For now, we'll just ignore it.
                pass
        else:
            # If the same lane is prioritized again but the time is up, renew its duration
            if self.get_remaining_green_time() == 0:
                self.green_light_duration = green_time
                self.green_light_start_time = time.time()
