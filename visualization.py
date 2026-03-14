import matplotlib.pyplot as plt
import streamlit as st

def plot_metrics(metrics_fixed, metrics_adaptive, steps):
    """
    Plots a comparison of metrics between fixed and adaptive timer modes.

    Args:
        metrics_fixed (Metrics): The metrics object for the fixed timer simulation.
        metrics_adaptive (Metrics): The metrics object for the adaptive timer simulation.
        steps (int): The number of simulation steps.
    """
    if steps == 0:
        st.info("Run the simulation to see the comparison charts.")
        return

    fig, axs = plt.subplots(2, 2, figsize=(15, 10))
    time_steps = range(steps)

    # 1. Waiting Time Comparison
    axs[0, 0].plot(time_steps, metrics_fixed.waiting_times_over_time[:steps], label='Fixed Timer')
    axs[0, 0].plot(time_steps, metrics_adaptive.waiting_times_over_time[:steps], label='RL Agent (Changepoint Aware)')
    axs[0, 0].set_title('Average Waiting Time Comparison')
    axs[0, 0].set_xlabel('Simulation Step')
    axs[0, 0].set_ylabel('Average Waiting Time (steps)')
    axs[0, 0].legend()
    axs[0, 0].grid(True)

    # 2. Queue Length Over Time (Total)
    total_queue_fixed = [sum(ql[i] for ql in metrics_fixed.queue_lengths_over_time.values()) for i in range(steps)]
    total_queue_adaptive = [sum(ql[i] for ql in metrics_adaptive.queue_lengths_over_time.values()) for i in range(steps)]
    axs[0, 1].plot(time_steps, total_queue_fixed, label='Fixed Timer')
    axs[0, 1].plot(time_steps, total_queue_adaptive, label='RL Agent (Changepoint Aware)')
    axs[0, 1].set_title('Total Queue Length Over Time')
    axs[0, 1].set_xlabel('Simulation Step')
    axs[0, 1].set_ylabel('Total Vehicles in Queue')
    axs[0, 1].legend()
    axs[0, 1].grid(True)

    # 3. Vehicles Cleared
    axs[1, 0].bar(['Fixed Timer', 'RL Agent'], 
                  [metrics_fixed.total_vehicles_cleared, metrics_adaptive.total_vehicles_cleared],
                  color=['skyblue', 'lightgreen'])
    axs[1, 0].set_title('Total Vehicles Cleared')
    axs[1, 0].set_ylabel('Number of Vehicles')
    axs[1, 0].grid(axis='y')

    # 4. Congestion Score
    axs[1, 1].plot(time_steps, metrics_fixed.congestion_scores[:steps], label='Fixed Timer')
    axs[1, 1].plot(time_steps, metrics_adaptive.congestion_scores[:steps], label='RL Agent (Changepoint Aware)')
    axs[1, 1].set_title('Congestion Score Over Time')
    axs[1, 1].set_xlabel('Simulation Step')
    axs[1, 1].set_ylabel('Congestion Score (Total Waiting Vehicles)')
    axs[1, 1].legend()
    axs[1, 1].grid(True)

    plt.tight_layout()
    st.pyplot(fig)

def display_traffic_lanes(vehicle_queues, green_lane=None, remaining_time=0):
    """
    Displays the traffic in each lane using horizontal bars and signal state.

    Args:
        vehicle_queues (dict): A dictionary of vehicle counts for each lane.
        green_lane (str): The current lane with the green signal.
        remaining_time (float): The time remaining for the current signal.
    """
    st.subheader("Live Traffic Status")
    for lane, count in vehicle_queues.items():
        # Determine signal color
        if lane == green_lane:
            if remaining_time <= 3.0 and remaining_time > 0:
                signal_display = "🟡"
            else:
                signal_display = "🟢"
        else:
            signal_display = "🔴"

        # Simple bar representation
        bar = "█" * count
        st.markdown(f"**{lane} {signal_display}:** `{bar}` ({count} vehicles)")
