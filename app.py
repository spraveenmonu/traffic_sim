import streamlit as st
import time
import numpy as np

from traffic_generator import TrafficGenerator
from signal_controller import SignalController
from adaptive_algorithm import AdaptiveAlgorithm
from metrics import Metrics
from visualization import plot_metrics, display_traffic_lanes

# --- Simulation Parameters ---
LANES = ["North", "East", "South", "West"]
VEHICLE_LEAVING_RATE = 2  # vehicles per second

def initialize_session_state():
    """Initializes all the necessary variables in Streamlit's session state."""
    if 'running' not in st.session_state:
        st.session_state.running = False
    if 'simulation_mode' not in st.session_state:
        st.session_state.simulation_mode = "Fixed Timer"
    if 'traffic_intensity' not in st.session_state:
        st.session_state.traffic_intensity = 0.5
    if 'simulation_speed' not in st.session_state:
        st.session_state.simulation_speed = 1.0
    if 'emergency_lane' not in st.session_state:
        st.session_state.emergency_lane = None

    # --- Simulation objects ---
    if 'traffic_gen' not in st.session_state:
        st.session_state.traffic_gen = TrafficGenerator(LANES, st.session_state.traffic_intensity)
    
    # We need separate objects for each simulation mode to compare them fairly
    if 'controller_fixed' not in st.session_state:
        st.session_state.controller_fixed = SignalController(LANES)
    if 'controller_adaptive' not in st.session_state:
        st.session_state.controller_adaptive = SignalController(LANES)
        
    if 'adaptive_alg' not in st.session_state:
        st.session_state.adaptive_alg = AdaptiveAlgorithm(LANES)

    if 'metrics_fixed' not in st.session_state:
        st.session_state.metrics_fixed = Metrics(LANES)
    if 'metrics_adaptive' not in st.session_state:
        st.session_state.metrics_adaptive = Metrics(LANES)

    if 'vehicle_queues_fixed' not in st.session_state:
        st.session_state.vehicle_queues_fixed = {lane: 0 for lane in LANES}
    if 'vehicle_queues_adaptive' not in st.session_state:
        st.session_state.vehicle_queues_adaptive = {lane: 0 for lane in LANES}
        
    if 'step' not in st.session_state:
        st.session_state.step = 0

def reset_simulation():
    """Resets the simulation to its initial state."""
    st.session_state.running = False
    st.session_state.step = 0
    st.session_state.emergency_lane = None
    
    # Re-initialize all state variables
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    initialize_session_state()


def run_simulation_step(queues, controller, metrics, adaptive_alg=None, mode='Fixed'):
    """Runs a single step of the simulation for a given mode."""
    
    # 1. Generate new vehicles
    new_vehicles = st.session_state.traffic_gen.generate_vehicles()
    for lane, count in new_vehicles.items():
        queues[lane] += count

    # 2. Apply signal strategy
    green_lane = controller.get_current_green_lane()
    remaining_time = controller.get_remaining_green_time()
    
    # Emergency Vehicle Logic
    if st.session_state.emergency_lane and st.session_state.emergency_lane in LANES:
        green_lane = st.session_state.emergency_lane
        # Give it a long green light to clear the emergency
        controller.green_light_duration = 60 
    
    vehicles_cleared_this_step = 0
    green_light_active = False

    if remaining_time > 0:
        green_light_active = True
        # 3. Remove vehicles from the green lane
        cleared = min(queues[green_lane], int(VEHICLE_LEAVING_RATE * st.session_state.simulation_speed))
        queues[green_lane] -= cleared
        vehicles_cleared_this_step = cleared

    # 4. Update signal
    if mode == 'Fixed':
        controller.update_fixed_timer()
    elif mode == 'Adaptive':
        adaptive_alg.update_waiting_times(queues, green_lane)
        
        # RL Rule: If the current lane is empty and others have traffic, 
        # force a switch to the most optimal lane within 5 seconds maximally.
        has_other_traffic = any(queues[l] > 0 for l in LANES if l != green_lane)
        if queues[green_lane] == 0 and has_other_traffic:
            if remaining_time > 5:
                # Fast-forward the timer so only 5 seconds remain
                controller.green_light_start_time = time.time() - (controller.green_light_duration - 5)
                remaining_time = controller.get_remaining_green_time()

        if remaining_time <= 0:
            if queues[green_lane] == 0 and has_other_traffic:
                # Explicitly force switch to the lane with the most vehicle count
                other_lanes = [l for l in LANES if l != green_lane]
                priority_lane = max(other_lanes, key=lambda l: queues[l])
                priorities = adaptive_alg.calculate_priority(queues)
                green_time = adaptive_alg.calculate_green_time(priorities, priority_lane)
            else:
                # Standard policy calculation
                priorities = adaptive_alg.calculate_priority(queues)
                priority_lane = adaptive_alg.get_priority_lane(priorities)
                green_time = adaptive_alg.calculate_green_time(priorities, priority_lane)
                
            controller.update_adaptive_timer(priority_lane, green_time)

    # 5. Update metrics
    metrics.update_metrics(queues, vehicles_cleared_this_step, green_lane, green_light_active)


def main():
    """Main function to run the Streamlit app."""
    st.set_page_config(page_title="Traffic Congestion Control Simulation", layout="wide")
    st.title("🚦 Traffic Congestion Control Simulation")
    st.markdown("""
    This simulation demonstrates the difference between a **Fixed Timer** and a **Transformer-Based RL Agent** with **Heavy-Tailed Noise Filtering** and **Changepoint Detection** for traffic signal control.
    Run the simulation and observe the metrics to see how the robust adaptive system performs better under varying traffic loads and noisy observations.
    """)

    initialize_session_state()

    # --- Sidebar Controls ---
    st.sidebar.title("Simulation Controls")
    
    st.session_state.simulation_mode = st.sidebar.selectbox("Select Signal Mode", ["Fixed Timer", "Transformer-based RL (Changepoint Aware)"], 
                                                             index=0 if st.session_state.simulation_mode == "Fixed Timer" else 1)
    
    new_intensity = st.sidebar.slider("Traffic Intensity", 0.1, 1.0, st.session_state.traffic_intensity, 0.1)
    if new_intensity != st.session_state.traffic_intensity:
        st.session_state.traffic_intensity = new_intensity
        st.session_state.traffic_gen.update_traffic_intensity(new_intensity)

    st.session_state.simulation_speed = st.sidebar.slider("Simulation Speed", 0.1, 5.0, st.session_state.simulation_speed, 0.1)

    # Emergency button
    st.sidebar.subheader("Emergency Vehicle")
    emergency_lanes_options = ["None"] + LANES
    selected_emergency = st.sidebar.selectbox("Trigger Emergency On:", emergency_lanes_options, 
                                              index=0 if st.session_state.emergency_lane is None else LANES.index(st.session_state.emergency_lane)+1)
    
    if selected_emergency != "None":
        st.session_state.emergency_lane = selected_emergency
    else:
        st.session_state.emergency_lane = None

    col1, col2 = st.sidebar.columns(2)
    with col1:
        if st.button("Start/Stop"):
            st.session_state.running = not st.session_state.running
    with col2:
        if st.button("Reset"):
            reset_simulation()
            st.rerun()

    # --- Main Dashboard ---
    placeholder = st.empty()

    while st.session_state.running:
        with placeholder.container():
            # Run both simulations in the background to collect data
            run_simulation_step(st.session_state.vehicle_queues_fixed, st.session_state.controller_fixed, st.session_state.metrics_fixed, mode='Fixed')
            run_simulation_step(st.session_state.vehicle_queues_adaptive, st.session_state.controller_adaptive, st.session_state.metrics_adaptive, st.session_state.adaptive_alg, mode='Adaptive')

            # --- Display the chosen simulation mode ---
            if st.session_state.simulation_mode == "Fixed Timer":
                vehicle_queues = st.session_state.vehicle_queues_fixed
                controller = st.session_state.controller_fixed
                metrics = st.session_state.metrics_fixed
            else: # Adaptive
                vehicle_queues = st.session_state.vehicle_queues_adaptive
                controller = st.session_state.controller_adaptive
                metrics = st.session_state.metrics_adaptive

            st.header(f"Live Dashboard: {st.session_state.simulation_mode}")

            if st.session_state.emergency_lane:
                st.warning(f"🚨 Emergency vehicle approaching on **{st.session_state.emergency_lane}** lane! Granting priority.")

            col1, col2 = st.columns([2, 1])
            green_lane = controller.get_current_green_lane()
            remaining_time = controller.get_remaining_green_time()
            with col1:
                display_traffic_lanes(vehicle_queues, green_lane, remaining_time)
            
            with col2:
                st.subheader("Signal Timer")
                st.metric(label=f"Current Green Lane", value=green_lane)
                st.metric(label="Remaining Green Time", value=f"{int(remaining_time)}s")

                if st.session_state.simulation_mode != "Fixed Timer":
                    st.subheader("RL Agent State")
                    z_score = st.session_state.adaptive_alg.changepoint_scores.get(green_lane, 0.0)
                    st.metric(label=f"{green_lane} Changepoint Z-Score", value=f"{z_score:.2f}")

            st.header("Performance Metrics")
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Average Waiting Time", f"{metrics.get_average_waiting_time():.2f} steps")
            
            fixed_cleared = st.session_state.metrics_fixed.total_vehicles_cleared
            rl_cleared = st.session_state.metrics_adaptive.total_vehicles_cleared
            
            m2.metric("Total Cleared (Fixed)", fixed_cleared)
            m3.metric("Total Cleared (RL)", rl_cleared, delta=f"{rl_cleared - fixed_cleared}" if rl_cleared - fixed_cleared != 0 else None)
            
            m4.metric("Max Queue Length", metrics.max_queue_length)
            m5.metric("Congestion Score", f"{metrics.get_congestion_score():.2f}")

            st.session_state.step += 1
            time.sleep(1 / st.session_state.simulation_speed)
            st.rerun()

    # --- Display after simulation stops ---
    if not st.session_state.running and st.session_state.step > 0:
        st.header("Simulation Results")
        plot_metrics(st.session_state.metrics_fixed, st.session_state.metrics_adaptive, st.session_state.step)


if __name__ == "__main__":
    main()
