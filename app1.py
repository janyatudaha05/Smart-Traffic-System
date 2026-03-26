from ultralytics import YOLO
import cv2
import numpy as np
import streamlit as st
import time
 
model = YOLO("yolov8n.pt")
 
 
class TrafficSignalManager:
    def __init__(self, lane_names):
        self.min_green_duration = 5        # seconds
        self.max_green_duration = 30       # seconds
        self.vehicles_per_second = 2
        self.current_green_lane = None
        self.green_start_time = None
        self.calculated_green_time = 0
        self.lane_names = lane_names
 
        # ── Fair-rotation state ──────────────────────────────────────────────
        # Each lane gets a "debt" counter. A lane gains +1 debt every cycle it
        # stays red. When we pick the next green lane we:
        #   1. First serve any lane that has vehicles AND hasn't gone yet this round.
        #   2. Among those, pick the one with the highest vehicle count.
        #   3. If no lane has vehicles, still rotate fairly so no lane is skipped.
        self.rotation_index = 0            # round-robin pointer (for zero-traffic)
        self.pending_lanes = []            # lanes still waiting in the current round
 
    # ── Duration ────────────────────────────────────────────────────────────
    def calculate_green_duration(self, vehicle_count):
        if vehicle_count == 0:
            return self.min_green_duration
        return int(max(
            self.min_green_duration,
            min(self.max_green_duration, vehicle_count / self.vehicles_per_second)
        ))
 
    # ── Switch check ────────────────────────────────────────────────────────
    def should_switch_signal(self, current_time):
        if not self.green_start_time:
            return True
        return (current_time - self.green_start_time) >= self.calculated_green_time
 
    # ── Time remaining ──────────────────────────────────────────────────────
    def get_time_remaining(self, current_time):
        if not self.green_start_time:
            return 0
        return max(0, int(self.calculated_green_time - (current_time - self.green_start_time)))
 
    # ── Fair next-lane selector ──────────────────────────────────────────────
    def get_next_lane(self, lane_counts):
        """
        Algorithm
        ---------
        Lanes are served in rounds. Every lane gets exactly one green per round.
        Within a round the order is: highest vehicle count first, but ALL lanes
        with ≥1 vehicle are served before any zero-count lane.
 
        If the pending list is empty we start a fresh round, giving priority to
        lanes that have vehicles, then filling the rest in round-robin order.
        """
 
        # --- Rebuild pending list when the round is exhausted ----------------
        if not self.pending_lanes:
            with_vehicles = [l for l in self.lane_names if lane_counts.get(l, 0) >= 1]
            without_vehicles = [l for l in self.lane_names if lane_counts.get(l, 0) == 0]
 
            # Sort the busy lanes by count descending so higher-traffic lanes
            # go first within the round — but every lane still gets its turn.
            with_vehicles.sort(key=lambda l: lane_counts.get(l, 0), reverse=True)
 
            # Round-robin the empty lanes starting from where we left off
            # so they don't all bunch up at the end every time.
            empty_rotated = (
                without_vehicles[self.rotation_index:] +
                without_vehicles[:self.rotation_index]
            )
            if without_vehicles:
                self.rotation_index = (self.rotation_index + 1) % len(without_vehicles)
 
            self.pending_lanes = with_vehicles + empty_rotated
 
        # --- Pop the next lane -----------------------------------------------
        # Skip the lane that is currently green (it just finished)
        next_lane = self.pending_lanes.pop(0)
        if next_lane == self.current_green_lane and self.pending_lanes:
            next_lane = self.pending_lanes.pop(0)
 
        return next_lane, lane_counts.get(next_lane, 0)
 
 
# ── Vehicle Detection ────────────────────────────────────────────────────────
def detect_vehicles(frame):
    results = model(frame)
    vehicle_classes = [2, 3, 5, 7]   # car, motorbike, bus, truck
    vehicle_count = sum(
        1 for obj in results[0].boxes if int(obj.cls) in vehicle_classes
    )
    return vehicle_count, results[0].plot()
 
 
# ── Streamlit App ────────────────────────────────────────────────────────────
def main():
    st.set_page_config(page_title="Intelligent Traffic System", layout="wide")
    st.title("🚦 Intelligent Traffic Management System")
 
    # Layout
    video_cols = st.columns(4)
    info_cols  = st.columns(2)
 
    lane_videos = ["Lane_2.mp4", "Lane_1.mp4", "Lane_3.mp4", "Lane_4.mp4"]
    lane_names  = [f"Lane {i+1}" for i in range(4)]
    caps        = [cv2.VideoCapture(v) for v in lane_videos]
 
    frame_displays = [col.empty() for col in video_cols]
    signal_display = info_cols[0].empty()
    count_display  = info_cols[1].empty()
 
    traffic_manager = TrafficSignalManager(lane_names)
 
    # ── Round info sidebar ───────────────────────────────────────────────────
    with st.sidebar:
        st.subheader("⚙️ Signal Parameters")
        st.markdown(f"- **Min green:** {traffic_manager.min_green_duration}s")
        st.markdown(f"- **Max green:** {traffic_manager.max_green_duration}s")
        st.markdown(f"- **Flow rate:** {traffic_manager.vehicles_per_second} vehicles/s")
        st.markdown("---")
        st.markdown(
            "**Fair Rotation** — every lane gets green once per round. "
            "Lanes with vehicles are served first (highest count first), "
            "then idle lanes in round-robin order."
        )
 
    while True:
        current_time  = time.monotonic()
        lane_counts   = {}
        processed_frames = []
 
        # ── Process each lane ────────────────────────────────────────────────
        for i, cap in enumerate(caps):
            ret, frame = cap.read()
            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                processed_frames.append(np.zeros((480, 640, 3), dtype=np.uint8))
                lane_counts[f"Lane {i+1}"] = 0
                continue
 
            count, processed_frame = detect_vehicles(frame)
            lane_counts[f"Lane {i+1}"] = count
            processed_frames.append(processed_frame)
 
        # ── Signal switching ─────────────────────────────────────────────────
        if traffic_manager.should_switch_signal(current_time):
            next_lane, next_count = traffic_manager.get_next_lane(lane_counts)
            traffic_manager.current_green_lane    = next_lane
            traffic_manager.green_start_time      = current_time
            traffic_manager.calculated_green_time = (
                traffic_manager.calculate_green_duration(next_count)
            )
 
        # ── Update video displays ─────────────────────────────────────────────
        for i, display in enumerate(frame_displays):
            lane_name = f"Lane {i+1}"
            is_green  = lane_name == traffic_manager.current_green_lane
            signal    = "🟢" if is_green else "🔴"
 
            if is_green:
                time_left = traffic_manager.get_time_remaining(current_time)
                caption   = (
                    f"{lane_name} {signal} — "
                    f"Vehicles: {lane_counts[lane_name]} (⏱️ {time_left}s)"
                )
            else:
                caption = f"{lane_name} {signal} — Vehicles: {lane_counts[lane_name]}"
 
            display.image(processed_frames[i], caption=caption, channels="BGR")
 
        # ── Text status panels ───────────────────────────────────────────────
        status_text = "### 🚦 Traffic Signal Status\n"
        for lane, count in lane_counts.items():
            is_green = lane == traffic_manager.current_green_lane
            signal   = "🟢" if is_green else "🔴"
            if is_green:
                time_left = traffic_manager.get_time_remaining(current_time)
                status_text += (
                    f"**{lane}:** {signal} ({count} vehicles) ⏱️ {time_left}s remaining\n\n"
                )
            else:
                status_text += f"**{lane}:** {signal} ({count} vehicles)\n\n"
        signal_display.markdown(status_text)
 
        count_text = "### 📊 Vehicle Counts\n"
        for lane, count in lane_counts.items():
            bar = "█" * min(count, 20)  # simple ASCII bar (capped at 20)
            count_text += f"**{lane}:** {count} vehicles  `{bar}`\n\n"
        count_display.markdown(count_text)
 
        time.sleep(1 / 30)
 
 
if __name__ == "__main__":
    main()