import sys
import time
import csv
import openzen
import numpy as np
from scipy.signal import find_peaks
import pyqtgraph as pg
from PyQt6 import QtWidgets, QtCore

# ==========================================
# SET PYQTGRAPH GLOBAL COLORS 
# ==========================================
pg.setConfigOption('background', 'w')  
pg.setConfigOption('foreground', 'k')  

# Initialize the PyQt Application ONCE for the entire script
app = QtWidgets.QApplication(sys.argv)

# ==========================================
# 1. OPENZEN SETUP & DISCOVERY
# ==========================================
openzen.set_log_level(openzen.ZenLogLevel.Warning)
error, client = openzen.make_client()
if not error == openzen.ZenError.NoError:
    print("Error initializing OpenZen")
    sys.exit(1)

found_sensors = []
print("Searching for sensors (Press Ctrl+C to stop)...")
client.list_sensors_async()

try:
    while True:
        event = client.poll_next_event()
        if event is not None and event.event_type == openzen.ZenEventType.SensorFound:
            s = event.data.sensor_found
            if s not in found_sensors:
                found_sensors.append(s)
                print(f"{len(found_sensors)-1}: Found {s.name} (Serial: {s.serial_number})")
        time.sleep(0.1) 
except KeyboardInterrupt:
    print(f"\nStopped searching. Found {len(found_sensors)} sensor(s).")

if not found_sensors:
    print("No sensors found.")
    sys.exit(1)

# ==========================================
# 2. USER SELECTION & CONNECTION
# ==========================================
print("\nSelect sensors to connect:")
print("Enter numbers separated by spaces (e.g., 0 1) or type 'all':")
choice = input("> ").lower()

selected_sensors = []
if choice == 'all':
    selected_sensors = found_sensors
else:
    indices = [int(i) for i in choice.split()]
    for i in indices:
        if 0 <= i < len(found_sensors):
            selected_sensors.append(found_sensors[i])

print("\nConnecting to selected sensors...")
connected_imus = []
for s in selected_sensors:
    print(f"Connecting to {s.name}...")
    time.sleep(1.0) 
    error, imu = client.obtain_sensor(s)
    if error == openzen.ZenError.NoError:
        connected_imus.append({'imu': imu, 'name': s.name})
        print(f"Successfully connected to {s.name}!")

if not connected_imus:
    print("No sensors were connected.")
    sys.exit(1)

# ==========================================
# 3. THE TRIAL CONTINUOUS LOOP
# ==========================================
trial_count = 1

class StaticIMUPlot(QtWidgets.QMainWindow):
    def __init__(self, t, ax, ay, az, gx, gy, gz, t_tr, ay_tr, steps, first_leg, labels, trial_num, metrics):
        super().__init__()
        self.setWindowTitle(f"TRIAL {trial_num} | Total Steps: {steps}")
        self.resize(1100, 950) 
        
        self.layout_widget = pg.GraphicsLayoutWidget()
        self.layout_widget.setBackground('w') 
        self.setCentralWidget(self.layout_widget)
        
        line_width = 4
        
        # Format a clean, multi-line HTML title to display the new metrics
        title_html = (
            f"<div style='text-align: center;'>"
            f"<span style='font-size: 14pt; color: black; font-weight: bold;'>"
            f"TRIAL {trial_num} | Total Steps: {steps} (L: {metrics['L_steps']}, R: {metrics['R_steps']}) | "
            f"Cadence: {metrics['cadence']:.1f} SPM</span><br>"
            f"<span style='font-size: 11pt; color: #444444;'>"
            f"Avg L&rarr;L: {metrics['avg_ll']:.3f}s | Avg R&rarr;R: {metrics['avg_rr']:.3f}s | "
            f"Avg L&rarr;R: {metrics['avg_lr']:.3f}s | Avg R&rarr;L: {metrics['avg_rl']:.3f}s"
            f"</span></div>"
        )
        
        # --- Graph 1: Accelerometer ---
        self.accel_plot = self.layout_widget.addPlot(title=title_html)
        self.accel_plot.addLegend()
        self.accel_plot.showGrid(x=True, y=True, alpha=0.3)
        
        self.accel_plot.plot(t, ax, pen=pg.mkPen(color='r', width=line_width), name="Accel X")
        self.accel_plot.plot(t, ay, pen=pg.mkPen(color='g', width=line_width), name="Accel Y")
        self.accel_plot.plot(t, az, pen=pg.mkPen(color='b', width=line_width), name="Accel Z")
        
        self.accel_plot.plot(t_tr, ay_tr, pen=None, symbol='o', symbolSize=10, symbolPen='k', symbolBrush='g', name="Steps")
        
        for i in range(len(t_tr)):
            text = pg.TextItem(labels[i], anchor=(0.5, 1.5), color='k')
            text.setPos(t_tr[i], ay_tr[i])
            self.accel_plot.addItem(text)
        
        self.layout_widget.nextRow()
        
        # --- Graph 2: Gyroscope X ---
        self.gyro_x_plot = self.layout_widget.addPlot(title="Angular Velocity X")
        self.gyro_x_plot.showGrid(x=True, y=True, alpha=0.3)
        self.gyro_x_plot.setXLink(self.accel_plot) 
        self.gyro_x_plot.plot(t, gx, pen=pg.mkPen(color='c', width=line_width), name="Gyro X")
        
        self.layout_widget.nextRow()

        # --- Graph 3: Gyroscope Y ---
        self.gyro_y_plot = self.layout_widget.addPlot(title="Angular Velocity Y")
        self.gyro_y_plot.showGrid(x=True, y=True, alpha=0.3)
        self.gyro_y_plot.setXLink(self.accel_plot)
        self.gyro_y_plot.plot(t, gy, pen=pg.mkPen(color='m', width=line_width), name="Gyro Y")

        self.layout_widget.nextRow()

        # --- Graph 4: Gyroscope Z ---
        self.gyro_z_plot = self.layout_widget.addPlot(title="Angular Velocity Z")
        self.gyro_z_plot.showGrid(x=True, y=True, alpha=0.3)
        self.gyro_z_plot.setXLink(self.accel_plot)
        self.gyro_z_plot.plot(t, gz, pen=pg.mkPen(color='#CC9900', width=line_width), name="Gyro Z")

# Keep looping until the user types 'q'
while True:
    print("\n" + "="*50)
    user_input = input(f">>> PRESS ENTER TO START TRIAL {trial_count} (or type 'q' to quit) <<< ")
    if user_input.lower() == 'q':
        break

    print("Clearing old buffer data...")
    while client.poll_next_event() is not None:
        pass
    time.sleep(0.5) 
    while client.poll_next_event() is not None:
        pass

    time_data, ax_data, ay_data, az_data = [], [], [], []
    gx_data, gy_data, gz_data = [], [], []

    print("\n" + "="*50)
    print(f"LOGGING TRIAL {trial_count} NOW!")
    print(">>> PRESS Ctrl+C TO STOP RECORDING AND VIEW GRAPHS <<<")
    print("="*50 + "\n")

    csv_filename = f'gait_data_trial_{trial_count}.csv'
    csv_file = open(csv_filename, 'w', newline='')
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(['sensor_name', 'timestamp', 'ax', 'ay', 'az', 'gx', 'gy', 'gz', 'mx', 'my', 'mz'])

    try:
        while True:
            event = client.poll_next_event()
            if event is not None and event.event_type == openzen.ZenEventType.ImuData:
                for entry in connected_imus:
                    if event.sensor == entry['imu'].sensor:
                        d = event.data.imu_data
                        
                        csv_writer.writerow([entry['name']] + [d.timestamp] + list(d.a) + list(d.g1) + list(d.b))
                        
                        if entry == connected_imus[0]: 
                            time_data.append(d.timestamp)
                            ax_data.append(d.a[0])
                            ay_data.append(d.a[1])
                            az_data.append(d.a[2])
                            gx_data.append(d.g1[0])
                            gy_data.append(d.g1[1])
                            gz_data.append(d.g1[2])

    except KeyboardInterrupt:
        print(f"\nRecording stopped. Saving CSV as '{csv_filename}'...")

    csv_file.close()

    # ==========================================
    # 5. DATA PROCESSING & ADVANCED METRICS
    # ==========================================
    total_steps = 0
    first_leg_str = "Unknown"
    step_labels = []
    
    # Initialize metric variables
    metrics = {
        'L_steps': 0, 'R_steps': 0, 
        'avg_ll': 0.0, 'avg_rr': 0.0, 
        'avg_lr': 0.0, 'avg_rl': 0.0, 
        'cadence': 0.0
    }

    if time_data:
        ay_np = np.array(ay_data)
        gz_np = np.array(gz_data)
        
        trough_indices, _ = find_peaks(-ay_np, prominence=0.2, distance=35, height=1.05)
        
        t_troughs = [time_data[i] for i in trough_indices]
        ay_troughs = [ay_data[i] for i in trough_indices]
        
        total_steps = len(trough_indices)
        
        if total_steps > 0:
            first_step_idx = trough_indices[0]
            window_end = min(first_step_idx + 10, len(gz_np))
            gz_window = gz_np[0:window_end]
            
            max_gz = np.max(gz_window)
            min_gz = np.min(gz_window)
            
            if abs(min_gz) > abs(max_gz):
                first_leg_str = "Left"
                current_leg = "L"
            else:
                first_leg_str = "Right"
                current_leg = "R"
                
            # Build Step Data Tuples: (Timestamp, Leg)
            step_data = []
            for i in range(total_steps):
                step_labels.append(f"{i+1}({current_leg})")
                step_data.append((t_troughs[i], current_leg))
                
                if current_leg == "L":
                    metrics['L_steps'] += 1
                else:
                    metrics['R_steps'] += 1
                    
                current_leg = "R" if current_leg == "L" else "L"

            # Calculate Step/Stride Intervals
            lr_intervals, rl_intervals = [], []
            ll_intervals, rr_intervals = [], []
            
            # Step Times (L->R and R->L)
            for i in range(total_steps - 1):
                t1, leg1 = step_data[i]
                t2, leg2 = step_data[i+1]
                delta = t2 - t1
                
                if leg1 == 'L' and leg2 == 'R':
                    lr_intervals.append(delta)
                elif leg1 == 'R' and leg2 == 'L':
                    rl_intervals.append(delta)
            
            # Stride Times (L->L and R->R)
            for i in range(total_steps - 2):
                t1, leg1 = step_data[i]
                t3, leg3 = step_data[i+2]
                delta = t3 - t1
                
                if leg1 == 'L' and leg3 == 'L':
                    ll_intervals.append(delta)
                elif leg1 == 'R' and leg3 == 'R':
                    rr_intervals.append(delta)
                    
            metrics['avg_lr'] = np.mean(lr_intervals) if lr_intervals else 0.0
            metrics['avg_rl'] = np.mean(rl_intervals) if rl_intervals else 0.0
            metrics['avg_ll'] = np.mean(ll_intervals) if ll_intervals else 0.0
            metrics['avg_rr'] = np.mean(rr_intervals) if rr_intervals else 0.0

            # Cadence (Steps per Minute) - EXCLUDING THE LAST STEP
            if total_steps > 2:
                # Calculate total time from the first step to the second-to-last step
                total_duration = step_data[-2][0] - step_data[0][0]
                # Since we drop the last step, we calculate (total_steps - 2) intervals
                metrics['cadence'] = ((total_steps - 2) / total_duration) * 60.0
            elif total_steps == 2:
                # Fallback if a trial only captures exactly 2 steps
                total_duration = step_data[-1][0] - step_data[0][0]
                metrics['cadence'] = (1 / total_duration) * 60.0

        # Print to console for easy reading
        print("\n--- GAIT ANALYSIS METRICS ---")
        print(f"Total Steps: {total_steps} (Left: {metrics['L_steps']}, Right: {metrics['R_steps']})")
        print(f"Cadence:     {metrics['cadence']:.1f} SPM")
        print(f"Avg L->L:    {metrics['avg_ll']:.3f} s")
        print(f"Avg R->R:    {metrics['avg_rr']:.3f} s")
        print(f"Avg L->R:    {metrics['avg_lr']:.3f} s")
        print(f"Avg R->L:    {metrics['avg_rl']:.3f} s")
        print("-----------------------------\n")

        # Open the Plot GUI
        window = StaticIMUPlot(
            time_data, ax_data, ay_data, az_data, 
            gx_data, gy_data, gz_data, 
            t_troughs, ay_troughs, 
            total_steps, first_leg_str, step_labels, trial_count, metrics
        )
        window.show()
        print("Close the graph window to start the next trial...")
        app.exec() 
    else:
        print("No data was recorded.")
        
    trial_count += 1

print("\nDisconnecting sensors and exiting...")
client.close()
sys.exit(0)
