import sys
import os
import csv
import time
import shutil
import openzen
import numpy as np
import pandas as pd
from scipy.signal import find_peaks, butter, filtfilt

from PyQt6 import QtWidgets, QtCore, QtGui
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

# ==========================================
# --- CONFIGURATION ---
# ==========================================
CUTOFF_FREQ = 6.0  
SAMPLING_RATE = 100.0 
OUTPUT_CSV = 'stride_results.csv' 
RAW_DATA_CSV = 'gait_data.csv'

def lowpass_filter(data, cutoff, fs, order=4):
    """Removes high-frequency shaking noise"""
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    return filtfilt(b, a, data)

# ==========================================
# --- CUSTOM SENSOR SELECTION DIALOG ---
# ==========================================
class SensorSelectionDialog(QtWidgets.QDialog):
    def __init__(self, sensor_names, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Assign LPMS Sensors")
        self.setMinimumWidth(300)
        layout = QtWidgets.QFormLayout(self)
        
        self.cb_left = QtWidgets.QComboBox()
        self.cb_left.addItems(sensor_names)
        
        self.cb_right = QtWidgets.QComboBox()
        self.cb_right.addItems(sensor_names)
        
        if len(sensor_names) > 1:
            self.cb_right.setCurrentIndex(1)
            
        layout.addRow("Left Leg Sensor:", self.cb_left)
        layout.addRow("Right Leg Sensor:", self.cb_right)
        
        self.btn_box = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        self.btn_box.accepted.connect(self.validate_and_accept)
        self.btn_box.rejected.connect(self.reject)
        layout.addWidget(self.btn_box)

    def validate_and_accept(self):
        if self.cb_left.currentText() == self.cb_right.currentText():
            QtWidgets.QMessageBox.warning(self, "Selection Error", "Please select different sensors for the left and right legs.")
            return
        self.accept()
        
    def get_selection(self):
        return self.cb_left.currentText(), self.cb_right.currentText()

# ==========================================
# --- SENSOR WORKER THREAD ---
# ==========================================
class SensorWorker(QtCore.QThread):
    status_signal = QtCore.pyqtSignal(str)
    scan_finished_signal = QtCore.pyqtSignal(list)
    connected_signal = QtCore.pyqtSignal(bool, list)
    disconnected_signal = QtCore.pyqtSignal()
    finished_trial_signal = QtCore.pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.is_recording = False
        self.is_running = True
        self.action = None 
        self.client = None
        self.connected_imus = []
        self._found_sensors = {}
        self.selected_sensor_names = []

    def start_logging(self):
        self.is_recording = True

    def stop_logging(self):
        self.is_recording = False

    def run(self):
        while self.is_running:
            if self.is_recording:
                self._do_record()
            elif self.action == 'scan':
                self._do_scan()
                self.action = None
            elif self.action == 'connect':
                self._do_connect()
                self.action = None
            elif self.action == 'disconnect':
                self._do_disconnect()
                self.action = None
            else:
                time.sleep(0.1)

    def _do_scan(self):
        self.status_signal.emit("Initializing OpenZen...")
        openzen.set_log_level(openzen.ZenLogLevel.Warning)
        
        if not self.client:
            error, self.client = openzen.make_client()
            if error != openzen.ZenError.NoError:
                self.status_signal.emit("Error initializing OpenZen.")
                self.scan_finished_signal.emit([])
                return

        self.status_signal.emit("Searching for LPMS Bluetooth sensors (~12 seconds)...")
        self.client.list_sensors_async()
        
        self._found_sensors = {}
        start_time = time.time()
        
        while time.time() - start_time < 12.0: 
            event = self.client.poll_next_event()
            if event is not None and event.event_type == openzen.ZenEventType.SensorFound:
                s = event.data.sensor_found
                self._found_sensors[s.name] = s
            time.sleep(0.1) 
            
        self.scan_finished_signal.emit(list(self._found_sensors.keys()))

    def _do_connect(self):
        self.status_signal.emit(f"Connecting to selected sensors...")
        self.connected_imus = []
        
        for name in self.selected_sensor_names:
            if name in self._found_sensors:
                time.sleep(0.2)
                desc = self._found_sensors[name]
                error, imu = self.client.obtain_sensor(desc)
                if error == openzen.ZenError.NoError:
                    self.connected_imus.append({'imu': imu, 'name': name})

        if len(self.connected_imus) > 0:
            self.connected_signal.emit(True, [imu['name'] for imu in self.connected_imus])
        else:
            self.status_signal.emit("Failed to establish connection with selected sensors.")
            self.connected_signal.emit(False, [])

    def _do_disconnect(self):
        if self.client:
            self.client.close()
            self.client = None
        self.connected_imus = []
        self._found_sensors = {}
        self.selected_sensor_names = []
        self.status_signal.emit("Sensors disconnected.")
        self.disconnected_signal.emit()

    def _do_record(self):
        while self.client.poll_next_event() is not None:
            pass

        with open(RAW_DATA_CSV, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(['sensor_name', 'timestamp', 'ax', 'ay', 'az', 'gx', 'gy', 'gz', 'mx', 'my', 'mz'])

            while self.is_recording and self.is_running:
                zenEvent = self.client.wait_for_next_event()
                for entry in self.connected_imus:
                    imu = entry['imu']
                    if zenEvent.event_type == openzen.ZenEventType.ImuData and zenEvent.sensor == imu.sensor:
                        d = zenEvent.data.imu_data
                        row = [entry['name']] + [d.timestamp] + list(d.a) + list(d.g1) + list(d.b)
                        writer.writerow(row)

        self.finished_trial_signal.emit(RAW_DATA_CSV)

    def stop_thread(self):
        self.is_running = False
        self.is_recording = False
        if self.client:
            self.client.close()

# ==========================================
# --- EMBEDDED MATPLOTLIB CANVAS ---
# ==========================================
class MplCanvas(FigureCanvas):
    def __init__(self, parent=None, width=12, height=10, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        super().__init__(self.fig)
        self.setParent(parent)

# ==========================================
# --- MAIN PYQT6 USER INTERFACE ---
# ==========================================
class GaitAnalysisApp(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Biomechanical Gait Analysis System")
        self.resize(1400, 950)

        # Smart Trial Counter & Clean Saved Data
        self.trial_counter = 1
        if os.path.exists(OUTPUT_CSV) and os.path.getsize(OUTPUT_CSV) > 0:
            try:
                existing_df = pd.read_csv(OUTPUT_CSV)
                existing_df = existing_df.loc[:, ~existing_df.columns.str.contains('^Unnamed')]
                existing_df.to_csv(OUTPUT_CSV, index=False)
                if not existing_df.empty and 'Test Number' in existing_df.columns:
                    self.trial_counter = int(existing_df['Test Number'].max()) + 1
            except Exception:
                pass

        self.current_trial_data = {}
        self.left_sensor_name = ""
        self.right_sensor_name = ""

        self.sensor_thread = SensorWorker()
        self.sensor_thread.status_signal.connect(self.update_status)
        self.sensor_thread.scan_finished_signal.connect(self.on_scan_finished)
        self.sensor_thread.connected_signal.connect(self.on_sensors_connected)
        self.sensor_thread.disconnected_signal.connect(self.on_sensors_disconnected)
        self.sensor_thread.finished_trial_signal.connect(self.process_trial_data)
        
        self.sensor_thread.start()
        self.init_ui()

    def init_ui(self):
        main_widget = QtWidgets.QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QtWidgets.QHBoxLayout(main_widget)

        # ------------------------------------------
        # LEFT PANEL: Controls & Metrics Dashboard
        # ------------------------------------------
        left_panel = QtWidgets.QWidget()
        left_layout = QtWidgets.QVBoxLayout(left_panel)
        left_panel.setFixedWidth(400)

        # 1. Connection & Status Box
        status_group = QtWidgets.QGroupBox("Sensor Connection")
        status_box = QtWidgets.QVBoxLayout(status_group)
        self.lbl_status = QtWidgets.QLabel("Status: Disconnected")
        self.lbl_status.setWordWrap(True)
        
        btn_layout = QtWidgets.QHBoxLayout()
        self.btn_connect = QtWidgets.QPushButton("Scan & Connect")
        self.btn_connect.clicked.connect(self.start_sensor_scan)
        
        self.btn_disconnect = QtWidgets.QPushButton("Disconnect")
        self.btn_disconnect.setEnabled(False)
        self.btn_disconnect.clicked.connect(self.disconnect_sensors)
        
        btn_layout.addWidget(self.btn_connect)
        btn_layout.addWidget(self.btn_disconnect)
        
        status_box.addWidget(self.lbl_status)
        status_box.addLayout(btn_layout)
        left_layout.addWidget(status_group)

        # 2. Recording Controls
        rec_group = QtWidgets.QGroupBox("Trial Control")
        rec_box = QtWidgets.QVBoxLayout(rec_group)
        
        self.lbl_trial = QtWidgets.QLabel(f"<b>Current Trial: {self.trial_counter}</b>")
        self.btn_start = QtWidgets.QPushButton("Start Logging Trial")
        self.btn_start.setEnabled(False)
        self.btn_start.setStyleSheet("background-color: #2eb85c; color: white; font-weight: bold; padding: 8px;")
        self.btn_start.clicked.connect(self.start_logging)

        self.btn_stop = QtWidgets.QPushButton("Stop & Analyze")
        self.btn_stop.setEnabled(False)
        self.btn_stop.setStyleSheet("background-color: #e55353; color: white; font-weight: bold; padding: 8px;")
        self.btn_stop.clicked.connect(self.stop_logging)

        rec_box.addWidget(self.lbl_trial)
        rec_box.addWidget(self.btn_start)
        rec_box.addWidget(self.btn_stop)
        left_layout.addWidget(rec_group)

        # 3. Manual Stopwatch Inputs
        manual_group = QtWidgets.QGroupBox("Manual Measurements")
        manual_box = QtWidgets.QFormLayout(manual_group)

        self.input_distance = QtWidgets.QLineEdit("5.0")
        self.input_left_time = QtWidgets.QLineEdit("0.0")
        self.input_right_time = QtWidgets.QLineEdit("0.0")
        self.input_total_time = QtWidgets.QLineEdit("0.0")

        manual_box.addRow("Distance (m):", self.input_distance)
        manual_box.addRow("Left Leg Time (s):", self.input_left_time)
        manual_box.addRow("Right Leg Time (s):", self.input_right_time)
        manual_box.addRow("Total Walk Time (s):", self.input_total_time)
        left_layout.addWidget(manual_group)

        # 4. Computed Results Summary Widget
        results_group = QtWidgets.QGroupBox("Calculated Gait Metrics")
        results_box = QtWidgets.QFormLayout(results_group)

        self.res_steps = QtWidgets.QLabel("-")
        self.res_cadence = QtWidgets.QLabel("-")
        self.res_speed = QtWidgets.QLabel("-")
        self.res_idle_diff = QtWidgets.QLabel("-")
        self.res_lr = QtWidgets.QLabel("-")
        self.res_rl = QtWidgets.QLabel("-")

        results_box.addRow("Total Steps:", self.res_steps)
        results_box.addRow("Cadence (SPM):", self.res_cadence)
        results_box.addRow("Walking Speed (m/s):", self.res_speed)
        results_box.addRow("Idle Diff (ms):", self.res_idle_diff)
        results_box.addRow("L -> R Step Time:", self.res_lr)
        results_box.addRow("R -> L Step Time:", self.res_rl)
        left_layout.addWidget(results_group)

        # 5. Data Management
        action_group = QtWidgets.QGroupBox("Data Management")
        action_box = QtWidgets.QVBoxLayout(action_group)

        self.btn_save = QtWidgets.QPushButton("Save Metrics & Clear")
        self.btn_save.setEnabled(False)
        self.btn_save.setStyleSheet("background-color: #321fdb; color: white; font-weight: bold; padding: 6px;")
        self.btn_save.clicked.connect(self.save_metrics_to_csv)

        self.btn_unsave = QtWidgets.QPushButton("Undo Last Save & Clear")
        self.btn_unsave.setStyleSheet("background-color: #f9b115; color: black; font-weight: bold; padding: 6px;")
        self.btn_unsave.clicked.connect(self.undo_last_save)

        action_box.addWidget(self.btn_save)
        action_box.addWidget(self.btn_unsave)
        left_layout.addWidget(action_group)

        left_layout.addStretch()
        main_layout.addWidget(left_panel)

        # ------------------------------------------
        # RIGHT PANEL: Embedded Matplotlib Plot Canvas
        # ------------------------------------------
        right_panel = QtWidgets.QWidget()
        right_layout = QtWidgets.QVBoxLayout(right_panel)

        self.canvas = MplCanvas(self, width=12, height=10, dpi=100)
        right_layout.addWidget(self.canvas)
        main_layout.addWidget(right_panel)

    # ==========================================
    # --- HANDLERS & LOGIC ---
    # ==========================================
    def update_status(self, message):
        self.lbl_status.setText(f"Status: {message}")

    def start_sensor_scan(self):
        self.btn_connect.setEnabled(False)
        self.sensor_thread.action = 'scan'

    def disconnect_sensors(self):
        self.btn_disconnect.setEnabled(False)
        self.btn_start.setEnabled(False)
        self.sensor_thread.action = 'disconnect'

    def on_scan_finished(self, sensor_names):
        if not sensor_names:
            self.update_status("Scan complete. No sensors found. Check Bluetooth.")
            self.btn_connect.setEnabled(True)
            return

        dialog = SensorSelectionDialog(sensor_names, self)
        if dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            self.left_sensor_name, self.right_sensor_name = dialog.get_selection()
            self.sensor_thread.selected_sensor_names = [self.left_sensor_name, self.right_sensor_name]
            self.sensor_thread.action = 'connect'
        else:
            self.update_status("Sensor assignment cancelled.")
            self.btn_connect.setEnabled(True)

    def on_sensors_connected(self, success, connected_names):
        if success:
            self.btn_start.setEnabled(True)
            self.btn_disconnect.setEnabled(True)
            self.btn_connect.setText("Connected")
            self.update_status(f"Connected: Left[{self.left_sensor_name}] | Right[{self.right_sensor_name}]")
        else:
            self.btn_connect.setEnabled(True)
            self.update_status("Connection process failed.")
            
    def on_sensors_disconnected(self):
        self.btn_connect.setEnabled(True)
        self.btn_connect.setText("Scan & Connect")
        self.left_sensor_name = ""
        self.right_sensor_name = ""

    def start_logging(self):
        self.btn_start.setEnabled(False)
        self.btn_disconnect.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.btn_save.setEnabled(False)
        self.sensor_thread.start_logging()
        self.update_status("Logging live data... Perform synchronized first step!")

    def stop_logging(self):
        self.btn_stop.setEnabled(False)
        self.sensor_thread.stop_logging()
        self.update_status("Recording stopped. Processing signal data...")

    def trigger_next_trial(self):
        self.canvas.fig.clear()
        self.canvas.draw()
        
        self.res_steps.setText("-")
        self.res_cadence.setText("-")
        self.res_speed.setText("-")
        self.res_idle_diff.setText("-")
        self.res_lr.setText("-")
        self.res_rl.setText("-")
        
        self.btn_save.setEnabled(False)
        self.current_trial_data = {}
        
        self.btn_start.setEnabled(True)
        self.btn_disconnect.setEnabled(True)
        self.update_status(f"Ready for Trial {self.trial_counter}. Press 'Start Logging Trial' when ready.")

    def undo_last_save(self):
        if os.path.exists(OUTPUT_CSV) and os.path.getsize(OUTPUT_CSV) > 0:
            try:
                df = pd.read_csv(OUTPUT_CSV)
                df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
                if not df.empty:
                    df = df.iloc[:-1]
                    
                    try:
                        df.to_csv(OUTPUT_CSV, index=False)
                    except PermissionError:
                        self.update_status("Error: 'stride_results.csv' is open in Excel! Please close the file and try again.")
                        return
                    
                    if self.trial_counter > 1:
                        self.trial_counter -= 1
                        
                        # Delete the raw data CSV associated with the undone trial
                        raw_filename = f"raw_data_trial_{self.trial_counter}.csv"
                        if os.path.exists(raw_filename):
                            try:
                                os.remove(raw_filename)
                            except OSError:
                                pass
                                
                    self.lbl_trial.setText(f"<b>Current Trial: {self.trial_counter}</b>")
                    self.trigger_next_trial()
                    self.update_status("Last save successfully undone.")
                else:
                    self.update_status("CSV is already empty. Nothing to undo.")
            except Exception as e:
                self.update_status(f"Error undoing save: {e}")
        else:
            self.update_status("No saved data found to undo.")

    def save_metrics_to_csv(self):
        if not self.current_trial_data:
            return

        try:
            m_left_time = float(self.input_left_time.text())
            m_right_time = float(self.input_right_time.text())
            m_total_time = float(self.input_total_time.text())
            walk_distance = float(self.input_distance.text())
        except ValueError:
            m_left_time, m_right_time, m_total_time, walk_distance = 0.0, 0.0, 0.0, 5.0

        l_steps = self.current_trial_data['Left Leg Steps']
        r_steps = self.current_trial_data['Right Leg Steps']

        calc_left_stride = m_left_time / (l_steps - 1) if l_steps > 1 else 0.0
        calc_right_stride = m_right_time / (r_steps - 1) if r_steps > 1 else 0.0
        calc_stopwatch_speed = walk_distance / m_total_time if m_total_time > 0 else 0.0

        row_data = {
            'Test Number': [self.trial_counter],
            'Distance (m)': [walk_distance],
            'Left Leg Steps': [self.current_trial_data['Left Leg Steps']],
            'Left Leg Stride Time': [self.current_trial_data['Left Leg Stride Time']],
            'Left Leg Stopwatch Time': [round(calc_left_stride, 3)],
            'Right Leg Steps': [self.current_trial_data['Right Leg Steps']],
            'Right Leg Stride Time': [self.current_trial_data['Right Leg Stride Time']],
            'Right Leg Stopwatch Time': [round(calc_right_stride, 3)],
            'total step': [self.current_trial_data['total step']],
            'L->R': [self.current_trial_data['L->R']],
            'R->L': [self.current_trial_data['R->L']],
            'Cadence': [self.current_trial_data['Cadence']],
            'Speed (m/s)': [self.current_trial_data['Speed (m/s)']],
            'Stopwatch Speed (m/s)': [round(calc_stopwatch_speed, 2)]
        }

        new_row_df = pd.DataFrame(row_data)

        if os.path.exists(OUTPUT_CSV) and os.path.getsize(OUTPUT_CSV) > 0:
            try:
                df_existing = pd.read_csv(OUTPUT_CSV)
                df_existing = df_existing.loc[:, ~df_existing.columns.str.contains('^Unnamed')]
                combined_df = pd.concat([df_existing, new_row_df], ignore_index=True)
            except Exception:
                combined_df = new_row_df
        else:
            combined_df = new_row_df

        combined_df = combined_df.loc[:, ~combined_df.columns.str.contains('^Unnamed')]
        
        try:
            # Save the processed metrics
            combined_df.to_csv(OUTPUT_CSV, index=False)
            
            # Save a distinct copy of the raw accelerometer, gyro, and magnetometer data
            if os.path.exists(RAW_DATA_CSV):
                raw_filename = f"raw_data_trial_{self.trial_counter}.csv"
                shutil.copy(RAW_DATA_CSV, raw_filename)
                
        except PermissionError:
            self.update_status("Error: 'stride_results.csv' is open in Excel! Please close the file and try saving again.")
            return
        except Exception as e:
            self.update_status(f"Error writing file: {e}")
            return
        
        self.trial_counter += 1
        self.lbl_trial.setText(f"<b>Current Trial: {self.trial_counter}</b>")
        self.trigger_next_trial()

    def process_trial_data(self, csv_filepath):
        try:
            df = pd.read_csv(csv_filepath)
        except Exception as e:
            self.update_status(f"Error loading CSV: {e}")
            self.btn_start.setEnabled(True)
            self.btn_disconnect.setEnabled(True)
            return

        if df.empty or len(df) < 10:
            self.update_status("Insufficient data logged. Try again.")
            self.btn_start.setEnabled(True)
            self.btn_disconnect.setEnabled(True)
            return

        try:
            walk_distance = float(self.input_distance.text())
        except ValueError:
            walk_distance = 5.0

        self.canvas.fig.clear()
        
        plot_sensors = [self.left_sensor_name, self.right_sensor_name]
        axes = self.canvas.fig.subplots(3, len(plot_sensors), sharex=True, squeeze=False)

        all_heel_strikes = []
        idle_times = {}
        trial_results = {'Left Leg Steps': 0, 'Right Leg Steps': 0, 'Left Leg Stride Time': 0.0, 'Right Leg Stride Time': 0.0}

        for col_idx, sensor_name in enumerate(plot_sensors):
            if sensor_name not in df['sensor_name'].values:
                continue
                
            sensor_data = df[df['sensor_name'] == sensor_name].copy()
            time_arr = sensor_data['timestamp'] - sensor_data['timestamp'].iloc[0]

            az_f = lowpass_filter(sensor_data['az'].values, CUTOFF_FREQ, SAMPLING_RATE)
            ax_f = lowpass_filter(sensor_data['ax'].values, CUTOFF_FREQ, SAMPLING_RATE)
            ay_f = lowpass_filter(sensor_data['ay'].values, CUTOFF_FREQ, SAMPLING_RATE)
            gx_f = lowpass_filter(sensor_data['gx'].values, CUTOFF_FREQ, SAMPLING_RATE)
            gy_f = lowpass_filter(sensor_data['gy'].values, CUTOFF_FREQ, SAMPLING_RATE)
            gz_f = lowpass_filter(sensor_data['gz'].values, CUTOFF_FREQ, SAMPLING_RATE)
            mx_f = lowpass_filter(sensor_data['mx'].values, CUTOFF_FREQ, SAMPLING_RATE)
            my_f = lowpass_filter(sensor_data['my'].values, CUTOFF_FREQ, SAMPLING_RATE)
            mz_f = lowpass_filter(sensor_data['mz'].values, CUTOFF_FREQ, SAMPLING_RATE)

            gz_threshold = gz_f.max() * 0.20 
            gz_crests, _ = find_peaks(gz_f, height=gz_threshold, distance=25, prominence=0.3)

            sync_idx = None
            if len(gz_crests) > 0:
                sync_idx = gz_crests[0]
                idle_duration = sensor_data['timestamp'].iloc[sync_idx] - sensor_data['timestamp'].iloc[0]
                idle_times[sensor_name] = idle_duration
                time_arr = time_arr - time_arr.iloc[sync_idx]
                remaining_gz_crests = [c for c in gz_crests if time_arr.iloc[c] > 0.6]
            else:
                remaining_gz_crests = []
                idle_times[sensor_name] = 0.0

            rescued_hs_points = []
            for gz_c in remaining_gz_crests:
                zero_cross_idx = None
                for i in range(gz_c, min(len(gz_f), gz_c + 100)): 
                    if gz_f[i] <= 0: 
                        zero_cross_idx = i
                        break
                        
                if zero_cross_idx is not None:
                    search_start = max(0, zero_cross_idx - 15)
                    search_end = min(len(ax_f), zero_cross_idx + 15)
                    if search_start < search_end:
                        relative_min_idx = np.argmin(ax_f[search_start:search_end])
                        true_hs = search_start + relative_min_idx
                        rescued_hs_points.append(true_hs)

            valid_hs_points = []
            for p in sorted(rescued_hs_points):
                if not valid_hs_points or (p - valid_hs_points[-1]) >= 30:
                    valid_hs_points.append(p)
            valid_hs_points = np.array(valid_hs_points).astype(int)

            hs_times = time_arr.iloc[valid_hs_points].values
            
            foot_tag = 'L' if sensor_name == self.left_sensor_name else 'R'
            for t_val in hs_times:
                all_heel_strikes.append((t_val, foot_tag))

            step_count = len(valid_hs_points)
            avg_interval = np.mean(np.diff(hs_times)) if step_count > 1 else 0.0

            if sensor_name == self.left_sensor_name:
                trial_results['Left Leg Steps'] = step_count
                trial_results['Left Leg Stride Time'] = avg_interval
            elif sensor_name == self.right_sensor_name:
                trial_results['Right Leg Steps'] = step_count
                trial_results['Right Leg Stride Time'] = avg_interval

            # ROW 0: Accelerometer
            axes[0, col_idx].plot(time_arr, ax_f, label="X", color='red', alpha=0.8) 
            axes[0, col_idx].plot(time_arr, ay_f, label="Y", color='green', alpha=0.5)
            axes[0, col_idx].plot(time_arr, az_f, label="Z", color='blue', alpha=0.5)
            if len(valid_hs_points) > 0:
                axes[0, col_idx].plot(time_arr.iloc[valid_hs_points], ax_f[valid_hs_points], "x", color='black', markersize=8, mew=2)
            
            axes[0, col_idx].set_title(f"{'Left' if col_idx == 0 else 'Right'} Leg: {sensor_name}\n(Steps: {step_count})", fontsize=10, fontweight='bold')
            axes[0, col_idx].grid(True, linestyle='--')

            # ROW 1: Gyroscope
            axes[1, col_idx].plot(time_arr, gx_f, color='red', alpha=0.5)
            axes[1, col_idx].plot(time_arr, gy_f, color='green', alpha=0.5)
            axes[1, col_idx].plot(time_arr, gz_f, color='blue', alpha=0.8)
            if sync_idx is not None:
                axes[1, col_idx].plot(time_arr.iloc[sync_idx], gz_f[sync_idx], "*", color='gold', markersize=12, markeredgecolor='black')
            axes[1, col_idx].grid(True, linestyle='--')

            # ROW 2: Magnetometer
            axes[2, col_idx].plot(time_arr, mx_f, color='red', alpha=0.5)
            axes[2, col_idx].plot(time_arr, my_f, color='green', alpha=0.5)
            axes[2, col_idx].plot(time_arr, mz_f, color='blue', alpha=0.8)
            axes[2, col_idx].grid(True, linestyle='--')

        all_heel_strikes.sort(key=lambda x: x[0])
        lr_intervals, rl_intervals = [], []

        for i in range(len(all_heel_strikes) - 1):
            t1, foot1 = all_heel_strikes[i]
            t2, foot2 = all_heel_strikes[i+1]
            delta = t2 - t1
            if 0.2 < delta < 1.5:
                if foot1 == 'L' and foot2 == 'R': lr_intervals.append(delta)
                elif foot1 == 'R' and foot2 == 'L': rl_intervals.append(delta)

        avg_lr_time = np.mean(lr_intervals) if lr_intervals else 0.0
        avg_rl_time = np.mean(rl_intervals) if rl_intervals else 0.0

        raw_all_intervals = lr_intervals + rl_intervals
        if raw_all_intervals:
            med_int = np.median(raw_all_intervals)
            filt_ints = [i for i in raw_all_intervals if med_int*0.70 < i < med_int*1.30]
            overall_cadence = np.mean([60.0 / i for i in filt_ints]) if filt_ints else 0.0
        else:
            overall_cadence = 0.0

        total_steps = len(all_heel_strikes)
        total_walk_time = (all_heel_strikes[-2][0] - all_heel_strikes[0][0]) if total_steps > 2 else 0.0
        walking_speed = (walk_distance / total_walk_time) if total_walk_time > 0 else 0.0

        left_idle = idle_times.get(self.left_sensor_name, 0.0)
        right_idle = idle_times.get(self.right_sensor_name, 0.0)
        idle_diff_ms = abs(left_idle - right_idle) * 1000.0

        self.res_steps.setText(str(total_steps))
        self.res_cadence.setText(f"{overall_cadence:.1f}")
        self.res_speed.setText(f"{walking_speed:.2f}")
        self.res_idle_diff.setText(f"{idle_diff_ms:.1f}")
        self.res_lr.setText(f"{avg_lr_time:.3f} s")
        self.res_rl.setText(f"{avg_rl_time:.3f} s")

        self.current_trial_data = {
            'Left Leg Steps': trial_results['Left Leg Steps'],
            'Left Leg Stride Time': round(trial_results['Left Leg Stride Time'], 3),
            'Right Leg Steps': trial_results['Right Leg Steps'],
            'Right Leg Stride Time': round(trial_results['Right Leg Stride Time'], 3),
            'total step': total_steps,
            'L->R': round(avg_lr_time, 3),
            'R->L': round(avg_rl_time, 3),
            'Cadence': round(overall_cadence, 1),
            'Speed (m/s)': round(walking_speed, 2),
            'Idle Diff (ms)': round(idle_diff_ms, 1)
        }

        self.canvas.fig.suptitle(f"Trial {self.trial_counter} | Cadence: {overall_cadence:.1f} SPM | Speed ({walk_distance}m): {walking_speed:.2f} m/s | Idle Diff: {idle_diff_ms:.1f} ms", fontsize=11, fontweight='bold')
        self.canvas.fig.tight_layout()
        self.canvas.draw()

        self.update_status(f"Trial {self.trial_counter} processed. Review and click Save or Undo.")
        self.btn_save.setEnabled(True)
        self.btn_start.setEnabled(True)
        self.btn_disconnect.setEnabled(True)

    def closeEvent(self, event):
        self.sensor_thread.stop_thread()
        self.sensor_thread.wait()
        event.accept()

if __name__ == '__main__':
    app = QtWidgets.QApplication(sys.argv)
    window = GaitAnalysisApp()
    window.show()
    sys.exit(app.exec())
