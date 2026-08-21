import sys
import openzen
import csv
import time

# ====================== SETUP ======================
openzen.set_log_level(openzen.ZenLogLevel.Warning)
error, client = openzen.make_client()
if not error == openzen.ZenError.NoError:
    print("Error initializing OpenZen")
    sys.exit(1)

# --- DISCOVERY LOOP ---
found_sensors = []
print("Searching for sensors (Press Ctrl+C to stop)...")
client.list_sensors_async()

try:
    while True:
        event = client.poll_next_event()
        if event is not None and event.event_type == openzen.ZenEventType.SensorFound:
            s = event.data.sensor_found
            if not any(x.serial_number == s.serial_number for x in found_sensors):
                found_sensors.append(s)
                print(f"{len(found_sensors)-1}: Found {s.name} (Serial: {s.serial_number})")
        time.sleep(0.1) 
except KeyboardInterrupt:
    print(f"\nStopped searching. Found {len(found_sensors)} sensor(s).")

if not found_sensors:
    print("No sensors found.")
    sys.exit(1)

# --- SELECTION & CONNECTION ---
print("\nSelect sensors (e.g., '0 1' or 'all'):")
choice = input("> ").lower()

selected_sensors = []
if choice == 'all':
    selected_sensors = found_sensors
else:
    indices = [int(i) for i in choice.split()]
    for i in indices:
        if 0 <= i < len(found_sensors):
            selected_sensors.append(found_sensors[i])

connected_imus = []
for s in selected_sensors:
    print(f"Connecting to {s.name}...")
    time.sleep(1.0)
    error, imu = client.obtain_sensor(s)
    if error == openzen.ZenError.NoError:
        connected_imus.append({'imu': imu, 'name': s.name})
        print(f"✅ Connected to {s.name}!")

if not connected_imus:
    print("No sensors were connected.")
    sys.exit(1)

# =====================================================================
# --- THE START BUTTON & DOUBLE-FLUSH ---
# =====================================================================
print("\n" + "="*50)
print("SENSORS READY AND ATTACHED TO LEG.")
input(">>> PRESS ENTER TO START RECORDING... <<<")

print("\nClearing internal sensor buffer...")

# 1. Flush everything currently stored in the memory buffer
while client.poll_next_event() is not None:
    pass

# 2. Pause 0.5s to allow your hand to move away from the keyboard
time.sleep(0.5) 

# 3. Flush a second time to catch any lingering startup packets
while client.poll_next_event() is not None:
    pass

print(">>> LIVE RECORDING STARTED (Quaternion) <<<")
print("="*50 + "\n")

# --- RECORDING ---
csv_filename = "knee_quat.csv"

with open(csv_filename, 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(['sensor_name', 'timestamp', 'qw', 'qx', 'qy', 'qz'])

    try:
        while True:
            # wait_for_next_event blocks until fresh data arrives
            zenEvent = client.wait_for_next_event()
            
            if zenEvent.event_type == openzen.ZenEventType.ImuData:
                for entry in connected_imus:
                    if zenEvent.sensor == entry['imu'].sensor:
                        d = zenEvent.data.imu_data
                        q = d.q
                        writer.writerow([entry['name'], d.timestamp] + list(q))
                        print(f"{entry['name']:12} | {q[0]:.4f} {q[1]:.4f} {q[2]:.4f} {q[3]:.4f}")
                        break
                        
    except KeyboardInterrupt:
        print("\n\nLogging stopped.")

# Cleanup
for entry in connected_imus:
    entry['imu'].set_bool_property(openzen.ZenImuProperty.StreamData, False)
client.close()
print(f"✅ Recording finished. Fresh data saved to {csv_filename}")
