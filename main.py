import cv2
from ultralytics import YOLO
import numpy as np
from datetime import datetime
import time
import os
import json
import random
import string
import pyodbc

model = YOLO("yolov8s.pt")
model.fuse()

# Create screenshots directory if it doesn't exist
if not os.path.exists("screenshots"):
    os.makedirs("screenshots")

def generate_unique_id():
    """Generate 16-digit random unique ID"""
    return ''.join(random.choices(string.ascii_letters + string.digits, k=16))

def get_sql_connection():
    """Create SQL Server connection"""
    try:
        conn = pyodbc.connect(
            'DRIVER={SQL Server};SERVER=localhost;DATABASE=PERSONDETECTION;UID=sa;PWD=m@tco123',
            timeout=3
        )
        return conn
    except Exception as e:
        print(f" SQL Server connection error: {e}")
        return None

def save_to_sql_server(picture_id, action, timestamp):
    """Save record to SQL Server RECORDS table"""
    conn = get_sql_connection()
    if not conn:
        print(" Failed to connect to SQL Server")
        return False
    
    try:
        cursor = conn.cursor()
        
        # Insert into RECORDS table
        sql = """
        INSERT INTO RECORDS (PictureID, Action, TimeStamp)
        VALUES (?, ?, ?)
        """
        
        cursor.execute(sql, (picture_id, action, timestamp))
        conn.commit()
        conn.close()
        
        print(f" SQL Server saved: {picture_id} - {action} at {timestamp}")
        return True
        
    except Exception as e:
        print(f" SQL Server insert error: {e}")
        if conn:
            conn.close()
        return False

# Current setting: Using webcam
cap = cv2.VideoCapture(0)  # 0 for default webcam, 1 for second camera if available

# IP camera setting - optimized for better detection
#cap = cv2.VideoCapture("rtsp://admin:admin123@192.168.1.108:554/cam/realmonitor?channel=1&subtype=0")

# Optimized settings for IP camera
#cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)  # Slightly larger buffer for IP camera stability
#cap.set(cv2.CAP_PROP_FPS, 15)  # Set consistent frame rate if supported

#if not cap.isOpened():
   #print("Could not connect to IP camera. Please check:")
   # print("1. Camera IP address and port")
   # print("2. Username and password")
   # print("3. Network connection")
    #print("4. Camera is powered on and accessible")
   # exit()'

#print("IP Camera connected successfully. Press 'q' to quit.")

ret, test_frame = cap.read()
if ret:
    frame_height, frame_width = test_frame.shape[:2]
else:
    frame_width, frame_height = 640, 480

# Detection line in the middle of the frame
detection_line_x = frame_width // 2
detection_threshold = 25  # Increased threshold for better detection of distant people

tracked_persons = {}
person_appearances = {}
log_lines = []
activity_log = []

next_person_id = 1
frame_count = 0
skip_frames = 1  # Reduced for IP camera - less frame skipping
last_detections = []
max_distance = 300  # Increased for IP camera network delays
disappeared_threshold = 200  # Even longer to keep IDs alive for IP camera
confidence_threshold = 0.4  # Balanced confidence for both close and distant people

people_in_count = 0
people_out_count = 0
screenshot_counter = 1

def save_person_to_backend(unique_id, person_id, action, current_time, bbox, center, confidence):
    """Save person data to SQL Server only"""
    # Save to SQL Server
    sql_success = save_to_sql_server(unique_id, action, current_time)
    
    if sql_success:
        print(f" SQL Server saved: {unique_id} - {person_id} - {action}")
    else:
        print(f" Failed to save to SQL Server: {unique_id} - {person_id} - {action}")
    
    return sql_success

def get_records_from_sql(limit=50):
    """Get records from SQL Server RECORDS table"""
    conn = get_sql_connection()
    if not conn:
        return []
    
    try:
        cursor = conn.cursor()
        
        sql = """
        SELECT TOP (?) RecordID, PictureID, Action, TimeStamp
        FROM RECORDS 
        ORDER BY TimeStamp DESC
        """
        
        cursor.execute(sql, limit)
        rows = cursor.fetchall()
        
        records = []
        for row in rows:
            records.append({
                'record_id': row.RecordID,
                'picture_id': row.PictureID,
                'action': row.Action,
                'timestamp': row.TimeStamp.strftime('%Y-%m-%d %H:%M:%S') if row.TimeStamp else None
            })
        
        conn.close()
        return records
        
    except Exception as e:
        print(f" SQL query error: {e}")
        if conn:
            conn.close()
        return []

def get_sql_stats():
    """Get statistics from SQL Server"""
    conn = get_sql_connection()
    if not conn:
        return {}
    
    try:
        cursor = conn.cursor()
        
        # Today's stats
        today = datetime.now().date()
        
        sql = """
        SELECT 
            COUNT(*) as total_today,
            SUM(CASE WHEN Action = 'IN' THEN 1 ELSE 0 END) as in_today,
            SUM(CASE WHEN Action = 'OUT' THEN 1 ELSE 0 END) as out_today,
            SUM(CASE WHEN Action = 'FIRST_DETECTED' THEN 1 ELSE 0 END) as first_detected_today
        FROM RECORDS 
        WHERE CAST(TimeStamp AS DATE) = ?
        """
        
        cursor.execute(sql, today)
        row = cursor.fetchone()
        
        stats = {
            'total_today': row.total_today or 0,
            'in_today': row.in_today or 0,
            'out_today': row.out_today or 0,
            'first_detected_today': row.first_detected_today or 0,
            'current_inside': (row.in_today or 0) - (row.out_today or 0)
        }
        
        conn.close()
        return stats
        
    except Exception as e:
        print(f" Stats query error: {e}")
        if conn:
            conn.close()
        return {}

def save_screenshot_with_unique_id(frame, unique_id, person_id, activity, current_time, bbox):
    """Save screenshot with unique ID as filename"""
    global screenshot_counter
    
    # Save full frame with unique ID
    full_filename = f"screenshots/{unique_id}.jpg"
    cv2.imwrite(full_filename, frame)
    
    # Save cropped person image with unique ID (optional, can be disabled)
    x1, y1, x2, y2 = bbox
    # Add some padding around the person
    padding = 20
    x1 = max(0, x1 - padding)
    y1 = max(0, y1 - padding)
    x2 = min(frame.shape[1], x2 + padding)
    y2 = min(frame.shape[0], y2 + padding)
    
    cropped_person = frame[y1:y2, x1:x2]
    crop_filename = f"screenshots/{unique_id}_cropped.jpg"
    cv2.imwrite(crop_filename, cropped_person)
    
    print(f" Screenshot saved: {activity} - {unique_id}.jpg")
    screenshot_counter += 1

def calculate_similarity_score(center1, bbox1, center2, bbox2):
    """Calculate similarity between two detections using multiple factors - optimized for distant people"""
    # Distance between centers (primary factor)
    distance = ((center1[0] - center2[0]) ** 2 + (center1[1] - center2[1]) ** 2) ** 0.5
    
    # Size similarity (secondary factor, less weight)
    w1, h1 = bbox1[2] - bbox1[0], bbox1[3] - bbox1[1]
    w2, h2 = bbox2[2] - bbox2[0], bbox2[3] - bbox2[1]
    size_diff = abs(w1 - w2) + abs(h1 - h2)
    
    # Adaptive weighting based on person size (distant people get more position tolerance)
    person_size = w1 * h1
    if person_size < 1000:  # Very small/distant person
        size_weight = 0.05  # Almost ignore size differences for distant people
    else:
        size_weight = 0.1   # Normal size weight for close people
    
    # Combined score with adaptive size weight
    score = distance + (size_diff * size_weight)
    return score

def get_side(center_x):
    """Determine which side of the detection line the person is on"""
    if center_x < detection_line_x - detection_threshold:
        return 'left'
    elif center_x > detection_line_x + detection_threshold:
        return 'right'
    else:
        return 'on_line'

def detect_crossing(person_id, side_history):
    """Detect if person crossed the line and in which direction with improved accuracy for IP cameras"""
    if len(side_history) < 2:  # Reduced minimum positions for IP camera
        return None
    
    # More robust crossing detection - look for consistent movement pattern
    # Check last positions to ensure it's a real crossing, not just noise
    if len(side_history) >= 3:
        # Pattern: left -> on_line -> right (IN)
        if (side_history[-3] == 'left' and 
            side_history[-2] == 'on_line' and 
            side_history[-1] == 'right'):
            return 'in'
        
        # Pattern: right -> on_line -> left (OUT)  
        elif (side_history[-3] == 'right' and 
              side_history[-2] == 'on_line' and 
              side_history[-1] == 'left'):
            return 'out'
    
    # Direct crossing detection (for faster movement or IP camera delays)
    if len(side_history) >= 2:
        if (side_history[-2] == 'left' and side_history[-1] == 'right'):
            return 'in'
        elif (side_history[-2] == 'right' and side_history[-1] == 'left'):
            return 'out'
    
    return None

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    if frame_count % (skip_frames + 1) != 0:
        detections = last_detections
    else:
        results = model.predict(source=frame, conf=confidence_threshold, classes=[0], verbose=False)  # Use variable confidence
        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    conf = float(box.conf[0])
                    
                    # Filter out very small detections (likely false positives) - relaxed for distant people
                    box_width = x2 - x1
                    box_height = y2 - y1
                    if box_width < 15 or box_height < 25:  # Reduced minimum size for distant people
                        continue
                        
                    center_x = int((x1 + x2) / 2)
                    center_y = int((y1 + y2) / 2)
                    detections.append(((center_x, center_y), (x1, y1, x2, y2), conf))
        last_detections = detections

    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    for pid in tracked_persons:
        tracked_persons[pid]["disappeared_frames"] = tracked_persons[pid].get("disappeared_frames", 0) + 1

    # Enhanced tracking with similarity scoring and prediction
    available_persons = list(tracked_persons.keys())
    person_scores = {}
    for center, box, conf in detections:
        person_scores[center] = {}
        for pid in available_persons:
            # Use predicted position if person was recently lost (increased for IP camera)
            if tracked_persons[pid]["disappeared_frames"] < 8:  # Increased prediction window
                compare_center = tracked_persons[pid].get("predicted_center", tracked_persons[pid]["center"])
            else:
                compare_center = tracked_persons[pid]["center"]
            
            prev_bbox = tracked_persons[pid]["bbox"]
            score = calculate_similarity_score(center, box, compare_center, prev_bbox)
            if score < max_distance:  # Use score instead of simple distance
                person_scores[center][pid] = score

    assigned_detections = []
    for center, box, conf in detections:
        best_match = None
        min_score = float('inf')
        if center in person_scores:
            for pid, score in person_scores[center].items():
                if pid in available_persons and score < min_score:
                    best_match = pid
                    min_score = score
        if best_match is not None:
            available_persons.remove(best_match)
            assigned_detections.append((center, box, conf, best_match))
        else:
            assigned_detections.append((center, box, conf, None))

    for center, box, conf, matched_id in assigned_detections:
        current_side = get_side(center[0])
        if matched_id is None:
            matched_id = f"Person_{next_person_id}"
            next_person_id += 1
            
            # Generate unique ID for this detection
            unique_id = generate_unique_id()
            
            tracked_persons[matched_id] = {
                "center": center,
                "appearances": 1,
                "last_seen": current_time,
                "bbox": box,
                "disappeared_frames": 0,
                "creation_frame": frame_count,
                "side_history": [current_side],
                "status": "tracking",
                "confidence_history": [conf],
                "last_confidence": conf,
                "velocity": (0, 0),  # Track movement velocity
                "predicted_center": center,  # Predicted next position
                "unique_id": unique_id  # Store unique ID with person data
            }
            person_appearances[matched_id] = 1
            log_lines.append(f"{matched_id},first_appearance,{current_time}")
            print(f"New person detected: {matched_id} with ID: {unique_id}")
            
            # Don't save to backend immediately - only save when crossing detection line
        else:
            prev_center = tracked_persons[matched_id]["center"]
            
            # Calculate velocity for prediction
            velocity_x = center[0] - prev_center[0]
            velocity_y = center[1] - prev_center[1]
            tracked_persons[matched_id]["velocity"] = (velocity_x, velocity_y)
            
            # Update predicted position for next frame
            predicted_x = center[0] + velocity_x
            predicted_y = center[1] + velocity_y
            tracked_persons[matched_id]["predicted_center"] = (predicted_x, predicted_y)
            
            tracked_persons[matched_id]["center"] = center
            tracked_persons[matched_id]["last_seen"] = current_time
            tracked_persons[matched_id]["bbox"] = box
            tracked_persons[matched_id]["disappeared_frames"] = 0
            tracked_persons[matched_id]["last_confidence"] = conf
            
            # Update confidence history
            conf_history = tracked_persons[matched_id].get("confidence_history", [])
            conf_history.append(conf)
            if len(conf_history) > 10:  # Keep last 10 confidence values
                conf_history.pop(0)
            tracked_persons[matched_id]["confidence_history"] = conf_history
            
            person_appearances[matched_id] += 1
            
            # Remove tracking updates - only save IN/OUT actions

            side_history = tracked_persons[matched_id]["side_history"]
            # More responsive side tracking for IP camera
            if current_side != 'on_line' and (len(side_history) == 0 or side_history[-1] != current_side):
                side_history.append(current_side)
                print(f"DEBUG: {matched_id} moved to {current_side}, history: {side_history}")  # Debug line
                if len(side_history) > 8:  # Reduced history length for faster detection
                    side_history.pop(0)

            # Also record 'on_line' positions for better crossing detection
            elif current_side == 'on_line' and (len(side_history) == 0 or side_history[-1] != 'on_line'):
                side_history.append(current_side)
                print(f"DEBUG: {matched_id} on detection line, history: {side_history}")  # Debug line
                if len(side_history) > 8:  # Reduced history length
                    side_history.pop(0)

            activity = detect_crossing(matched_id, side_history)
            if activity and tracked_persons[matched_id]["status"] != activity:
                # Add additional validation - person must be reasonably close to detection line
                center_x = center[0]
                distance_from_line = abs(center_x - detection_line_x)
                
                # Adaptive distance threshold based on person size (distant people are smaller)
                box_width = box[2] - box[0]
                box_height = box[3] - box[1]
                person_size = box_width * box_height
                
                # Larger tolerance for smaller (more distant) people
                if person_size < 1000:  # Very small/distant person
                    distance_tolerance = 100
                elif person_size < 3000:  # Medium distance person
                    distance_tolerance = 80
                else:  # Close person
                    distance_tolerance = 60
                
                # Only register crossing if person is within adaptive threshold
                if distance_from_line <= distance_tolerance:
                    tracked_persons[matched_id]["status"] = activity
                    
                    if activity == 'in':
                        people_in_count += 1
                        activity_log.append(f"{matched_id} IN at {current_time}")
                        print(f" {matched_id} IN | Total IN: {people_in_count} | Distance: {distance_from_line}px | Size: {person_size}")
                        
                        # Generate new unique ID for entry action
                        entry_unique_id = generate_unique_id()
                        save_person_to_backend(entry_unique_id, matched_id, "IN", current_time, box, center, conf)
                        save_screenshot_with_unique_id(frame, entry_unique_id, matched_id, "IN", current_time, box)
                        
                    elif activity == 'out':
                        people_out_count += 1
                        activity_log.append(f"{matched_id} OUT at {current_time}")
                        print(f" {matched_id} OUT | Total OUT: {people_out_count} | Distance: {distance_from_line}px | Size: {person_size}")
                        
                        # Generate new unique ID for exit action
                        exit_unique_id = generate_unique_id()
                        save_person_to_backend(exit_unique_id, matched_id, "OUT", current_time, box, center, conf)
                        save_screenshot_with_unique_id(frame, exit_unique_id, matched_id, "OUT", current_time, box)
                else:
                    print(f"  {matched_id} crossing detected but too far from line ({distance_from_line}px > {distance_tolerance}px) - Size: {person_size}")
            elif activity:
                print(f"DEBUG: {matched_id} crossing detected ({activity}) but status already {tracked_persons[matched_id]['status']}")  # Debug line

        x1, y1, x2, y2 = box
        # Set color based on person's status
        person_status = tracked_persons[matched_id]['status']
        if person_status == 'out':
            color = (0, 0, 255)  # Red for out
        elif person_status == 'in':
            color = (0, 255, 0)  # Green for in
        else:  # tracking
            color = (255, 0, 0)  # Blue for tracking

        # Optional: draw movement arrow
        if matched_id in tracked_persons and "center" in tracked_persons[matched_id]:
            prev_center = tracked_persons[matched_id]["center"]
            cv2.arrowedLine(frame, prev_center, center, (255, 255, 0), 2)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        
        # Show confidence and improved label - show status and size info
        avg_conf = sum(tracked_persons[matched_id].get("confidence_history", [conf])) / len(tracked_persons[matched_id].get("confidence_history", [conf]))
        box_width = x2 - x1
        box_height = y2 - y1
        person_size = box_width * box_height
        
        # Determine person distance category
        if person_size < 1000:
            distance_category = "FAR"
        elif person_size < 3000:
            distance_category = "MID"
        else:
            distance_category = "NEAR"
            
        label = f"{tracked_persons[matched_id]['status'].upper()}-{distance_category}"
        cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # Remove lost persons less frequently for IP camera stability
    if frame_count % 90 == 0:  # Increased from 60 to 90 frames
        to_remove = [pid for pid, data in tracked_persons.items() if data["disappeared_frames"] >= disappeared_threshold]
        for pid in to_remove:
            missing_frames = tracked_persons[pid]["disappeared_frames"]
            print(f"Removing lost person: {pid} (missing for {missing_frames} frames)")
            del tracked_persons[pid]
            # Also clean up from person_appearances to prevent memory leaks
            if pid in person_appearances:
                del person_appearances[pid]

    # Draw the detection line
    cv2.line(frame, (detection_line_x, 0), (detection_line_x, frame_height), (0, 255, 255), 3)
    
    # Draw threshold zones around the line
    cv2.line(frame, (detection_line_x - detection_threshold, 0), (detection_line_x - detection_threshold, frame_height), (255, 255, 0), 1)
    cv2.line(frame, (detection_line_x + detection_threshold, 0), (detection_line_x + detection_threshold, frame_height), (255, 255, 0), 1)

    # Display stats
    cv2.putText(frame, f"IN: {people_in_count}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, f"OUT: {people_out_count}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    # Zone labels
    cv2.putText(frame, "DETECTION LINE", (detection_line_x - 60, frame_height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

    # Resize frame for better display (make it smaller and clearer)
    display_width = 800  # Adjust this value to make window smaller/larger
    display_height = int(frame_height * (display_width / frame_width))
    resized_frame = cv2.resize(frame, (display_width, display_height))

    cv2.imshow("YOLOv8 Person IN/OUT Monitor", resized_frame)
    
    # Check for exit keys: 'q', 'Q', or ESC
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == ord('Q') or key == 27:  # 27 is ESC key
        print("\n Exit key pressed. Stopping program and saving data...")
        break

with open("person_activity_log.txt", "w", encoding='utf-8') as f:
    f.write("=== PERSON TRACKING & ACTIVITY LOG ===\n")
    f.write(f"Total People Entered: {people_in_count}\n")
    f.write(f"Total People Exited: {people_out_count}\n")
    f.write(f"Current People Inside: {people_in_count - people_out_count}\n")
    f.write(f"Unique People Detected: {len(person_appearances)}\n\n")
    f.write("=== ACTIVITY LOG ===\n")
    for log in activity_log:
        f.write(log + "\n")
    f.write("\n=== DETAILED APPEARANCE LOG ===\n")
    f.write("ID,Event,Timestamp\n")
    for line in log_lines:
        f.write(line + "\n")
    f.write("\n=== SUMMARY: Total Appearances per Person ===\n")
    for pid, count in person_appearances.items():
        status = tracked_persons.get(pid, {}).get("status", "unknown")
        f.write(f"{pid},total_appearances,{count},final_status,{status}\n")

# Generate detailed activity report in separate file
with open("activity_report.txt", "w", encoding='utf-8') as f:
    f.write("=" * 60 + "\n")
    f.write("        PERSON TRACKING & ACTIVITY REPORT\n")
    f.write("=" * 60 + "\n")
    f.write(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"Session Duration: {frame_count} frames processed\n")
    f.write(f"Detection Line Position: {detection_line_x} pixels (center)\n")
    f.write(f"Detection Threshold: ±{detection_threshold} pixels\n\n")
    
    f.write("=" * 40 + "\n")
    f.write("        SUMMARY STATISTICS\n")
    f.write("=" * 40 + "\n")
    f.write(f"Total People Entered: {people_in_count}\n")
    f.write(f"Total People Exited: {people_out_count}\n")
    f.write(f"Net People Inside: {people_in_count - people_out_count}\n")
    f.write(f"Unique People Detected: {len(person_appearances)}\n")
    f.write(f"Currently Tracked: {len(tracked_persons)}\n\n")
    
    if person_appearances:
        avg_appearances = sum(person_appearances.values()) / len(person_appearances)
        f.write(f"Average Tracking Duration: {avg_appearances:.1f} frames per person\n")
        max_appearances = max(person_appearances.values())
        max_person = [pid for pid, count in person_appearances.items() if count == max_appearances][0]
        f.write(f"Longest Tracked Person: {max_person} ({max_appearances} frames)\n\n")
    
    f.write("=" * 40 + "\n")
    f.write("        ACTIVITY TIMELINE\n")
    f.write("=" * 40 + "\n")
    if activity_log:
        for i, log in enumerate(activity_log, 1):
            f.write(f"{i:3d}. {log}\n")
    else:
        f.write("No entry/exit activities recorded.\n")
    f.write("\n")
    
    f.write("=" * 40 + "\n")
    f.write("        DETAILED PERSON DATA\n")
    f.write("=" * 40 + "\n")
    
    for pid, data in tracked_persons.items():
        f.write(f"\n--- {pid} ---\n")
        f.write(f"Status: {data.get('status', 'unknown')}\n")
        f.write(f"Total Detections: {person_appearances.get(pid, 0)}\n")
        f.write(f"First Detected: Frame {data.get('creation_frame', 'N/A')}\n")
        f.write(f"Last Seen: {data.get('last_seen', 'N/A')}\n")
        f.write(f"Disappeared Frames: {data.get('disappeared_frames', 0)}\n")
        
        # Current position
        center = data.get('center', (0, 0))
        bbox = data.get('bbox', (0, 0, 0, 0))
        f.write(f"Current Position: ({center[0]}, {center[1]})\n")
        f.write(f"Bounding Box: ({bbox[0]}, {bbox[1]}, {bbox[2]}, {bbox[3]})\n")
        
        # Side history
        side_history = data.get('side_history', [])
        f.write(f"Movement Pattern: {' -> '.join(side_history) if side_history else 'None'}\n")
        
        # Determine current side
        current_side = get_side(center[0]) if center[0] > 0 else 'unknown'
        f.write(f"Current Side: {current_side}\n")
        
        # Calculate distance from detection line
        distance_from_line = abs(center[0] - detection_line_x)
        f.write(f"Distance from Detection Line: {distance_from_line} pixels\n")
    
    f.write("\n" + "=" * 40 + "\n")
    f.write("        FIRST APPEARANCE LOG\n")
    f.write("=" * 40 + "\n")
    f.write("Person ID, Event, Timestamp\n")
    f.write("-" * 40 + "\n")
    for line in log_lines:
        f.write(line + "\n")
    
    f.write("\n" + "=" * 40 + "\n")
    f.write("        TRACKING PERFORMANCE\n")
    f.write("=" * 40 + "\n")
    
    # Calculate some performance metrics
    active_persons = len([p for p in tracked_persons.values() if p.get('disappeared_frames', 0) < 10])
    inactive_persons = len(tracked_persons) - active_persons
    
    f.write(f"Active Persons (recently seen): {active_persons}\n")
    f.write(f"Inactive Persons (lost tracking): {inactive_persons}\n")
    
    # Status distribution
    status_counts = {}
    for data in tracked_persons.values():
        status = data.get('status', 'unknown')
        status_counts[status] = status_counts.get(status, 0) + 1
    
    f.write(f"\nStatus Distribution:\n")
    for status, count in status_counts.items():
        f.write(f"  {status.capitalize()}: {count}\n")
    
    # Detection confidence if available
    f.write(f"\nDetection Settings:\n")
    f.write(f"  YOLO Confidence Threshold: 0.4\n")
    f.write(f"  Maximum Tracking Distance: {max_distance} pixels\n")
    f.write(f"  Disappeared Threshold: {disappeared_threshold} frames\n")
    f.write(f"  Skip Frames: {skip_frames}\n")
    
    f.write("\n" + "=" * 40 + "\n")
    f.write("        LEGACY FORMAT\n")
    f.write("=" * 40 + "\n")
    for pid, count in person_appearances.items():
        status = tracked_persons.get(pid, {}).get("status", "unknown")
        f.write(f"{pid},total_appearances,{count},final_status,{status}\n")
    
    f.write("\n" + "=" * 60 + "\n")
    f.write("                    END OF REPORT\n")
    f.write("=" * 60 + "\n")

print(f"\nActivity report saved to: activity_report.txt")
print(f"Basic log saved to: person_activity_log.txt")
print(f"Session Summary:")
print(f"   • People Entered: {people_in_count}")
print(f"   • People Exited: {people_out_count}")
print(f"   • Net Inside: {people_in_count - people_out_count}")
print(f"   • Total Detected: {len(person_appearances)}")
print(f"   • Frames Processed: {frame_count}")

cap.release()
cv2.destroyAllWindows()
