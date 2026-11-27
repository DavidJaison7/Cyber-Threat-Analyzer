"""Test web app upload + result retrieval."""
import requests
import time

# Step 1: Upload video
print("1. Uploading video...")
files = {"video": open("Dataset/Threats/Video01_BruteForce.mp4", "rb")}
r = requests.post("http://localhost:5000/api/analyze", files=files, timeout=10)
print(f"   Status: {r.status_code}")
data = r.json()
task_id = data.get("task_id")
print(f"   Task ID: {task_id}")

if not task_id:
    print(f"   ERROR: {data}")
    exit(1)

# Step 2: Poll progress
print("\n2. Polling progress...")
for i in range(60):
    time.sleep(2)
    r = requests.get(f"http://localhost:5000/api/progress/{task_id}")
    prog = r.json()
    status = prog.get("status")
    progress = prog.get("progress", 0)
    stats = prog.get("stats", {})
    print(f"   [{i*2}s] status={status} progress={progress}% stats={stats}")
    
    if status == "complete":
        print("   ANALYSIS COMPLETE!")
        break
    elif status == "error":
        print(f"   ERROR: {prog.get('error')}")
        break

# Step 3: Get result
print("\n3. Fetching result...")
r = requests.get(f"http://localhost:5000/api/result/{task_id}")
if r.status_code == 200:
    result = r.json()
    print(f"   Threat Level: {result.get('threat_level')}")
    print(f"   Risk Score: {result.get('max_score')}")
    print(f"   Frames: {result.get('total_frames')}")
    print(f"   Threats: {result.get('threat_count')}")
    print(f"   Time: {result.get('processing_time', 0):.1f}s")
    print(f"   JSON URL: {result.get('json_url')}")
    print(f"   Report URL: {result.get('report_url')}")
    print("\n   SUCCESS! Web app produces results correctly.")
else:
    print(f"   Error: {r.status_code} - {r.text[:200]}")
