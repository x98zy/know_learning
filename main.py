import requests
import os
import time
import zipfile
import json
from io import BytesIO

api_key = "sk_QNLXWA052eCLWzWm2GD92PadidHY-7f31UnvZwtU5ag"
response = requests.post(
    "http://localhost:5005/v1/jobs",
    headers={
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    },
    json={
        "source_type": "file",
        "file_name": "1.pdf"
    }
)

job = response.json()
print(111111111, job)
upload_url = job["upload_url"]
upload_headers = job.get("upload_headers", {})

# Step 2: Upload the file
file_path = os.path.join(os.path.dirname(__file__), "1.pdf")
with open(file_path, "rb") as f:
    upload_response = requests.put(
        upload_url,
        headers=upload_headers,
        data=f.read()
    )

print(f"Job ID: {job['job_id']}")
print(f"Upload status: {upload_response.status_code}")

job_id = job['job_id']
# config upload
url = f"http://localhost:5005/v1/jobs/{job_id}/confirm-upload"
response = requests.post(
    url,
    headers={"Authorization": f"Bearer {api_key}"}
)
print(response.status_code)
result_url = None
while True:
    response = requests.get(
        f"http://localhost:5005/v1/jobs/{job_id}",
        headers={"Authorization": f"Bearer {api_key}"}
    )
    job = response.json()
    
    print(f"Status: {job['status']}")
    
    if job["status"] == "done":
        result_url = job["result_url"]
        break
    elif job["status"] == "failed":
        print(f"Error: {job['error']}")
        break
    
    time.sleep(5)  # Wait 5 s

if result_url:
    response = requests.get(result_url)
    with open("result.zip", "wb") as f:
        f.write(response.content)

    # Extract and parse
    with zipfile.ZipFile(BytesIO(response.content)) as zf:
        chunks_data = json.loads(zf.read("chunks.json"))

    # Use the chunks
    for chunk in chunks_data["chunks"]:
        print(f"Type: {chunk['type']}")
        print(f"Content: {chunk['content'][:100]}...")
        print("---")