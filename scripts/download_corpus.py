import os
import requests
import time
import sys

def download_wikipedia_abstracts(count=310, output_dir="data/raw"):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    print(f" Initializing download of {count} documents...")
    
    # Using a session for better connection pooling
    session = requests.Session()
    session.headers.update({"User-Agent": "HybridSearchAssignment/1.0 (contact: user@example.com)"})
    
    base_url = "https://en.wikipedia.org/api/rest_v1/page/random/summary"
    downloaded = 0
    
    while downloaded < count:
        try:
            print(f" Fetching document {downloaded + 1}...", end="\r")
            response = session.get(base_url, timeout=5)
            
            if response.status_code == 200:
                data = response.json()
                title = data.get('title', 'Untitled')
                text = data.get('extract', '')
                
                if len(text) > 100:
                    filename = f"doc_{downloaded:03d}.txt"
                    with open(os.path.join(output_dir, filename), "w", encoding="utf-8") as f:
                        f.write(f"Title: {title}\n\n{text}")
                    downloaded += 1
                    # Force output so you see it in real-time
                    sys.stdout.write(f"\n Saved: {title[:30]}...")
                    sys.stdout.flush()
            else:
                print(f"\n API Error {response.status_code}. Retrying...")
                
            time.sleep(0.1)
        except requests.exceptions.RequestException as e:
            print(f"\n Connection issue: {e}. Retrying in 2s...")
            time.sleep(2)

    print(f"\n Corpus complete: {downloaded} files in {output_dir}")

if __name__ == "__main__":
    download_wikipedia_abstracts()