import os
import urllib.request
import zipfile
import io
import csv
import random
import sys

def download_file(url, desc):
    """
    Download a file with progress indication.
    """
    print(f"Downloading {desc} from {url}...")
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
    req = urllib.request.Request(url, headers=headers)
    
    try:
        with urllib.request.urlopen(req) as response:
            total_size = int(response.info().get('Content-Length', 0))
            block_size = 1024 * 8
            downloaded = 0
            data = io.BytesIO()
            
            while True:
                block = response.read(block_size)
                if not block:
                    break
                downloaded += len(block)
                data.write(block)
                if total_size > 0:
                    percent = (downloaded / total_size) * 100
                    sys.stdout.write(f"\rProgress: {percent:.2f}% ({downloaded}/{total_size} bytes)")
                    sys.stdout.flush()
            print("\nDownload completed successfully.")
            return data.getvalue()
    except Exception as e:
        print(f"\nError downloading {desc}: {e}")
        return None

def build_dataset(num_samples=10000):
    """
    Build a balanced dataset of malicious and benign URLs.
    Args:
        num_samples: Number of samples per class (benign/malicious). Total dataset will be 2 * num_samples.
    """
    malicious_urls = []
    
    # ----------------------------------------------------
    # 1. Download Malicious URLs (PhishTank & URLhaus)
    # ----------------------------------------------------
    print("\n=== STEP 1: Fetching Malicious URLs ===")
    
    # Try PhishTank
    phishtank_data = download_file("http://data.phishtank.com/data/online-valid.csv", "PhishTank Active Phishing Dataset")
    if phishtank_data:
        try:
            print("Parsing PhishTank data...")
            text_data = phishtank_data.decode('utf-8', errors='ignore')
            reader = csv.reader(io.StringIO(text_data))
            next(reader)  # Skip header
            for row in reader:
                if len(row) > 1:
                    url = row[1]
                    malicious_urls.append(url)
            print(f"Loaded {len(malicious_urls)} malicious URLs from PhishTank.")
        except Exception as e:
            print(f"Error parsing PhishTank: {e}")
            
    # Try URLhaus (if we need more or as fallback/supplement)
    if len(malicious_urls) < num_samples * 2:
        urlhaus_data = download_file("https://urlhaus.abuse.ch/downloads/text/", "URLhaus Active Malware URL Feed")
        if urlhaus_data:
            try:
                print("Parsing URLhaus data...")
                text_data = urlhaus_data.decode('utf-8', errors='ignore')
                count = 0
                for line in text_data.splitlines():
                    line = line.strip()
                    if line and not line.startswith('#'):
                        malicious_urls.append(line)
                        count += 1
                print(f"Loaded {count} malicious URLs from URLhaus (Total Malicious: {len(malicious_urls)}).")
            except Exception as e:
                print(f"Error parsing URLhaus: {e}")

    # Try OpenPhish
    if len(malicious_urls) < num_samples * 2:
        openphish_data = download_file("https://openphish.com/feed.txt", "OpenPhish Zero-Day Phishing Feed")
        if openphish_data:
            try:
                print("Parsing OpenPhish data...")
                text_data = openphish_data.decode('utf-8', errors='ignore')
                count = 0
                for line in text_data.splitlines():
                    line = line.strip()
                    if line and not line.startswith('#'):
                        malicious_urls.append(line)
                        count += 1
                print(f"Loaded {count} malicious URLs from OpenPhish (Total Malicious: {len(malicious_urls)}).")
            except Exception as e:
                print(f"Error parsing OpenPhish: {e}")

    # Remove duplicates and shuffle
    malicious_urls = list(set(malicious_urls))
    random.shuffle(malicious_urls)
    
    if len(malicious_urls) < num_samples:
        print(f"Warning: Only found {len(malicious_urls)} malicious URLs (target was {num_samples}).")
        num_samples = len(malicious_urls)
    else:
        malicious_urls = malicious_urls[:num_samples]
        
    # ----------------------------------------------------
    # 2. Download Benign URLs (Tranco Top 1M Domains)
    # ----------------------------------------------------
    print("\n=== STEP 2: Fetching Benign URLs (Tranco Top 1M) ===")
    tranco_zip_data = download_file("https://tranco-list.eu/top-1m.csv.zip", "Tranco Top 1M Domains")
    
    benign_urls = []
    if tranco_zip_data:
        try:
            print("Unzipping and parsing Tranco data...")
            with zipfile.ZipFile(io.BytesIO(tranco_zip_data)) as z:
                # Find the CSV file inside the zip
                csv_filename = z.namelist()[0]
                with z.open(csv_filename) as f:
                    text_data = f.read().decode('utf-8', errors='ignore')
                    reader = csv.reader(io.StringIO(text_data))
                    
                    domains = []
                    for row in reader:
                        if len(row) > 1:
                            domain = row[1]
                            domains.append(domain)
                            
                    random.shuffle(domains)
                    print(f"Loaded {len(domains)} safe domains from Tranco.")
                    
                    # Convert domains to URLs with varying schemes to simulate realistic raw URLs
                    schemes = ['http://', 'https://', 'http://www.', 'https://www.']
                    for d in domains[:num_samples * 2]: # Get a surplus to allow filtering
                        scheme = random.choice(schemes)
                        # Sometimes add a random path/query parameter to make it look like a realistic raw URL
                        path_choices = [
                            "", "/", "/index.html", "/about", "/contact", "/products/item", "/search?q=query"
                        ]
                        path = random.choice(path_choices)
                        benign_urls.append(f"{scheme}{d}{path}")
                        
        except Exception as e:
            print(f"Error unzipping or parsing Tranco: {e}")
            
    # Remove duplicates and limit to match malicious count
    benign_urls = list(set(benign_urls))
    random.shuffle(benign_urls)
    benign_urls = benign_urls[:num_samples]
    
    # ----------------------------------------------------
    # 3. Save Combined & Balanced Dataset
    # ----------------------------------------------------
    print("\n=== STEP 3: Saving Balanced Dataset ===")
    dataset_file = "dataset.csv"
    
    combined_data = []
    for url in benign_urls:
        combined_data.append((url, 0)) # 0 = Benign
    for url in malicious_urls:
        combined_data.append((url, 1)) # 1 = Malicious
        
    random.shuffle(combined_data)
    
    try:
        with open(dataset_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['url', 'label'])
            writer.writerows(combined_data)
            
        print(f"Successfully saved {len(combined_data)} balanced samples to '{dataset_file}'!")
        print(f"  - Benign (label 0): {len(benign_urls)}")
        print(f"  - Malicious (label 1): {len(malicious_urls)}")
    except Exception as e:
        print(f"Error saving dataset file: {e}")

if __name__ == "__main__":
    # Let's download a small default dataset (e.g. 5,000 malicious and 5,000 benign)
    # for rapid prototyping and validation of our URLNet pipeline.
    build_dataset(num_samples=5000)
