import urllib.request
import os
import ssl

ssl._create_default_https_context = ssl._create_unverified_context
url = "https://github.com/Kazuhito00/YOLOPv2-ONNX-Sample/releases/download/v0.0.0/YOLOPv2.onnx"
dest = "weights/yolopv2.onnx"

print(f"Downloading {url} to {dest}...")
if not os.path.exists("weights"):
    os.makedirs("weights")

def report(block_num, block_size, total_size):
    downloaded = block_num * block_size
    percent = downloaded / total_size * 100
    if downloaded % (1024 * 1024 * 10) < block_size: # print every ~10MB
        print(f"Downloaded: {downloaded / 1024 / 1024:.2f} MB / {total_size / 1024 / 1024:.2f} MB ({percent:.1f}%)")

req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'})
try:
    with urllib.request.urlopen(req) as response, open(dest, 'wb') as out_file:
        total_size = int(response.info().get('Content-Length').strip())
        downloaded = 0
        block_size = 8192
        while True:
            buffer = response.read(block_size)
            if not buffer:
                break
            downloaded += len(buffer)
            out_file.write(buffer)
            if downloaded % (1024 * 1024 * 10) < block_size:
                percent = downloaded / total_size * 100
                print(f"Downloaded: {downloaded / 1024 / 1024:.2f} MB / {total_size / 1024 / 1024:.2f} MB ({percent:.1f}%)")
    print("Download complete.")
except Exception as e:
    print("Failed: ", e)
