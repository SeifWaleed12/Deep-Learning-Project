"""Download and extract Speech Commands V2 (about 2.3 GB)."""
import argparse
import os
import tarfile
import urllib.request

URL = "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz"


def main():
    """Download the archive, extract it and delete the archive."""
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/speech_commands_v0.02")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tar_path = a.out + ".tar.gz"
    if not os.path.exists(tar_path):
        print("Downloading", URL)
        urllib.request.urlretrieve(URL, tar_path)
    print("Extracting to", a.out)
    with tarfile.open(tar_path) as t:
        t.extractall(a.out)
    os.remove(tar_path)
    print("Done. Folders:", len(os.listdir(a.out)))


if __name__ == "__main__":
    main()
