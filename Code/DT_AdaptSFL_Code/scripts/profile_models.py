import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.profile import profile_all

parser = argparse.ArgumentParser()
parser.add_argument("--output", default="profiles/profiles.json")
parser.add_argument("--device", default="cpu")
parser.add_argument("--batch-size", type=int, default=1)
args = parser.parse_args()
profile_all(Path(args.output), args.device, args.batch_size)
print(args.output)
