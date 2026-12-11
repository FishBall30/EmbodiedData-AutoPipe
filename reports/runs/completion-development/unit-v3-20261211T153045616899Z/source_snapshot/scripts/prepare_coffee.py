"""Verify and actually decode fixed real ALOHA coffee, preserving selected PTS."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from embodied_data.coffee_source import extract_coffee_samples

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=extract_coffee_samples(args.output,count=5)
    print(json.dumps({key:result[key]for key in ('source_type','decoded_frames','sampled_frames','frame_ids','sampling_scope','physical_state_units','intrinsics','metric_depth')}),flush=True)
    return 0
if __name__=='__main__':raise SystemExit(main())
