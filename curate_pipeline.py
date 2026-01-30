
import argparse
import sys
import os

# Ensure src is in path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from data.curation import DataCurator

def main():
    parser = argparse.ArgumentParser(description="AutoTorchLab Data Curation Pipeline")
    parser.add_argument('--config', type=str, required=True, help='Path to configuration yaml')
    parser.add_argument('--small', action='store_true', help='Run in small/debug mode with subset of data')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.config):
        print(f"Error: Config file {args.config} not found.")
        sys.exit(1)
        
    curator = DataCurator(args.config, is_small=args.small)
    curator.run()
    
if __name__ == "__main__":
    main()
