import os
import sys
from datetime import datetime
import argparse

def get_file_date(filepath):
    """Get the creation or modification date of a file."""
    stat = os.stat(filepath)
    # Prefer birthtime (creation time) if available, on Mac/macOS
    timestamp = getattr(stat, 'st_birthtime', stat.st_mtime)
    return datetime.fromtimestamp(timestamp).date()

def main():
    parser = argparse.ArgumentParser(description="Count files in the refinements folder.")
    parser.add_argument(
        '-d', '--date', 
        type=str, 
        help="Optional date in YYYY-MM-DD format to count files created on that specific day."
    )
    
    args = parser.parse_args()

    # Determine the path to the 'refinements' directory
    current_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.dirname(current_dir)
    refinements_dir = os.path.join(base_dir, 'refinements')
    
    if not os.path.isdir(refinements_dir):
        print(f"Error: Directory '{refinements_dir}' not found.")
        sys.exit(1)

    target_date = None
    if args.date:
        try:
            target_date = datetime.strptime(args.date, '%Y-%m-%d').date()
        except ValueError:
            print("Error: Invalid date format. Please use YYYY-MM-DD.")
            sys.exit(1)

    total_files = 0
    files_on_date = 0

    for root, _, files in os.walk(refinements_dir):
        for file in files:
            # Optionally skip hidden files
            if file.startswith('.'):
                continue
                
            total_files += 1
            
            if target_date:
                filepath = os.path.join(root, file)
                try:
                    file_date = get_file_date(filepath)
                    if file_date == target_date:
                        files_on_date += 1
                except Exception as e:
                    print(f"Warning: Could not read date for {filepath} - {e}")

    print(f"Total files in 'refinements' folder: {total_files}")
    if target_date:
        print(f"Files created on {args.date}: {files_on_date}")

if __name__ == "__main__":
    main()
