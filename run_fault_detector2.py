"""
Wrapper script to run the Energy Fault Detector 2 (simplified version) main.py independently.
This allows running the fault detector without installing it as a package.
"""
import sys
from pathlib import Path

# Add the current directory to the Python path so we can import energy_fault_detector2
sys.path.insert(0, str(Path(__file__).parent))

# Now we can import and run main
from energy_fault_detector2.main import main

if __name__ == '__main__':
    main()
