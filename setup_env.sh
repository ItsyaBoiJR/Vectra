#!/usr/bin/env bash
# Setup script for the Physics-Informed Digital Twin environment

set -e

echo "Starting Environment Setup..."

# Check if Python 3 is installed
if ! command -v python3 &> /dev/null
then
    echo "python3 could not be found. Please install Python 3.9+."
    exit 1
fi

# Create virtual environment
echo "Creating virtual environment 'venv'..."
python3 -m venv venv

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate || source venv/Scripts/activate

# Upgrade pip
echo "Upgrading pip..."
python3 -m pip install --upgrade pip

# Install dependencies
if [ -f "requirements.txt" ]; then
    echo "Installing dependencies from requirements.txt..."
    pip install -r requirements.txt
else
    echo "requirements.txt not found!"
    exit 1
fi

echo "Environment setup complete. Activate using: source venv/bin/activate (Linux/Mac) or venv\\Scripts\\activate (Windows)"
