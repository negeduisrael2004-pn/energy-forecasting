#!/bin/bash
# setup_local.sh
set -e
echo "📁 Creating local directories..."
mkdir -p energy_data/raw_data
mkdir -p energy_data/processed_data
mkdir -p energy_data/models
mkdir -p energy_data/checkpoints
echo "✅ Local folders ready!"
