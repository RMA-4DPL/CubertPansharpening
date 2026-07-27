#!/bin/bash

MAX_RESTARTS=3
RESTART_COUNT=0

while true; do
    echo "Starting Optuna optimization script (Attempt $((RESTART_COUNT + 1))/$((MAX_RESTARTS + 1)))..."
    
    # Run your python script
    conda activate cubert_pansharp
    cd /mnt/userdata/darcou/cubert_pansharp
    python3 ./scripts/search_inr_unmixing.py
    EXIT_CODE=$?
    
    # If the script exits successfully (code 0), break the loop
    if [ $EXIT_CODE -eq 0 ]; then
        echo "Optimization completed successfully!"
        break
    fi
    
    # If it failed, check if we have hit the retry limit
    if [ $RESTART_COUNT -ge $MAX_RESTARTS ]; then
        echo "Script crashed with exit code $EXIT_CODE."
        echo "Maximum restart limit ($MAX_RESTARTS) reached. Exiting script to prevent loop."
        break
    fi
    
    # Increment counter and wait before restarting
    RESTART_COUNT=$((RESTART_COUNT + 1))
    echo "Script crashed with exit code $EXIT_CODE. Restart count: $RESTART_COUNT/$MAX_RESTARTS."
    echo "Sleeping for 15 seconds before restarting..."
    sleep 15
done