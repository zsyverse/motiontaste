#!/bin/bash
while true; do
 ssh -o ConnectTimeout=10 -o ServerAliveInterval=5 -o ServerAliveCountMax=3 -o BatchMode=yes -o ExitOnForwardFailure=yes -N -L 127.0.0.1:39490:127.0.0.1:31489 motion-gpu
 echo "$(date) reconnecting"
 sleep 1
done
