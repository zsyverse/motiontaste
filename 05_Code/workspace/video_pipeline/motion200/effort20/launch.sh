cd "$(dirname "$0")"
export HARNESS_API_KEY=''
for g in A B C;do python3 -u run.py "$g" >> "$g.log" 2>&1 & done
wait
