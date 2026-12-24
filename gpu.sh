#!/bin/bash
# Runs a check on the GPU and stops it at the first NVIDIA error in the kernel log.
# usage: gpu.sh <seconds> <parts of Check...>
cd "$(dirname "$0")" || exit 1
limit=$1; shift
busy() { curl -s -m 1 -H 'Accept: text/plain' localhost:8104/q/metrics | grep -qE '^darkroom_pictures_waiting [1-9]'; }
if busy; then echo "the app is painting, not starting"; exit 8; fi
since=$(date '+%Y-%m-%d %H:%M:%S')
timeout "$limit" java -Xmx12g -XX:MaxDirectMemorySize=24g --enable-native-access=ALL-UNNAMED --add-modules jdk.incubator.vector \
    -XX:+UnlockExperimentalVMOptions -XX:-EnableJVMCI -Dtornado.device.memory="${M:-6GB}" \
    -Djitnn.backend=tornado -Djitnn.device=cuda -Djitnn.native=auto $OPT -cp "target/classes:$(cat target/cp.txt)" darkroom.${MAIN:-Check} "$@" >gpu.log 2>&1 &
pid=$!
peak=0; hot=0; watts=0
while kill -0 $pid 2>/dev/null; do
    if journalctl -k --since "$since" --no-pager | grep -q 'NVRM: Xid'; then
        echo "GPU ERROR, stopping"; kill $pid; journalctl -k --since "$since" --no-pager | grep Xid | head -3; exit 9
    fi
    if busy; then echo "the app started painting, giving way"; pkill -P $pid; kill $pid; exit 8; fi
    IFS=', ' read -r mem temp power < <(timeout 5 nvidia-smi --query-gpu=memory.used,temperature.gpu,power.draw --format=csv,noheader,nounits)
    [ "${mem:-0}" -gt $peak ] && peak=$mem; [ "${temp:-0}" -gt $hot ] && hot=$temp; [ "${power%.*}" -gt $watts ] 2>/dev/null && watts=${power%.*}
    sleep 0.3
done
wait $pid; echo "exit $?"
grep -vE 'WARN|LogM' gpu.log | cut -c1-220 | tail -${LINES_SHOWN:-20}
echo "peak ${peak} MiB, ${hot} C, ${watts} W"
