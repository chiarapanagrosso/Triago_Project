#!/usr/bin/env bash
#
# check_network.sh - cross-machine ROS 2 / DDS latency diagnostics
#
# Run this on BOTH machines (the real robot and the Docker container) and
# compare. It collects the environment, clock state, network reachability and
# live ROS 2 topic statistics that explain delay between the QP controller and
# the arm teleoperation.
#
# Usage:
#   ./check_network.sh <PEER_IP> [DURATION_S]
#
#   PEER_IP      IP address of the OTHER machine (robot IP when run in docker,
#                docker-host IP when run on the robot).
#   DURATION_S   how long to sample each live topic (default 5).
#
# Nothing here is destructive; it only reads state and sends a few pings.

set -uo pipefail

PEER_IP="${1:-}"
DUR="${2:-5}"

# Topics that matter for the teleop <-> QP control loop.
STATE_TOPIC="/qp_debug/ee_real"          # robot -> docker (QpState, stamped)
TARGET_R="/qp/target_state/right"        # docker -> robot (QpTarget)
TARGET_L="/qp/target_state/left"         # docker -> robot (QpTarget)

line() { printf '%.0s-' {1..64}; echo; }
hdr()  { echo; line; echo "  $1"; line; }

hdr "1. ENVIRONMENT (must match on both machines)"
echo "  hostname           : $(hostname)"
echo "  ROS_DOMAIN_ID      : ${ROS_DOMAIN_ID:-<unset> (default 0)}"
echo "  RMW_IMPLEMENTATION : ${RMW_IMPLEMENTATION:-<unset>}"
echo "  ROS_LOCALHOST_ONLY : ${ROS_LOCALHOST_ONLY:-<unset>}"
echo "  CYCLONEDDS_URI     : ${CYCLONEDDS_URI:-<unset>}"
echo "  ROS_DISTRO         : ${ROS_DISTRO:-<unset>}"
echo "  -> ROS_DOMAIN_ID and RMW_IMPLEMENTATION MUST be identical on both."
echo "  -> ROS_LOCALHOST_ONLY must be 0/unset for cross-machine traffic."

hdr "2. CLOCK SYNC (bias of any timestamp-based one-way measurement)"
if command -v chronyc >/dev/null 2>&1; then
  echo "  [chronyc tracking]"
  chronyc tracking 2>/dev/null | sed 's/^/    /'
  echo "  [chronyc sources]"
  chronyc sources 2>/dev/null | sed 's/^/    /'
elif command -v ntpq >/dev/null 2>&1; then
  ntpq -p 2>/dev/null | sed 's/^/    /'
else
  echo "  No chrony/ntp client found. Without clock sync, the round-trip"
  echo "  tool (latency_probe.py / latency_echo.py) is the reliable method."
fi
echo "  Tip: 'Last offset'/'System time' from chrony ~ your one-way bias."

hdr "3. NETWORK REACHABILITY TO PEER"
if [ -z "$PEER_IP" ]; then
  echo "  No PEER_IP argument given - skipping ping/route checks."
  echo "  Re-run as: $0 <peer_ip> [duration_s]"
else
  echo "  [ping -c 20 -i 0.2 $PEER_IP]  (baseline RTT + jitter)"
  ping -c 20 -i 0.2 "$PEER_IP" 2>/dev/null | tail -n 3 | sed 's/^/    /'
  echo
  echo "  [route / interface to peer]"
  ip route get "$PEER_IP" 2>/dev/null | sed 's/^/    /'
fi

hdr "4. DDS DISCOVERY / MULTICAST"
echo "  Multicast often breaks under Docker bridge networking (use --network host)."
echo "  To test interactively, run on one machine:  ros2 multicast receive"
echo "                         and on the other:    ros2 multicast send"
echo
echo "  Active participants seen from here:"
if command -v ros2 >/dev/null 2>&1; then
  timeout 3 ros2 node list 2>/dev/null | sed 's/^/    /' || echo "    (none / timed out)"
else
  echo "  ros2 CLI not found - source your ROS 2 setup first."
fi

if ! command -v ros2 >/dev/null 2>&1; then
  hdr "DONE (ros2 CLI unavailable for live topic stats)"
  exit 0
fi

hdr "5. LIVE TOPIC RATE  (ros2 topic hz, ${DUR}s each)"
echo "  Run this on BOTH ends: a publisher-side rate higher than the"
echo "  subscriber-side rate means drops/buffering on the link."
for T in "$STATE_TOPIC" "$TARGET_R" "$TARGET_L"; do
  echo
  echo "  >> $T"
  timeout "$DUR" ros2 topic hz "$T" 2>/dev/null | tail -n 4 | sed 's/^/    /' \
    || echo "    (no messages in ${DUR}s)"
done

hdr "6. LIVE BANDWIDTH  (ros2 topic bw, ${DUR}s each)"
for T in "$STATE_TOPIC" "$TARGET_R"; do
  echo
  echo "  >> $T"
  timeout "$DUR" ros2 topic bw "$T" 2>/dev/null | tail -n 3 | sed 's/^/    /' \
    || echo "    (no messages in ${DUR}s)"
done

hdr "7. ONE-WAY DELAY via header stamp  (ros2 topic delay, ${DUR}s each)"
echo "  NOTE: only valid if clocks are synced (see section 2). The reading is"
echo "  biased by the clock offset. /qp/target_state/* requires the patched"
echo "  target_manager that stamps the header."
for T in "$STATE_TOPIC" "$TARGET_R" "$TARGET_L"; do
  echo
  echo "  >> $T"
  timeout "$DUR" ros2 topic delay "$T" 2>/dev/null | tail -n 4 | sed 's/^/    /' \
    || echo "    (no messages / no header stamp in ${DUR}s)"
done

hdr "8. QoS PROFILES  (mismatches silently drop data or add buffering)"
for T in "$STATE_TOPIC" "$TARGET_R" "$TARGET_L"; do
  echo
  echo "  >> $T"
  ros2 topic info "$T" --verbose 2>/dev/null \
    | grep -E "Reliability|Durability|History|Depth|Node name|Topic type" \
    | sed 's/^/    /' || echo "    (topic not found)"
done

hdr "DONE"
echo "  Compare sections 5-7 between the robot and the docker container."
echo "  For a clock-sync-free ground truth, use latency_probe.py + latency_echo.py."
