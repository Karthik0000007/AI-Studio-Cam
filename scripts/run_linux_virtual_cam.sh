#!/usr/bin/env bash
set -euo pipefail

# User-tunable settings via environment variables.
VIRTUAL_CAM_DEVICE="${VIRTUAL_CAM_DEVICE:-/dev/video42}"
PIPEWIRE_CAMERA_NODE="${PIPEWIRE_CAMERA_NODE:-}"
CAM_WIDTH="${CAM_WIDTH:-1280}"
CAM_HEIGHT="${CAM_HEIGHT:-720}"
CAM_FPS="${CAM_FPS:-30}"

if [[ ! -e "$VIRTUAL_CAM_DEVICE" ]]; then
  echo "Virtual camera not found at $VIRTUAL_CAM_DEVICE"
  echo "Create it first with:"
  echo "  sudo modprobe v4l2loopback video_nr=${VIRTUAL_CAM_DEVICE#/dev/video} card_label=\"Virtual Camera\" exclusive_caps=0"
  exit 1
fi

if [[ -z "$PIPEWIRE_CAMERA_NODE" ]]; then
  PIPEWIRE_CAMERA_NODE="$(
    pw-cli list-objects | awk '
      /^[ \t]*id [0-9]+, type / {
        if (in_obj && video && node ~ /^libcamera_input\./) {print node; found=1; exit}
        in_obj = ($0 ~ /PipeWire:Interface:Node\//)
        node = ""
        video = 0
        next
      }
      in_obj && /node.name = "/ {split($0, a, "\""); node = a[2]}
      in_obj && /media.class = "Video\/Source"/ {video = 1}
      END {if (!found && in_obj && video && node ~ /^libcamera_input\./) print node}
    '
  )"
fi

if [[ -z "$PIPEWIRE_CAMERA_NODE" ]]; then
  echo "Could not auto-detect a libcamera PipeWire node."
  echo "Set it manually, for example:"
  echo "  PIPEWIRE_CAMERA_NODE=libcamera_input.__SB_.PC00.LNK0 pixi run linux-cam"
  exit 1
fi

if ! [[ "$VIRTUAL_CAM_DEVICE" =~ ^/dev/video([0-9]+)$ ]]; then
  echo "Invalid VIRTUAL_CAM_DEVICE: $VIRTUAL_CAM_DEVICE"
  exit 1
fi

echo "Using PipeWire node: $PIPEWIRE_CAMERA_NODE"
echo "Using virtual device: $VIRTUAL_CAM_DEVICE"

cleanup() {
  if [[ -n "${RELAY_PID:-}" ]] && kill -0 "$RELAY_PID" 2>/dev/null; then
    kill "$RELAY_PID" 2>/dev/null || true
    wait "$RELAY_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

gst-launch-1.0 -q \
  pipewiresrc target-object="$PIPEWIRE_CAMERA_NODE" ! \
  "video/x-raw,format=BGRx,width=${CAM_WIDTH},height=${CAM_HEIGHT},framerate=${CAM_FPS}/1" ! \
  videoconvert ! \
  v4l2sink sync=false device="$VIRTUAL_CAM_DEVICE" &
RELAY_PID=$!

sleep 1
if ! kill -0 "$RELAY_PID" 2>/dev/null; then
  echo "Failed to start relay pipeline."
  exit 1
fi

AI_STUDIO_CAM_CAMERA_INDEX="$VIRTUAL_CAM_DEVICE" pixi run python main.py "$@"
