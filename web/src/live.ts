/** The connection for live updates. Frames arrive several times a second, so only the
 *  components that show them subscribe to them. */
import { useSyncExternalStore } from 'react'
import type { FrameMessage, LiveMessage, Status } from './client'

const RETRY_MS = 1000

class LiveConnection {
  status: Status | null = null
  frame: FrameMessage | null = null
  lost = false
  private readonly listeners = new Set<() => void>()
  private started = false

  readonly subscribe = (listener: () => void) => {
    this.listeners.add(listener)
    if (!this.started) {
      this.started = true
      this.connect()
    }
    return () => void this.listeners.delete(listener)
  }

  private connect() {
    const socket = new WebSocket(`ws://${location.host}/api/v1/live`)
    socket.onopen = () => this.change(() => (this.lost = false))
    socket.onmessage = (event: MessageEvent<string>) => {
      const message = JSON.parse(event.data) as LiveMessage
      this.change(() => {
        if (message.type === 'frame') this.frame = message
        else {
          this.status = message.status
          if (message.status.session !== 'running') this.frame = null
        }
      })
    }
    socket.onclose = () => {
      this.change(() => {
        this.lost = true
        this.status = null
        this.frame = null
      })
      setTimeout(() => this.connect(), RETRY_MS)
    }
  }

  private change(apply: () => void) {
    apply()
    for (const listener of this.listeners) listener()
  }
}

const connection = new LiveConnection()

export const useStatus = () => useSyncExternalStore(connection.subscribe, () => connection.status)
export const useFrame = () => useSyncExternalStore(connection.subscribe, () => connection.frame)
export const useIsLost = () => useSyncExternalStore(connection.subscribe, () => connection.lost)
