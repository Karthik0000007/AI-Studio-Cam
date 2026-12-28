/** Records from the microphone, only in memory and only between start and stop. */
import { ApiError } from './client'

export const SAMPLE_RATE = 16_000
export const MAX_SECONDS = 10
const OPEN_MS = 5000

export interface Recording {
  /** End the recording and return it as the server expects it. */
  stop: () => Promise<Int16Array<ArrayBuffer>>
}

export async function hasMicrophone(): Promise<boolean> {
  const devices = (await navigator.mediaDevices?.enumerateDevices()) ?? []
  return devices.some((device) => device.kind === 'audioinput')
}

export async function record(): Promise<Recording> {
  let stream: MediaStream
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1 } })
  } catch {
    throw new ApiError('microphone_unavailable') // There is none, or its use was refused.
  }
  const context = new AudioContext()
  const release = () => {
    for (const track of stream.getTracks()) track.stop()
    void context.close()
  }
  const blocks: Float32Array[] = []
  try {
    await context.audioWorklet.addModule('/recorder.js')
    const recorder = new AudioWorkletNode(context, 'recorder', { numberOfOutputs: 0 })
    // Opening a microphone can take a second. Wait for it, so that no word is lost.
    await new Promise<void>((started, failed) => {
      const timer = setTimeout(() => failed(new ApiError('microphone_unavailable')), OPEN_MS)
      recorder.port.onmessage = (event: MessageEvent<Float32Array>) => {
        blocks.push(event.data)
        clearTimeout(timer)
        started()
      }
      context.createMediaStreamSource(stream).connect(recorder)
    })
  } catch (error) {
    release()
    throw error
  }
  return {
    stop: async () => {
      const rate = context.sampleRate
      release()
      return toPcm(await resample(blocks, rate))
    },
  }
}

async function resample(blocks: Float32Array[], rate: number): Promise<Float32Array> {
  const length = blocks.reduce((sum, block) => sum + block.length, 0)
  if (!length) return new Float32Array()
  const buffer = new AudioBuffer({ length, sampleRate: rate })
  let position = 0
  for (const block of blocks) {
    buffer.getChannelData(0).set(block, position)
    position += block.length
  }
  const context = new OfflineAudioContext(1, Math.ceil((length / rate) * SAMPLE_RATE), SAMPLE_RATE)
  const source = new AudioBufferSourceNode(context, { buffer })
  source.connect(context.destination)
  source.start()
  return (await context.startRendering()).getChannelData(0)
}

export function toPcm(samples: Float32Array): Int16Array<ArrayBuffer> {
  const kept = samples.subarray(0, SAMPLE_RATE * MAX_SECONDS)
  return Int16Array.from(kept, (value) => Math.max(-32768, Math.min(32767, value * 32768)))
}
