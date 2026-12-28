import { expect, test } from 'vitest'
import { MAX_SECONDS, SAMPLE_RATE, toPcm } from '../src/voice'

test('samples become 16-bit values and loud ones do not overflow', () => {
  expect([...toPcm(new Float32Array([0, 0.5, -0.5, 1, -1, 2, -2]))]).toEqual([
    0, 16384, -16384, 32767, -32768, 32767, -32768,
  ])
})

test('a recording is never longer than the server accepts', () => {
  expect(toPcm(new Float32Array(SAMPLE_RATE * (MAX_SECONDS + 1))).length).toBe(
    SAMPLE_RATE * MAX_SECONDS,
  )
})
