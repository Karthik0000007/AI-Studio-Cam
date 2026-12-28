import { useCallback, useEffect, useRef, useState } from 'react'
import { useApp } from '../app-context'
import { api, type VoiceAnswer } from '../client'
import { useStatus } from '../live'
import { MAX_SECONDS, hasMicrophone, record, type Recording } from '../voice'

/** Push to talk: records from the first press to the second. Absent if voice is not installed. */
export function VoiceButton({ onAnswer }: { onAnswer: (answer: VoiceAnswer) => void }) {
  const status = useStatus()
  const isReady = status?.components.find((part) => part.name === 'voice')?.state === 'ready'
  return isReady ? <Installed onAnswer={onAnswer} /> : null
}

function Installed({ onAnswer }: { onAnswer: (answer: VoiceAnswer) => void }) {
  const { text, attempt } = useApp()
  const [microphone, setMicrophone] = useState(true)
  const [step, setStep] = useState<'idle' | 'starting' | 'listening' | 'thinking'>('idle')
  const recording = useRef<Recording | null>(null)
  const isShown = useRef(true)
  const { t } = text

  useEffect(() => {
    const check = () => void hasMicrophone().then(setMicrophone)
    check()
    navigator.mediaDevices?.addEventListener('devicechange', check)
    return () => navigator.mediaDevices?.removeEventListener('devicechange', check)
  }, [])
  useEffect(() => {
    isShown.current = true
    return () => {
      // Leaving the page must turn the microphone off.
      isShown.current = false
      void recording.current?.stop()
      recording.current = null
    }
  }, [])

  const start = async () => {
    setStep('starting')
    const ok = await attempt(async () => {
      const started = await record()
      if (isShown.current) recording.current = started
      else void started.stop()
    })
    setStep(ok ? 'listening' : 'idle')
  }
  const stop = useCallback(async () => {
    const current = recording.current
    if (!current) return
    recording.current = null
    setStep('thinking')
    await attempt(async () => onAnswer(await api.voice(await current.stop(), text.locale)))
    setStep('idle')
  }, [attempt, onAnswer, text.locale])

  useEffect(() => {
    if (step !== 'listening') return
    const timer = setTimeout(() => void stop(), MAX_SECONDS * 1000)
    return () => clearTimeout(timer)
  }, [step, stop])

  return (
    <div className="voice">
      {step === 'listening' ? (
        <button type="button" className="danger" onClick={() => void stop()}>
          {t('voice.stop')}
        </button>
      ) : (
        <button
          type="button"
          disabled={!microphone || step !== 'idle'}
          onClick={() => void start()}
        >
          {t('voice.start')}
        </button>
      )}
      <span className="note" role="status">
        {!microphone && t('error.microphone_unavailable')}
        {step === 'listening' && t('voice.listening')}
        {step === 'thinking' && t('voice.thinking')}
      </span>
    </div>
  )
}
