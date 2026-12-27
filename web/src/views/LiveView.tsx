import { useEffect, useState } from 'react'
import { useApp } from '../app-context'
import { api, type FrameMessage, type Status } from '../client'
import { SavingSwitch } from '../components/SavingSwitch'
import { useFrame, useStatus } from '../live'

export function LiveView() {
  const { text, settings, attempt } = useApp()
  const status = useStatus()
  const [busy, setBusy] = useState(false)
  const [saved, setSaved] = useState(false)
  const { t } = text
  const session = status?.session ?? 'stopped'
  const isReady = status?.components.find((part) => part.name === 'camera')?.state === 'ready'

  useEffect(() => {
    if (!saved) return
    const timer = setTimeout(() => setSaved(false), 4000)
    return () => clearTimeout(timer)
  }, [saved])

  const run = async (action: () => Promise<unknown>) => {
    setBusy(true)
    const ok = await attempt(async () => void (await action()))
    setBusy(false)
    return ok
  }
  return (
    <div className="live">
      <h1 className="visually-hidden">{t('live.title')}</h1>
      <section>
        <Picture status={status} />
        <div className="controls">
          {session !== 'running' ? (
            <button
              className="primary"
              disabled={busy}
              onClick={() => void run(() => api.session('start'))}
            >
              {session === 'paused' ? t('live.resume') : t('live.start')}
            </button>
          ) : (
            <button disabled={busy} onClick={() => void run(() => api.session('pause'))}>
              {t('live.pause')}
            </button>
          )}
          {session !== 'stopped' && (
            <button disabled={busy} onClick={() => void run(() => api.session('stop'))}>
              {t('live.stop')}
            </button>
          )}
          <button
            disabled={busy || !isReady || !settings.preferences.memory_enabled}
            onClick={() => void run(api.snapshot).then(setSaved)}
          >
            {t('live.snapshot')}
          </button>
          <SavingSwitch />
        </div>
        <p className="note" role="status">
          {saved
            ? t('live.snapshot_saved')
            : !settings.preferences.memory_enabled && t('live.snapshot_needs_saving')}
        </p>
      </section>
      <aside>
        <InView />
        <h2>{t('live.parts')}</h2>
        <ul className="parts">
          {status?.components.map((part) => (
            <li key={part.name} data-state={part.state}>
              <span>{text.named('component', part.name)}</span>
              <strong>{text.named('state', part.state)}</strong>
              {part.code && part.code !== 'paused' && <small>{text.error(part.code)}</small>}
            </li>
          ))}
        </ul>
      </aside>
    </div>
  )
}

function Picture({ status }: { status: Status | null }) {
  const { t } = useApp().text
  const frame = useFrame()
  if (status?.session !== 'running') {
    return (
      <div className="picture">
        <p>{status?.session === 'paused' ? t('live.paused') : t('live.off')}</p>
      </div>
    )
  }
  if (!frame) return <WaitingPicture status={status} />
  return (
    <div className="picture" style={{ aspectRatio: `${frame.width} / ${frame.height}` }}>
      <img src="/api/v1/stream.mjpg" alt={t('live.video')} />
      <Boxes frame={frame} />
    </div>
  )
}

function WaitingPicture({ status }: { status: Status }) {
  const { text } = useApp()
  const broken = status.components.find(
    (part) => (part.name === 'camera' || part.name === 'detector') && part.code,
  )
  return (
    <div className="picture">
      <p>{broken?.code ? text.error(broken.code) : text.t('live.waiting')}</p>
    </div>
  )
}

function Boxes({ frame }: { frame: FrameMessage }) {
  const { text } = useApp()
  const share = (value: number, whole: number) => `${(100 * value) / whole}%`
  return frame.detections.map(
    ({ class_name, confidence, box: [left, top, right, bottom] }, place) => (
      <div
        key={place}
        className="box"
        aria-hidden="true"
        style={{
          left: share(left, frame.width),
          top: share(top, frame.height),
          width: share(right - left, frame.width),
          height: share(bottom - top, frame.height),
        }}
      >
        <span>
          {text.object(class_name)} {Math.round(confidence * 100)}%
        </span>
      </div>
    ),
  )
}

function InView() {
  const { text } = useApp()
  const frame = useFrame()
  const counts: Record<string, number> = {}
  for (const { class_name } of frame?.detections ?? []) {
    counts[class_name] = (counts[class_name] ?? 0) + 1
  }
  return (
    <>
      <h2>{text.t('live.in_view')}</h2>
      <p>{frame?.detections.length ? text.objectCounts(counts) : text.t('live.nothing')}</p>
    </>
  )
}
