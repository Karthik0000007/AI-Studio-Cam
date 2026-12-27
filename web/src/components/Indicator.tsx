import { useApp } from '../app-context'
import type { Status } from '../client'
import type { Key } from '../i18n'
import { useStatus } from '../live'

type Mode = 'off' | 'waiting' | 'not_saving' | 'saving'

function modeOf(status: Status | null): Mode {
  if (status?.session !== 'running') return 'off'
  const camera = status.components.find((part) => part.name === 'camera')
  if (camera?.code === 'source_ended') return 'off'
  if (camera?.state !== 'ready') return 'waiting'
  return status.saving ? 'saving' : 'not_saving'
}

/** Always visible, so that nobody is recorded without a sign of it. */
export function Indicator() {
  const { text } = useApp()
  const mode = modeOf(useStatus())
  return (
    <p className="indicator" data-mode={mode} role="status">
      <span className="lamp" aria-hidden="true" />
      {text.t(`indicator.${mode}` as Key)}
    </p>
  )
}
