import { useState } from 'react'
import { useApp } from '../app-context'
import { Dialog } from './Dialog'

const EXPLAINED = 'aisc.saving-explained'

/** Turns saving on or off. The first time, it explains what that means. */
export function SavingSwitch() {
  const { text, settings, change } = useApp()
  const [explaining, setExplaining] = useState(false)
  const { memory_enabled: enabled, retention_days, max_storage_mb } = settings.preferences
  const { t } = text

  const toggle = () => {
    if (!enabled && !localStorage.getItem(EXPLAINED)) setExplaining(true)
    else void change({ memory_enabled: !enabled })
  }
  const accept = async () => {
    setExplaining(false)
    if (await change({ memory_enabled: true })) localStorage.setItem(EXPLAINED, 'yes')
  }
  return (
    <>
      <label className="switch">
        <input type="checkbox" role="switch" checked={enabled} onChange={toggle} />
        {t('saving.switch')}
      </label>
      {explaining && (
        <Dialog
          title={t('saving.explain_title')}
          onClose={() => setExplaining(false)}
          actions={
            <>
              <button onClick={() => setExplaining(false)}>{t('common.cancel')}</button>
              <button className="primary" onClick={() => void accept()}>
                {t('saving.turn_on')}
              </button>
            </>
          }
        >
          <ul className="explanation">
            <li>{t('saving.explain_what')}</li>
            <li>{t('saving.explain_where', { folder: settings.storage?.folder ?? '' })}</li>
            <li>
              {t('saving.explain_how_long', {
                days: text.count('settings.days', retention_days),
                size: text.size(max_storage_mb * 1024 ** 2),
              })}
            </li>
            <li>{t('saving.explain_faces')}</li>
            <li>{t('saving.explain_delete')}</li>
          </ul>
        </Dialog>
      )}
    </>
  )
}
