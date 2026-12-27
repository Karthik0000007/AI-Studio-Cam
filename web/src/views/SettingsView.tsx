import { useEffect, useId, useState, type ReactNode } from 'react'
import { useApp } from '../app-context'
import { api, type PreferencesChange } from '../client'
import { Dialog } from '../components/Dialog'
import { SavingSwitch } from '../components/SavingSwitch'
import type { Locale } from '../i18n'
import { useStatus } from '../live'

const DAYS = [1, 3, 7, 14, 30, 90, 365]
const MEGABYTES = [512, 1024, 2048, 5120, 10240, 20480]
const withCurrent = (choices: number[], current: number) =>
  [...new Set([...choices, current])].sort((a, b) => a - b)

export function SettingsView() {
  const { text, settings, change, reloadSettings } = useApp()
  const [pending, setPending] = useState<PreferencesChange | null>(null)
  const { face_masking, retention_days, max_storage_mb, timezone, locale } = settings.preferences
  const { t } = text

  // The storage in use has changed since the app was opened.
  useEffect(() => void reloadSettings(), [reloadSettings])

  /** A lower limit deletes memories at once, so ask first. */
  const limit = (name: 'retention_days' | 'max_storage_mb', value: number) => {
    if (value < settings.preferences[name]) setPending({ [name]: value })
    else void change({ [name]: value })
  }
  return (
    <div className="settings">
      <h1>{t('settings.title')}</h1>
      <section>
        <h2>{t('settings.privacy')}</h2>
        <SavingSwitch />
        <label className="switch">
          <input
            type="checkbox"
            role="switch"
            checked={face_masking}
            onChange={() => void change({ face_masking: !face_masking })}
          />
          {t('settings.masking')}
        </label>
        <p className="note">
          {face_masking ? t('settings.masking_note') : t('settings.masking_off_note')}
        </p>
        <Field label={t('settings.retention')}>
          {(id) => (
            <select
              id={id}
              value={retention_days}
              onChange={(event) => limit('retention_days', Number(event.target.value))}
            >
              {withCurrent(DAYS, retention_days).map((days) => (
                <option key={days} value={days}>
                  {text.count('settings.days', days)}
                </option>
              ))}
            </select>
          )}
        </Field>
        <Field label={t('settings.max_storage')}>
          {(id) => (
            <select
              id={id}
              value={max_storage_mb}
              onChange={(event) => limit('max_storage_mb', Number(event.target.value))}
            >
              {withCurrent(MEGABYTES, max_storage_mb).map((size) => (
                <option key={size} value={size}>
                  {text.size(size * 1024 ** 2)}
                </option>
              ))}
            </select>
          )}
        </Field>
      </section>
      <section>
        <h2>{t('settings.display')}</h2>
        <Field label={t('settings.language')}>
          {(id) => (
            <select
              id={id}
              value={locale}
              onChange={(event) => void change({ locale: event.target.value as Locale })}
            >
              <option value="en">{t('settings.language_en')}</option>
              <option value="ja">{t('settings.language_ja')}</option>
            </select>
          )}
        </Field>
        <Field label={t('settings.timezone')}>
          {(id) => (
            <select
              id={id}
              value={timezone ?? ''}
              onChange={(event) => void change({ timezone: event.target.value || null })}
            >
              <option value="">{t('settings.timezone_computer')}</option>
              {zones(timezone).map((zone) => (
                <option key={zone}>{zone}</option>
              ))}
            </select>
          )}
        </Field>
      </section>
      <YourData />
      <Diagnostics />
      {pending && (
        <Dialog
          title={t('settings.less_title')}
          onClose={() => setPending(null)}
          actions={
            <>
              <button onClick={() => setPending(null)}>{t('common.cancel')}</button>
              <button
                className="danger"
                onClick={() => {
                  setPending(null)
                  void change(pending)
                }}
              >
                {t('settings.less_confirm')}
              </button>
            </>
          }
        >
          <p>{t('settings.less_text')}</p>
        </Dialog>
      )}
    </div>
  )
}

/** The label must not surround the list, or its name would include every choice. */
function Field({ label, children }: { label: string; children: (id: string) => ReactNode }) {
  const id = useId()
  return (
    <div className="field">
      <label htmlFor={id}>{label}</label>
      {children(id)}
    </div>
  )
}

const zones = (current: string | null) => {
  const known = Intl.supportedValuesOf('timeZone')
  return current && !known.includes(current) ? [current, ...known] : known
}

function YourData() {
  const { text, settings, attempt, reloadSettings } = useApp()
  const [asking, setAsking] = useState(false)
  const [deleted, setDeleted] = useState(false)
  const { storage } = settings
  const { t } = text

  const deleteAll = async () => {
    setAsking(false)
    if (await attempt(api.deleteAll)) {
      setDeleted(true)
      await reloadSettings()
    }
  }
  return (
    <section>
      <h2>{t('settings.data')}</h2>
      {storage ? (
        <>
          <p>{text.count('settings.used', storage.memories, { size: text.size(storage.bytes) })}</p>
          <p className="note">{t('settings.folder', { folder: storage.folder })}</p>
        </>
      ) : (
        <p>{t('settings.storage_unavailable')}</p>
      )}
      <div className="controls">
        <a className="button" href="/api/v1/export" download>
          {t('settings.export')}
        </a>
        <button className="danger" onClick={() => setAsking(true)}>
          {t('settings.delete_all')}
        </button>
      </div>
      <p className="note" role="status">
        {deleted && t('settings.deleted')}
      </p>
      {asking && (
        <Dialog
          title={t('settings.delete_all_title')}
          onClose={() => setAsking(false)}
          actions={
            <>
              <button onClick={() => setAsking(false)}>{t('common.cancel')}</button>
              <button className="danger" onClick={() => void deleteAll()}>
                {t('settings.delete_all_confirm')}
              </button>
            </>
          }
        >
          <p>{t('settings.delete_all_text')}</p>
        </Dialog>
      )}
    </section>
  )
}

function Diagnostics() {
  const { text } = useApp()
  const status = useStatus()
  const { t } = text
  return (
    <section>
      <h2>{t('diagnostics.title')}</h2>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th scope="col">{t('diagnostics.part')}</th>
              <th scope="col">{t('diagnostics.state')}</th>
              <th scope="col">{t('diagnostics.since')}</th>
              <th scope="col">{t('diagnostics.problem')}</th>
            </tr>
          </thead>
          <tbody>
            {status?.components.map((part) => (
              <tr key={part.name}>
                <th scope="row">{text.named('component', part.name)}</th>
                <td>{text.named('state', part.state)}</td>
                <td>{text.time(part.since)}</td>
                <td>
                  {part.code && part.code !== 'paused'
                    ? text.error(part.code)
                    : t('diagnostics.no_problem')}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  )
}
