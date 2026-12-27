import { useCallback, useEffect, useMemo, useState } from 'react'
import { Context, type AppContext } from './app-context'
import { ApiError, api, type SettingsInfo } from './client'
import { Indicator } from './components/Indicator'
import { makeText, type Key, type Locale } from './i18n'
import { useIsLost } from './live'
import { LiveView } from './views/LiveView'
import { MemoriesView } from './views/MemoriesView'
import { SettingsView } from './views/SettingsView'

const views = { live: LiveView, memories: MemoriesView, settings: SettingsView }
type View = keyof typeof views
const names = Object.keys(views) as View[]
const titles: Record<View, Key> = {
  live: 'nav.live',
  memories: 'nav.memories',
  settings: 'nav.settings',
}

const currentView = (): View => names.find((name) => location.hash === `#/${name}`) ?? 'live'
const browserLocale = (): Locale => (navigator.language.startsWith('ja') ? 'ja' : 'en')

export function App() {
  const [settings, setSettings] = useState<SettingsInfo | null>(null)
  const [view, setView] = useState(currentView)
  const [problem, setProblem] = useState<string | null>(null)
  const lost = useIsLost()

  const attempt = useCallback(async (action: () => Promise<void>) => {
    try {
      await action()
      setProblem(null)
      return true
    } catch (error) {
      setProblem(error instanceof ApiError ? error.code : 'internal_error')
      return false
    }
  }, [])
  const reloadSettings = useCallback(
    () => attempt(async () => setSettings(await api.settings())),
    [attempt],
  )

  useEffect(() => {
    // Also after a lost connection, because the app may have been restarted.
    if (!lost) void reloadSettings()
  }, [lost, reloadSettings])
  useEffect(() => {
    const show = () => setView(currentView())
    addEventListener('hashchange', show)
    return () => removeEventListener('hashchange', show)
  }, [])

  const locale = settings?.preferences.locale ?? browserLocale()
  const timezone = settings?.preferences.timezone ?? null
  const text = useMemo(() => makeText(locale, timezone), [locale, timezone])
  useEffect(() => {
    document.documentElement.lang = locale
  }, [locale])

  const context = useMemo<AppContext | null>(
    () =>
      settings && {
        text,
        settings,
        attempt,
        reloadSettings,
        change: (change) => attempt(async () => setSettings(await api.changeSettings(change))),
      },
    [text, settings, attempt, reloadSettings],
  )

  if (!context) {
    return (
      <main className="startup">
        <p role="status">{lost || problem ? text.t('app.unreachable') : text.t('app.loading')}</p>
        {problem && <button onClick={() => void reloadSettings()}>{text.t('app.retry')}</button>}
      </main>
    )
  }
  const Current = views[view]
  return (
    <Context value={context}>
      <header>
        <span className="brand">{text.t('app.name')}</span>
        <nav aria-label={text.t('nav.label')}>
          {names.map((name) => (
            <a key={name} href={`#/${name}`} aria-current={name === view ? 'page' : undefined}>
              {text.t(titles[name])}
            </a>
          ))}
        </nav>
        <Indicator />
      </header>
      {(lost || problem) && (
        <div className="problem" role="alert">
          <span>{lost ? text.t('app.unreachable') : text.error(problem ?? '')}</span>
          {!lost && <button onClick={() => setProblem(null)}>{text.t('app.dismiss')}</button>}
        </div>
      )}
      <main>
        <Current />
      </main>
    </Context>
  )
}
