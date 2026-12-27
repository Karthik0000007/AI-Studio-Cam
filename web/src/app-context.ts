import { createContext, useContext } from 'react'
import type { PreferencesChange, SettingsInfo } from './client'
import type { Text } from './i18n'

export interface AppContext {
  text: Text
  settings: SettingsInfo
  /** Save a change. Resolves to false if it was refused, which is shown to the user. */
  change: (change: PreferencesChange) => Promise<boolean>
  reloadSettings: () => Promise<boolean>
  /** Run an action and show the user what went wrong, if anything. */
  attempt: (action: () => Promise<void>) => Promise<boolean>
}

export const Context = createContext<AppContext | null>(null)

export function useApp(): AppContext {
  const app = useContext(Context)
  if (!app) throw new Error('useApp needs the app context')
  return app
}
