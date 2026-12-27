/** Everything the user reads goes through here, in the language and time zone they chose. */
import en from '../locales/en.json' with { type: 'json' }
import ja from '../locales/ja.json' with { type: 'json' }

export type Locale = 'en' | 'ja'
export type Key = keyof typeof en
type CountKey = Key extends infer K ? (K extends `${infer Base}_other` ? Base : never) : never
type Values = Record<string, string | number>

// The types make a missing translation a build error.
const messages: Record<Locale, Record<Key, string>> = { en, ja }

export type Text = ReturnType<typeof makeText>

export function makeText(locale: Locale, timeZone: string | null) {
  const all = messages[locale]
  const zone = validZone(timeZone)
  const plural = new Intl.PluralRules(locale)
  const list = new Intl.ListFormat(locale, { type: 'conjunction' })
  const number = new Intl.NumberFormat(locale, { maximumFractionDigits: 1 })
  const format = (options: Intl.DateTimeFormatOptions) =>
    new Intl.DateTimeFormat(locale, { ...options, timeZone: zone })
  const timeFormat = format({ dateStyle: 'medium', timeStyle: 'short' })
  const dayFormat = format({ dateStyle: 'full' })
  const clockFormat = format({ hour: 'numeric', minute: '2-digit' })

  const fill = (text: string, values: Values) =>
    text.replace(/\{(\w+)\}/g, (_, name: string) => String(values[name] ?? ''))
  const find = (key: string): string | undefined =>
    Object.hasOwn(all, key) ? all[key as Key] : undefined

  const text = {
    locale,
    t: (key: Key, values: Values = {}) => fill(all[key], values),
    count: (key: CountKey, count: number, values: Values = {}) => {
      const form = plural.select(count) === 'one' ? 'one' : 'other'
      return fill(all[`${key}_${form}` as Key], { count: number.format(count), ...values })
    },
    object: (name: string) => find(`object.${name}`) ?? name,
    objects: (names: string[]) => list.format([...new Set(names)].map((name) => text.object(name))),
    objectCounts: (counts: Record<string, number>) =>
      list.format(
        Object.entries(counts).map(([name, count]) =>
          count > 1 ? `${text.object(name)} × ${count}` : text.object(name),
        ),
      ),
    error: (code: string) => find(`error.${code}`) ?? all['error.internal_error'],
    named: (kind: 'component' | 'state' | 'reason' | 'match', name: string) =>
      find(`${kind}.${name}`) ?? name,
    time: (iso: string) => timeFormat.format(new Date(iso)),
    day: (iso: string) => dayFormat.format(new Date(iso)),
    clock: (iso: string) => clockFormat.format(new Date(iso)),
    size: (bytes: number) => {
      const megabytes = bytes / 1024 ** 2
      return megabytes < 1024
        ? `${number.format(megabytes)} MB`
        : `${number.format(megabytes / 1024)} GB`
    },
  }
  return text
}

/** Undefined means the zone of the computer, also for a zone this browser does not know. */
function validZone(timeZone: string | null): string | undefined {
  if (!timeZone) return undefined
  try {
    new Intl.DateTimeFormat('en', { timeZone })
    return timeZone
  } catch {
    return undefined
  }
}
