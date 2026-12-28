import { describe, expect, test } from 'vitest'
import { answerText } from '../src/answer'
import type { Answer } from '../src/client'
import { makeText } from '../src/i18n'

const en = makeText('en', 'Asia/Tokyo')
const ja = makeText('ja', 'Asia/Tokyo')

const answer = (code: Answer['code'], params: Partial<Answer['params']> = {}): Answer => ({
  code,
  params: {
    object: null,
    at: null,
    count: null,
    objects: null,
    object_counts: null,
    start: null,
    end: null,
    ...params,
  },
})

describe('text', () => {
  test('counts use the right form', () => {
    expect(en.count('settings.days', 1)).toBe('1 day')
    expect(en.count('settings.days', 7)).toBe('7 days')
    expect(ja.count('settings.days', 7)).toBe('7日')
  })

  test('objects are translated, and unknown ones are shown as they are', () => {
    expect(ja.object('cell phone')).toBe('スマートフォン')
    expect(ja.object('spaceship')).toBe('spaceship')
  })

  test('times are shown in the chosen zone', () => {
    expect(en.time('2027-01-14T23:30:00Z')).toContain('8:30')
    expect(ja.day('2027-01-14T23:30:00Z')).toContain('1月15日')
  })

  test('an impossible time zone does not break the app', () => {
    expect(makeText('en', 'Mars/Base').time('2027-01-14T23:30:00Z')).toContain('2027')
  })

  test('unknown error codes still give a message', () => {
    expect(en.error('model_missing')).toContain('aisc models fetch')
    expect(en.error('something_new')).toBe(en.t('error.internal_error'))
  })

  test('sizes are readable', () => {
    expect(en.size(0)).toBe('0 MB')
    expect(en.size(1_500_000)).toBe('1.4 MB')
    expect(en.size(2 * 1024 ** 3)).toBe('2 GB')
  })
})

describe('answers', () => {
  test('last seen', () => {
    const params = { object: 'cup', at: '2027-01-14T23:30:00Z' }
    expect(answerText(en, answer('last_seen', params))).toMatch(/^Last seen .*8:30.*: cup\.$/)
    expect(answerText(ja, answer('last_seen', params))).toMatch(/^カップを最後に見たのは .*8:30/)
  })

  test('found with and without objects', () => {
    expect(answerText(en, answer('found', { count: 1, objects: ['cup'] }))).toBe('1 memory: cup')
    expect(answerText(ja, answer('found', { count: 3, objects: [] }))).toBe('記憶は3件です。')
  })

  test('recap lists what was seen, with and without a time', () => {
    const counts = { count: 3, object_counts: { cup: 3, book: 1 } }
    expect(answerText(en, answer('recap', counts))).toBe(
      '3 memories in total. Seen: cup × 3 and book.',
    )
    const range = { start: '2027-01-14T23:25:00Z', end: '2027-01-14T23:35:00Z' }
    expect(answerText(en, answer('recap', { ...counts, ...range }))).toMatch(/8:25.*8:35/)
  })

  test('every answer has a sentence without open placeholders', () => {
    const codes: Answer['code'][] = [
      'in_view',
      'view_empty',
      'view_unavailable',
      'last_seen',
      'not_seen',
      'found',
      'not_detected',
      'visual_matches',
      'visual_unavailable',
      'recap',
      'no_matches',
    ]
    for (const code of codes) {
      for (const text of [en, ja]) expect(answerText(text, answer(code))).not.toMatch(/[{}]/)
    }
  })
})
