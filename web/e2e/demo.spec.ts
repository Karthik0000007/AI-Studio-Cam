/** Records the demo of the README from the real app. See CONTRIBUTING.md. */
import { mkdirSync, writeFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import type { Page } from '@playwright/test'
import { makeText, type Locale } from '../src/i18n'
import { expect, test } from './app'

const captions = {
  en: {
    off: 'The camera is off until you start it.',
    live: 'Objects are found on this computer. Nothing is saved yet.',
    explain: 'Before anything is saved, the app explains what, where and for how long.',
    saving: 'Now it saves a picture when something changes. The sign always shows it.',
    cat: 'A cat takes the place of the cup, so the app saves a new memory.',
    memories: 'All memories, newest first.',
    ask: 'Ask in your own words…',
    answer: '…and see when it was last in view, with the pictures.',
    describe: 'You can also describe what a picture looked like.',
    details: 'Every memory shows why it was saved, and can be deleted.',
    other: 'Questions in Japanese work too: “Where is the cup?”',
    delete: 'You can delete everything at any time.',
    empty: 'Gone.',
  },
  ja: {
    off: 'カメラは、開始するまでオフです。',
    live: '物の検出はこのコンピューターの中で行います。まだ何も保存しません。',
    explain: '保存を始める前に、何を、どこに、いつまで保存するかを説明します。',
    saving: '変化があると画像を保存します。状態は右上にいつも表示されます。',
    cat: 'カップの代わりに猫が現れたので、新しい記憶を保存します。',
    memories: 'すべての記憶を新しい順に表示します。',
    ask: '普段の言葉で質問すると…',
    answer: '…最後に見た時刻と画像が表示されます。',
    describe: '画像の様子を言葉で説明して探すこともできます。',
    details: '記憶ごとに保存の理由を確認でき、削除もできます。',
    other: '英語でも質問できます。',
    delete: 'いつでもすべて削除できます。',
    empty: '削除されました。',
  },
}
const questions = {
  en: { cup: 'Where is my cup?', picture: 'a furry animal', other: 'コップはどこ？' },
  ja: { cup: 'コップはどこ？', picture: '毛がふわふわした動物', other: 'Where is my cup?' },
}

/** Show a line of text below the page, in front of open windows too. */
async function caption(page: Page, text: string) {
  await page.evaluate((text) => {
    const old = document.getElementById('caption')
    const bar = old ?? document.body.appendChild(document.createElement('div'))
    if (old) old.hidePopover()
    bar.id = 'caption'
    bar.popover = 'manual'
    bar.textContent = text
    Object.assign(bar.style, {
      inset: 'auto 0 0 0',
      width: '100%',
      boxSizing: 'border-box',
      margin: '0',
      border: '0',
      padding: '16px 24px',
      background: '#16202b',
      color: '#fff',
      font: '600 24px system-ui',
      textAlign: 'center',
    })
    bar.showPopover()
  }, text)
}

/** The real path would publish the user name of whoever records the demo. */
async function hideFolder(page: Page) {
  await page.route('**/api/v1/settings', async (route) => {
    const response = await route.fetch()
    const settings = await response.json()
    if (settings.storage) settings.storage.folder = 'C:\\Users\\you\\AppData\\Local\\ai-studio-cam'
    await route.fulfill({ response, json: settings })
  })
}

test.use({ viewport: { width: 1200, height: 860 } })

for (const locale of ['en', 'ja'] as const) {
  test(`demo in ${locale}`, async ({ page, address }) => {
    const { t, object, named } = makeText(locale satisfies Locale, 'Asia/Tokyo')
    const say = captions[locale]
    const ask = questions[locale]
    const folder = resolve(process.env.DEMO!, locale)
    mkdirSync(folder, { recursive: true })
    const steps: { file: string; seconds: number }[] = []
    async function step(text: string, seconds: number) {
      await caption(page, text)
      await page.waitForFunction(() =>
        [...document.querySelectorAll<HTMLImageElement>('.card img')]
          .filter((image) => image.getBoundingClientRect().top < innerHeight)
          .every((image) => image.complete && image.naturalWidth > 0),
      )
      const file = `${String(steps.length).padStart(2, '0')}.png`
      await page.screenshot({ path: join(folder, file) })
      steps.push({ file, seconds })
    }
    const box = (name: string) => page.locator('.box', { hasText: object(name) }).first()
    const link = (name: Parameters<typeof t>[0]) => page.getByRole('link', { name: t(name) })
    const search = page.getByRole('searchbox')
    async function submit(question: string) {
      await search.fill(question)
      await page.getByRole('button', { name: t('memories.search'), exact: true }).click()
    }

    await hideFolder(page)
    await page.goto(address)
    if (locale === 'ja') {
      const english = makeText('en', null)
      await page.getByRole('link', { name: english.t('nav.settings') }).click()
      await page.getByLabel(english.t('settings.language'), { exact: true }).selectOption('ja')
      await expect(page.locator('html')).toHaveAttribute('lang', 'ja')
      await link('nav.live').click()
    }
    await step(say.off, 4)

    await page.getByRole('button', { name: t('live.start') }).click()
    await expect(box('cup')).toBeVisible()
    await step(say.live, 7)

    await page.getByRole('switch', { name: t('saving.switch') }).click()
    await expect(page.getByRole('dialog')).toBeVisible()
    await step(say.explain, 11)
    await page.getByRole('button', { name: t('saving.turn_on') }).click()
    await expect(page.locator('.indicator')).toHaveText(t('indicator.saving'))
    await expect(box('cat')).toBeVisible()
    await expect(box('cup')).toBeVisible()
    await step(say.saving, 7)
    await expect(box('cat')).toBeVisible()
    await step(say.cat, 6)
    // Until the pictures have been described, so that they can be compared with words.
    await page.waitForTimeout(8_000)

    await link('nav.memories').click()
    await expect(page.locator('.card').nth(1)).toBeVisible()
    await step(say.memories, 5)
    await search.fill(ask.cup)
    await step(say.ask, 3)
    await submit(ask.cup)
    await expect(page.locator('.answer')).toContainText(object('cup'))
    await step(say.answer, 7)
    await submit(ask.picture)
    const looksSimilar = page.locator('.card', { hasText: named('match', 'visual') })
    await expect(looksSimilar.first()).toBeVisible()
    await step(say.describe, 7)
    await looksSimilar.first().click()
    await expect(page.getByRole('dialog').getByRole('img')).toBeVisible()
    await step(say.details, 5)
    await page.getByRole('dialog').getByRole('button', { name: t('common.close') }).click()
    await submit(ask.other)
    await expect(page.locator('.answer')).toContainText(object('cup'))
    await step(say.other, 6)

    await link('nav.settings').click()
    await page.getByRole('button', { name: t('settings.delete_all'), exact: true }).click()
    await expect(page.getByRole('dialog')).toBeVisible()
    await step(say.delete, 5)
    await page.getByRole('button', { name: t('settings.delete_all_confirm') }).click()
    const deleted = page.getByText(t('settings.deleted'))
    await deleted.evaluate((element) => element.scrollIntoView({ block: 'center' }))
    await step(say.empty, 3)
    writeFileSync(join(folder, 'steps.json'), JSON.stringify(steps))
  })
}
