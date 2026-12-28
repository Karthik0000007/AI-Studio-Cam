/** What a user does, from an empty app to a deleted memory, without a terminal. */
import type { Page } from '@playwright/test'
import { makeText, type Locale } from '../src/i18n'
import { expect, test } from './app'

/** Only written on request, so that a test run does not change files of the project. */
async function screenshot(page: Page, name: string) {
  if (process.env.SCREENSHOTS) {
    await page.screenshot({ path: `${process.env.SCREENSHOTS}/${name}.png` })
  }
}

async function open(page: Page, address: string, locale: Locale) {
  const english = makeText('en', null)
  await page.goto(address)
  if (locale === 'en') return
  await page.getByRole('link', { name: english.t('nav.settings') }).click()
  await page.getByLabel(english.t('settings.language'), { exact: true }).selectOption(locale)
  await expect(page.locator('html')).toHaveAttribute('lang', locale)
  await page.getByRole('link', { name: makeText(locale, null).t('nav.live') }).click()
}

const questions = {
  en: { cup: 'Where is my cup?', yesterday: 'What happened yesterday?' },
  ja: { cup: 'コップはどこ？', yesterday: '昨日何があった？' },
}

for (const locale of ['en', 'ja'] as const) {
  const { t, object, named } = makeText(locale, 'Asia/Tokyo')
  const question = questions[locale]

  test.describe(`in ${locale}`, () => {
    test('watch, save, search, open and delete', async ({ page, address }) => {
      const indicator = page.locator('.indicator')
      await open(page, address, locale)
      await expect(indicator).toHaveText(t('indicator.off'))

      await page.getByRole('button', { name: t('live.start') }).click()
      await expect(indicator).toHaveText(t('indicator.not_saving'))
      await expect(page.locator('.box', { hasText: object('cup') }).first()).toBeVisible()
      await expect(page.getByRole('img', { name: t('live.video') })).toBeVisible()
      await expect(page.getByRole('button', { name: t('live.snapshot') })).toBeDisabled()

      await page.getByRole('switch', { name: t('saving.switch') }).click()
      const explanation = page.getByRole('dialog', { name: t('saving.explain_title') })
      await expect(explanation.getByRole('listitem')).toHaveCount(5)
      await explanation.getByRole('button', { name: t('common.cancel') }).click()
      await expect(indicator).toHaveText(t('indicator.not_saving'))
      await page.getByRole('switch', { name: t('saving.switch') }).click()
      await explanation.getByRole('button', { name: t('saving.turn_on') }).click()
      await expect(indicator).toHaveText(t('indicator.saving'))

      await expect(page.locator('.box', { hasText: object('cup') }).first()).toBeVisible()
      await page.getByRole('button', { name: t('live.snapshot') }).click()
      await expect(page.getByText(t('live.snapshot_saved'))).toBeVisible()
      await screenshot(page, `live-${locale}`)
      await expect(page.locator('.box', { hasText: object('cat') }).first()).toBeVisible()

      await page.getByRole('link', { name: t('nav.memories') }).click()
      await expect(page.locator('.card').first()).toBeVisible()
      await page.getByRole('searchbox').fill(question.cup)
      await page.getByRole('button', { name: t('memories.search'), exact: true }).click()
      await expect(page.locator('.answer')).toContainText(object('cup'))
      const found = page.locator('.card', { hasText: named('match', 'detected') })
      await expect(found.first()).toBeVisible()
      await screenshot(page, `search-${locale}`)

      const count = await page.locator('.card').count()
      const picture = await found.first().getByRole('presentation').getAttribute('src')
      await found.first().click()
      const details = page.getByRole('dialog')
      await expect(details.getByRole('img')).toBeVisible()
      await details.getByRole('button', { name: t('memory.delete') }).click()
      await details.getByRole('button', { name: t('memory.delete_confirm') }).click()
      await expect(details).toBeHidden()
      await expect(page.locator('.card')).toHaveCount(count - 1)
      const deleted = await page.request.get(address + picture)
      expect(deleted.status()).toBe(404)

      await page.getByRole('searchbox').fill(question.yesterday)
      await page.getByRole('button', { name: t('memories.search'), exact: true }).click()
      await expect(page.getByText(t('memories.no_results'))).toBeVisible()
      await expect(page.locator('.answer')).toHaveText(t('answer.no_matches'))
      await screenshot(page, `no-results-${locale}`)

      await page.getByRole('link', { name: t('nav.live') }).click()
      await page.getByRole('button', { name: t('live.pause') }).click()
      await expect(indicator).toHaveText(t('indicator.off'))

      await page.getByRole('link', { name: t('nav.settings') }).click()
      await page.getByRole('button', { name: t('settings.delete_all'), exact: true }).click()
      await page.getByRole('button', { name: t('settings.delete_all_confirm') }).click()
      await expect(page.getByText(t('settings.deleted'))).toBeVisible()
      await page.getByRole('link', { name: t('nav.memories') }).click()
      await expect(page.getByText(t('memories.empty_title'))).toBeVisible()
    })

    test.describe('without a camera', () => {
      test.use({ source: 'camera:99' })

      test('the problem is explained and the rest works', async ({ page, address }) => {
        await open(page, address, locale)
        await page.getByRole('button', { name: t('live.start') }).click()

        await expect(page.locator('.picture')).toHaveText(t('error.camera_unavailable'))
        await expect(page.locator('.indicator')).toHaveText(t('indicator.waiting'))
        await screenshot(page, `camera-missing-${locale}`)

        await page.getByRole('link', { name: t('nav.memories') }).click()
        await expect(page.getByText(t('memories.empty_title'))).toBeVisible()
        await page.getByRole('searchbox').fill(question.cup)
        await page.getByRole('button', { name: t('memories.search'), exact: true }).click()
        await expect(page.locator('.answer')).toContainText(object('cup'))
      })
    })
  })
}
