/** Voice, with a simulated microphone and prepared answers instead of the speech models. */
import type { Page } from '@playwright/test'
import type { LiveMessage, VoiceAnswer } from '../src/client'
import { makeText } from '../src/i18n'
import { expect, test } from './app'

test.use({
  permissions: ['microphone'],
  launchOptions: {
    args: ['--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream'],
  },
})

const { t } = makeText('en', 'Asia/Tokyo')

/** Let the app believe that the speech models are installed. */
async function installVoice(page: Page) {
  await page.routeWebSocket('**/api/v1/live', (socket) => {
    const server = socket.connectToServer()
    server.onMessage((data) => {
      const message = JSON.parse(String(data)) as LiveMessage
      if (message.type === 'status') {
        for (const part of message.status.components) {
          if (part.name === 'voice') Object.assign(part, { state: 'ready', code: null })
        }
      }
      socket.send(JSON.stringify(message))
    })
  })
}

/** Speak for a moment. Returns how many bytes were recorded. */
async function speak(page: Page, answer: VoiceAnswer): Promise<number> {
  let bytes = 0
  await page.route('**/api/v1/voice?*', async (route) => {
    bytes = route.request().postDataBuffer()?.length ?? 0
    await route.fulfill({ json: answer })
  })
  await page.getByRole('button', { name: t('voice.start') }).click()
  await expect(page.getByText(t('voice.listening'))).toBeVisible()
  await page.waitForTimeout(600)
  await page.getByRole('button', { name: t('voice.stop') }).click()
  await expect(page.getByRole('button', { name: t('voice.start') })).toBeEnabled()
  return bytes
}

test('without the speech models there is no button', async ({ page, address }) => {
  await page.goto(`${address}/#/memories`)
  await expect(page.getByRole('searchbox')).toBeVisible()
  await expect(page.locator('.indicator')).toHaveText(t('indicator.off'))

  await expect(page.getByRole('button', { name: t('voice.start') })).toHaveCount(0)
})

test('what was heard is shown before the answer, and voice cannot delete', async ({
  page,
  address,
}) => {
  let deletions = 0
  await page.route('**/api/v1/memories', async (route) => {
    if (route.request().method() === 'DELETE') deletions += 1
    await route.continue()
  })
  await installVoice(page)
  await page.goto(`${address}/#/memories`)
  const heard = page.locator('.heard')
  const search = {
    intent: 'last_seen',
    answer: { code: 'not_seen', params: { object: 'cup' } },
    results: [],
  } as unknown as VoiceAnswer['search']

  const bytes = await speak(page, { transcript: 'Where is my cup?', action: 'search', search })
  expect(bytes).toBeGreaterThan(0.3 * 32_000)
  expect(bytes).toBeLessThan(5 * 32_000)
  expect(bytes % 2).toBe(0)
  await expect(heard).toContainText('Where is my cup?')
  await expect(page.getByRole('searchbox')).toHaveValue('Where is my cup?')
  await expect(page.locator('.heard ~ section .answer')).toContainText('cup')

  await speak(page, { transcript: 'Tell me a joke.', action: 'unknown', search: null })
  await expect(heard).toContainText(t('voice.unknown'))
  await expect(heard.getByRole('listitem')).toHaveCount(2)
  await expect(page.locator('.answer')).toHaveCount(0)

  await speak(page, { transcript: '', action: 'unknown', search: null })
  await expect(heard).toContainText(t('voice.nothing_heard'))

  await speak(page, { transcript: 'Pause the camera.', action: 'pause_camera', search: null })
  await expect(heard).toContainText(t('voice.paused'))

  await speak(page, {
    transcript: 'Delete everything.',
    action: 'confirm_delete_all',
    search: null,
  })
  const dialog = page.getByRole('dialog', { name: t('settings.delete_all_title') })
  await expect(dialog).toBeVisible()
  expect(deletions).toBe(0)
  await dialog.getByRole('button', { name: t('common.cancel') }).click()
  await expect(dialog).toBeHidden()
  expect(deletions).toBe(0)
})

test('without a microphone the button is off and says why', async ({ page, address }) => {
  await installVoice(page)
  await page.addInitScript(() => {
    navigator.mediaDevices.enumerateDevices = () => Promise.resolve([])
  })
  await page.goto(`${address}/#/memories`)

  await expect(page.getByRole('button', { name: t('voice.start') })).toBeDisabled()
  await expect(page.getByText(t('error.microphone_unavailable'))).toBeVisible()
  await expect(page.getByRole('button', { name: t('memories.search') })).toBeEnabled()
})
