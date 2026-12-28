import { defineConfig } from '@playwright/test'

export default defineConfig({
  testDir: 'e2e',
  // Only a recording, not a test.
  testIgnore: process.env.DEMO ? [] : ['demo.spec.ts'],
  // Every test loads the models, so running several at once needs too much memory.
  workers: 1,
  fullyParallel: true,
  timeout: 180_000,
  expect: { timeout: 30_000 },
  forbidOnly: Boolean(process.env.CI),
  reporter: 'list',
  use: {
    browserName: 'chromium',
    viewport: { width: 1280, height: 860 },
    timezoneId: 'Asia/Tokyo',
    actionTimeout: 15_000,
  },
})
