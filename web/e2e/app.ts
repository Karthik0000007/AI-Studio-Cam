/** Runs the real app, with the real models, over an empty data folder. */
import { execFileSync, spawn } from 'node:child_process'
import { copyFileSync, linkSync, mkdirSync, mkdtempSync, readdirSync, rmSync } from 'node:fs'
import { createServer, type AddressInfo } from 'node:net'
import { join, resolve } from 'node:path'
import { test as base, expect } from '@playwright/test'

const root = resolve(import.meta.dirname, '../..')
const results = resolve(import.meta.dirname, '../test-results')
const python = join(
  root,
  process.platform === 'win32' ? '.venv/Scripts/python.exe' : '.venv/bin/python',
)
const findModels = `
from ai_studio_cam.config import Paths, load_settings
print(Paths.from_data_dir(load_settings().data_dir).models)`
const runApp = 'import sys; from ai_studio_cam.cli import main; sys.exit(main())'

const freePort = () =>
  new Promise<number>((done) => {
    const server = createServer().listen(0, '127.0.0.1', () => {
      const { port } = server.address() as AddressInfo
      server.close(() => done(port))
    })
  })

/** An empty data folder that already has the models. */
function makeDataFolder(): string {
  mkdirSync(results, { recursive: true })
  const folder = mkdtempSync(join(results, 'data-'))
  const models = execFileSync(python, ['-c', findModels], { encoding: 'utf-8' }).trim()
  mkdirSync(join(folder, 'models'))
  for (const name of readdirSync(models)) {
    const target = join(folder, 'models', name)
    try {
      linkSync(join(models, name), target)
    } catch {
      copyFileSync(join(models, name), target) // On another drive.
    }
  }
  return folder
}

function makeClip(folder: string): string {
  const clip = join(folder, 'clip.mp4')
  execFileSync(python, [join(import.meta.dirname, 'make_clip.py'), clip])
  return clip
}

interface Options {
  /** "clip" plays a video as the camera. Anything else is passed on as the source. */
  source: string
}

export const test = base.extend<Options & { address: string }>({
  source: ['clip', { option: true }],
  address: async ({ source }, use) => {
    const folder = makeDataFolder()
    const chosen = source === 'clip' ? `file:${makeClip(folder)}` : source
    const port = await freePort()
    const app = spawn(
      python,
      ['-c', runApp, 'serve', '--no-browser', '--port', `${port}`, '--source', chosen],
      {
        env: { ...process.env, AISC_DATA_DIR: folder, AISC_MEMORY_ENABLED: 'false' },
        stdio: 'ignore',
      },
    )
    const ended = new Promise((done) => app.once('exit', done))
    const address = `http://127.0.0.1:${port}`
    try {
      await expect
        .poll(
          () =>
            fetch(`${address}/healthz`).then(
              (r) => r.ok,
              () => false,
            ),
          { timeout: 60_000 },
        )
        .toBe(true)
      await use(address)
    } finally {
      app.kill()
      await ended
      rmSync(folder, { recursive: true, force: true, maxRetries: 20, retryDelay: 250 })
    }
  },
  // Asking for the address keeps the app running until the problems have been checked.
  page: async ({ page, address: _ }, use) => {
    // Also catches what the content security policy blocks.
    const problems: string[] = []
    page.on('pageerror', (error) => problems.push(error.message))
    page.on('console', (message) => {
      if (message.type() === 'error') problems.push(message.text())
    })
    await use(page)
    expect(problems).toEqual([])
  },
})
export { expect }
